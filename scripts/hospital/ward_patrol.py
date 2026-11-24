"""
scripts/hospital/ward_patrol.py
================================
Layer 3 — Use Case Script (Hospital Ward Monitor)
Orchestrator: Ward Patrol Pipeline

Ties together all three active use cases:
  1. Doorway & Passage Observer
  2. Restricted Sign Reader
  3. Bed Occupancy Check

This script is the main entry point for the hospital perception system.
It reads from a camera (live or ROS2 bag replay) and publishes results
via src/ros2_node.py.

Usage (standalone test, no ROS2)
---------------------------------
  python scripts/hospital/ward_patrol.py --config config/hospital/ward_defaults.yaml

Usage (with ROS2)
-----------------
  Run via src/ros2_node.py which calls WardPatrolPipeline.process_frame()
  on each incoming frame.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

# Layer 1 — Base engine
from src.detector import Detector
from src.image_quality import ImageQualityChecker
from src.doorway_observer import DoorwayObserver, DoorState
from src.bed_state_registry import BedStateRegistry
from src.alert_engine import AlertEngine, AlertPriority

# Layer 3 — Use cases
from scripts.hospital.bed_occupancy import BedOccupancyChecker
from scripts.hospital.sign_reader import SignReader

logger = logging.getLogger(__name__)


class WardPatrolPipeline:
    """
    Main pipeline for hospital ward perception.

    Parameters
    ----------
    ward_cfg_path     : path to config/hospital/ward_defaults.yaml
    detection_cfg_path: path to config/hospital/detection_config.yaml
    doorway_cfg_path  : path to config/hospital/doorway_config.yaml
    bed_zones         : dict {bed_id: {"mattress": [[x,y],...], ...}}
                        loaded from patient_overrides/*.yaml at startup
    """

    def __init__(
        self,
        ward_cfg_path: str = "config/hospital/ward_defaults.yaml",
        detection_cfg_path: str = "config/hospital/detection_config.yaml",
        doorway_cfg_path: str = "config/hospital/doorway_config.yaml",
        bed_zones: Optional[dict] = None,
    ):
        # --- Load configs ---
        self.ward_cfg      = self._load_yaml(ward_cfg_path)
        self.detection_cfg = self._load_yaml(detection_cfg_path)
        self.doorway_cfg   = self._load_yaml(doorway_cfg_path)

        # --- Layer 1: Base engine ---
        self.detector = Detector(self.detection_cfg)
        self.quality  = ImageQualityChecker(self.ward_cfg.get("quality", {}))

        # --- Shared state ---
        self.bed_registry = BedStateRegistry(self.ward_cfg)
        self.alert_engine = AlertEngine(self.ward_cfg)

        # --- Doorway observers (one per registered doorway) ---
        doorway_list = self.doorway_cfg.get("doorways", [])
        obs_settings = self.doorway_cfg.get("observer_settings", {})
        merged_dw_cfg = {**self.ward_cfg.get("doorway", {}), **obs_settings}

        self.doorway_observers: dict[str, DoorwayObserver] = {}
        self._doorway_boxes: dict[str, dict] = {}
        for dw in doorway_list:
            dw_id = dw["id"]
            polygon = dw.get("zone_polygon", [])
            if polygon:
                xs = [p[0] for p in polygon]
                ys = [p[1] for p in polygon]
                self._doorway_boxes[dw_id] = {
                    "x1": min(xs), "y1": min(ys),
                    "x2": max(xs), "y2": max(ys),
                }
            self.doorway_observers[dw_id] = DoorwayObserver(dw_id, merged_dw_cfg)

        # --- Bed zones ---
        self._bed_zones: dict[str, list] = {}
        if bed_zones:
            for bed_id, zones in bed_zones.items():
                self.bed_registry.register_bed(bed_id)
                mattress = zones.get("mattress", {})
                polygon  = mattress.get("polygon", []) if isinstance(mattress, dict) else mattress
                self._bed_zones[bed_id] = polygon

        # --- Use case scripts ---
        self.bed_checker = BedOccupancyChecker(self.bed_registry, self.ward_cfg)

        doorway_map = {
            sign_id: dw["id"]
            for dw in doorway_list
            for sign_id in dw.get("linked_signs", [])
        }
        self.sign_reader = SignReader(self.ward_cfg, doorway_map)

        logger.info(
            "WardPatrolPipeline ready: %d doorway(s), %d bed(s)",
            len(self.doorway_observers),
            len(self._bed_zones),
        )

    # ------------------------------------------------------------------
    # Main processing entry point
    # ------------------------------------------------------------------

    def process_frame(
        self,
        rgb_frame: np.ndarray,
        depth_frame: Optional[np.ndarray] = None,
        active_doorway_id: Optional[str] = None,
        scan_signs: bool = False,
    ) -> dict:
        """
        Process one camera frame through all active perception modules.

        Parameters
        ----------
        rgb_frame         : (H, W, 3) uint8 RGB image
        depth_frame       : (H, W) float32 depth in metres, or None
        active_doorway_id : doorway currently in robot's FOV (or None)
        scan_signs        : if True, run OCR sign scan this frame

        Returns
        -------
        dict with keys: quality, doorway, bed_occupancy, hazards, alerts
        """
        output: dict = {
            "timestamp":    time.time(),
            "quality":      None,
            "doorway":      None,
            "bed_occupancy": [],
            "hazards":      [],
            "alerts":       [],
        }

        # --- Quality gate ---
        quality_result = self.quality.check(rgb_frame)
        output["quality"] = quality_result
        if not quality_result.get("passed", True):
            logger.debug("Frame failed quality gate: %s", quality_result.get("reason"))
            return output

        # --- YOLO detection ---
        detections = self.detector.detect(rgb_frame)

        # --- UC1: Doorway observer ---
        if active_doorway_id and active_doorway_id in self.doorway_observers:
            dw_box = self._doorway_boxes.get(active_doorway_id, {})
            obstacle_classes = self.detection_cfg.get(
                "doorway_obstacle_classes",
                ["person", "obstacle", "wheelchair", "stretcher", "wet_floor_sign"]
            )
            obstacle_boxes = [d for d in detections if d.get("class_name") in obstacle_classes]

            obs = self.doorway_observers[active_doorway_id].observe(
                obstacle_boxes=obstacle_boxes,
                doorway_box=dw_box,
                depth_map=depth_frame,
                door_state=DoorState.UNKNOWN,
            )
            output["doorway"] = obs.to_dict()

            # Raise alert if blocked
            self._handle_doorway_alerts(obs, active_doorway_id)

        # --- UC2: Sign reader (OCR — run less frequently) ---
        if scan_signs:
            sign_detections = [d for d in detections if d.get("class_name") == "sign"]
            hazards = self.sign_reader.scan_frame(
                rgb_frame,
                sign_bboxes=sign_detections if sign_detections else None,
                linked_doorway_id=active_doorway_id,
            )
            output["hazards"] = hazards

        # --- UC3: Bed occupancy ---
        if self._bed_zones:
            occupancy_results = self.bed_checker.check_all_beds(
                detections=detections,
                bed_zones=self._bed_zones,
            )
            output["bed_occupancy"] = occupancy_results
            self._handle_bed_alerts(occupancy_results)

        # --- Collect active alerts ---
        self.alert_engine.cleanup_expired()
        output["alerts"] = [a.to_dict() for a in self.alert_engine.active_alerts()]

        return output

    # ------------------------------------------------------------------
    # Alert routing helpers
    # ------------------------------------------------------------------

    def _handle_doorway_alerts(self, obs, doorway_id: str) -> None:
        from src.doorway_observer import PassageState
        alerts_cfg = self.ward_cfg.get("alerts", {})
        p1_s = alerts_cfg.get("doorway_blocked_p1_seconds", 10)

        if obs.passage_state == PassageState.BLOCKED:
            # Determine priority based on how long it's been blocked
            # (AlertEngine de-duplicates; timestamp from first raise is preserved)
            existing = self.alert_engine.active_alerts_for_bed(doorway_id)
            blocked_since = None
            for a in existing:
                if a.condition_key == "doorway_blocked":
                    blocked_since = a.timestamp
                    break

            if blocked_since and (time.time() - blocked_since) > p1_s:
                priority = AlertPriority.P1
            else:
                priority = AlertPriority.P2

            self.alert_engine.raise_alert(
                bed_id=doorway_id,
                condition_key="doorway_blocked",
                priority=priority,
                description=f"Doorway {doorway_id} passage blocked",
                confidence=obs.confidence.get("passage", 0.0),
            )
        else:
            self.alert_engine.resolve(doorway_id, "doorway_blocked")

    def _handle_bed_alerts(self, occupancy_results: list) -> None:
        alerts_cfg = self.ward_cfg.get("alerts", {})
        empty_threshold_s = alerts_cfg.get("bed_empty_unexpected_p2_seconds", 60)
        now = time.time()

        for result in occupancy_results:
            bed_id = result["bed_id"]
            rec = self.bed_registry.get_bed(bed_id)
            if rec and rec.empty_alert_started:
                elapsed = now - rec.empty_alert_started
                if elapsed >= empty_threshold_s:
                    self.alert_engine.raise_alert(
                        bed_id=bed_id,
                        condition_key="bed_empty_unexpected",
                        priority=AlertPriority.P2,
                        description=f"Bed {bed_id} unexpectedly empty",
                        value=f"{int(elapsed)}s",
                        confidence=result["occupancy_confidence"],
                    )
            else:
                self.alert_engine.resolve(bed_id, "bed_empty_unexpected")

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_yaml(path: str) -> dict:
        p = Path(path)
        if not p.exists():
            logger.warning("Config not found: %s — using empty dict", path)
            return {}
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}


# ---------------------------------------------------------------------------
# Standalone test entry point (no ROS2 needed)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import cv2

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Ward Patrol — standalone test")
    parser.add_argument("--config",    default="config/hospital/ward_defaults.yaml")
    parser.add_argument("--det-config", default="config/hospital/detection_config.yaml")
    parser.add_argument("--dw-config",  default="config/hospital/doorway_config.yaml")
    parser.add_argument("--camera",    type=int, default=0, help="Camera device index")
    args = parser.parse_args()

    pipeline = WardPatrolPipeline(
        ward_cfg_path=args.config,
        detection_cfg_path=args.det_config,
        doorway_cfg_path=args.dw_config,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logger.error("Cannot open camera %d", args.camera)
        raise SystemExit(1)

    logger.info("Ward patrol started. Press Q to quit.")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run signs scan every 10 frames (OCR is slow)
        result = pipeline.process_frame(
            rgb_frame=rgb,
            scan_signs=(frame_count % 10 == 0),
        )

        # Overlay alert count on frame
        n_alerts = len(result.get("alerts", []))
        cv2.putText(
            frame,
            f"Alerts: {n_alerts}  Beds: {len(result.get('bed_occupancy', []))}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
        )
        cv2.imshow("Ward Patrol", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
