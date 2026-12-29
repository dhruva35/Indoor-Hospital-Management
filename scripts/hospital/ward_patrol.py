"""
scripts/hospital/ward_patrol.py
================================
Layer 3 — Use Case Script (Hospital Ward Monitor)
Orchestrator: Ward Patrol Pipeline

Runs active hospital perception modules:
  1. Doorway & Passage Observer  (static zone OR dynamic YOLO 'doorway')
  2. Bed Occupancy Check         (static bed_XX.yaml OR dynamic YOLO 'bed')
  3. Restricted Sign Reader      (optional, when scan_signs=True)

Usage (offline video file inference)
------------------------------------
  python scripts/hospital/ward_patrol.py --video path/to/01_doorway_clear.mp4 --headless --output evidence/out.mp4

Usage (live webcam)
-------------------
  python scripts/hospital/ward_patrol.py --camera 0
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Layer 1 — Base engine
from src.detector import Detector
from src.image_quality import ImageQualityChecker
from src.doorway_observer import DoorwayObserver, DoorState, PassageState
from src.bed_state_registry import BedStateRegistry
from src.alert_engine import AlertEngine, AlertPriority

# Layer 3 — Use cases
from scripts.hospital.bed_occupancy import BedOccupancyChecker
from scripts.hospital.sign_reader import SignReader

logger = logging.getLogger(__name__)


def _normalize_detections(raw_dets: list[dict]) -> list[dict]:
    """Convert Detector output keys into standard hospital {x1,y1,x2,y2,class_name,confidence}."""
    active_classes = {"person", "bed", "doorway", "obstacle", "wheelchair", "stretcher", "wet_floor_sign"}
    norm = []
    for d in raw_dets:
        cname = d.get("object_class", d.get("class_name", "unknown"))
        if cname not in active_classes:
            continue
        x1, y1, x2, y2 = d.get("bbox_xyxy", [0, 0, 0, 0])
        norm.append({
            "x1":         int(x1),
            "y1":         int(y1),
            "x2":         int(x2),
            "y2":         int(y2),
            "class_name": cname,
            "class_id":   d.get("class_id", -1),
            "confidence": float(d.get("detection_confidence", d.get("confidence", 0.0))),
        })
    return norm


class WardPatrolPipeline:
    """
    Main pipeline for hospital ward perception.
    """

    def __init__(
        self,
        ward_cfg_path: str = "config/hospital/ward_defaults.yaml",
        detection_cfg_path: str = "config/hospital/detection_config.yaml",
        doorway_cfg_path: str = "config/hospital/doorway_config.yaml",
        bed_zones: Optional[dict] = None,
    ):
        self.ward_cfg      = self._load_yaml(ward_cfg_path)
        self.detection_cfg = self._load_yaml(detection_cfg_path)
        self.doorway_cfg   = self._load_yaml(doorway_cfg_path)

        # Layer 1 — Base engine
        self.detector = Detector(detection_cfg_path)
        self.quality  = ImageQualityChecker()
        q_cfg = self.ward_cfg.get("quality", {})
        if q_cfg:
            self.quality.min_brightness = q_cfg.get("min_brightness", self.quality.min_brightness)
            self.quality.max_brightness = q_cfg.get("max_brightness", self.quality.max_brightness)
            self.quality.min_blur_score = q_cfg.get("max_blur_variance", self.quality.min_blur_score)

        # Shared state
        self.bed_registry = BedStateRegistry(self.ward_cfg)
        self.alert_engine = AlertEngine(self.ward_cfg)

        # Doorway observers (registered + dynamic AUTO fallback)
        doorway_list = self.doorway_cfg.get("doorways", [])
        obs_settings = self.doorway_cfg.get("observer_settings", {})
        self._merged_dw_cfg = {**self.ward_cfg.get("doorway", {}), **obs_settings}

        self.doorway_observers: dict[str, DoorwayObserver] = {
            "AUTO_DOORWAY": DoorwayObserver("AUTO_DOORWAY", self._merged_dw_cfg)
        }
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
            self.doorway_observers[dw_id] = DoorwayObserver(dw_id, self._merged_dw_cfg)

        # Static bed zones (if registered)
        self._bed_zones: dict[str, list] = {}
        if bed_zones:
            for bed_id, zones in bed_zones.items():
                self.bed_registry.register_bed(bed_id)
                mattress = zones.get("mattress", {})
                polygon  = mattress.get("polygon", []) if isinstance(mattress, dict) else mattress
                self._bed_zones[bed_id] = polygon

        self.bed_checker = BedOccupancyChecker(self.bed_registry, self.ward_cfg)

        doorway_map = {
            sign_id: dw["id"]
            for dw in doorway_list
            for sign_id in dw.get("linked_signs", [])
        }
        self.sign_reader = SignReader(self.ward_cfg, doorway_map)

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        depth_frame: Optional[np.ndarray] = None,
        active_doorway_id: Optional[str] = "AUTO_DOORWAY",
        scan_signs: bool = False,
    ) -> dict:
        """
        Process one BGR camera frame through active perception modules.
        """
        output: dict = {
            "timestamp":     time.time(),
            "quality":       None,
            "detections":    [],
            "doorway":       None,
            "bed_occupancy": [],
            "hazards":       [],
            "alerts":        [],
        }

        quality_result = self.quality.check(bgr_frame)
        output["quality"] = quality_result
        if quality_result.get("quality") == "UNUSABLE":
            return output

        # YOLO detection (expects BGR)
        raw_dets = self.detector.detect(bgr_frame)
        detections = _normalize_detections(raw_dets)
        output["detections"] = detections

        # --- UC1: Doorway Observer (static polygon OR largest YOLO 'doorway' box) ---
        if active_doorway_id and active_doorway_id in self.doorway_observers:
            dw_box = self._doorway_boxes.get(active_doorway_id, {})
            obstacle_classes = set(self.detection_cfg.get(
                "doorway_obstacle_classes",
                ["person", "obstacle", "wheelchair", "stretcher", "wet_floor_sign"],
            ))
            obstacle_boxes = [d for d in detections if d["class_name"] in obstacle_classes]

            if not dw_box:
                dw_dets = [d for d in detections if d["class_name"] == "doorway"]
                if dw_dets:
                    best_dw = max(dw_dets, key=lambda b: (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
                    dw_box = {"x1": best_dw["x1"], "y1": best_dw["y1"], "x2": best_dw["x2"], "y2": best_dw["y2"]}
                else:
                    # Fallback when robot is right in front of a large blocking obstacle and door posts leave FOV
                    fh, fw = bgr_frame.shape[:2]
                    large_obs = [
                        o for o in obstacle_boxes
                        if ((o["x2"] - o["x1"]) * (o["y2"] - o["y1"])) >= 0.15 * (fw * fh)
                    ]
                    if large_obs:
                        dw_box = {"x1": int(0.15 * fw), "y1": int(0.10 * fh), "x2": int(0.85 * fw), "y2": int(0.95 * fh)}

            if dw_box:
                obs = self.doorway_observers[active_doorway_id].observe(
                    obstacle_boxes=obstacle_boxes,
                    doorway_box=dw_box,
                    depth_map=depth_frame,
                    door_state=DoorState.UNKNOWN,
                    bgr_frame=bgr_frame,
                )
                output["doorway"] = obs.to_dict()
                self._handle_doorway_alerts(obs, active_doorway_id)

        # --- UC2: Restricted Sign Reader (disabled unless scan_signs=True) ---
        if scan_signs:
            sign_dets = [d for d in detections if d["class_name"] == "sign"]
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            output["hazards"] = self.sign_reader.scan_frame(
                rgb_frame,
                sign_bboxes=sign_dets if sign_dets else None,
                linked_doorway_id=active_doorway_id,
            )

        # --- UC3: Bed Occupancy (static bed_zones OR dynamic YOLO 'bed' detections) ---
        zones_to_check = dict(self._bed_zones)
        if not zones_to_check:
            bed_dets = sorted(
                [d for d in detections if d["class_name"] == "bed"],
                key=lambda b: b["x1"],
            )
            for idx, bd in enumerate(bed_dets, start=1):
                bid = f"BED_{idx:02d}"
                # Slight upward expansion over mattress so patient torso overlaps cleanly
                h_pad = int(0.15 * (bd["y2"] - bd["y1"]))
                y1 = max(0, bd["y1"] - h_pad)
                zones_to_check[bid] = [[bd["x1"], y1], [bd["x2"], y1], [bd["x2"], bd["y2"]], [bd["x1"], bd["y2"]]]

        if zones_to_check:
            occupancy_results = self.bed_checker.check_all_beds(
                detections=detections,
                bed_zones=zones_to_check,
            )
            output["bed_occupancy"] = occupancy_results
            self._handle_bed_alerts(occupancy_results)

        self.alert_engine.cleanup_expired()
        output["alerts"] = [a.to_dict() for a in self.alert_engine.active_alerts()]
        return output

    def _handle_doorway_alerts(self, obs, doorway_id: str) -> None:
        alerts_cfg = self.ward_cfg.get("alerts", {})
        p1_s = alerts_cfg.get("doorway_blocked_p1_seconds", 10)

        if obs.passage_state == PassageState.BLOCKED:
            existing = self.alert_engine.active_alerts_for_bed(doorway_id)
            blocked_since = next((a.timestamp for a in existing if a.condition_key == "doorway_blocked"), None)
            priority = AlertPriority.P1 if (blocked_since and (time.time() - blocked_since) > p1_s) else AlertPriority.P2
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

    @staticmethod
    def _load_yaml(path) -> dict:
        if isinstance(path, dict):
            return path
        p = Path(path)
        if not p.exists():
            logger.warning("Config not found: %s — using empty dict", path)
            return {}
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}


def load_mcap_poses(mcap_path: str) -> Optional[dict]:
    """
    Extract time-indexed robot poses (x, y, yaw_deg) from an .mcap ROS2 bag.
    Prefers /warehouse/ground_truth, falling back to /odom.
    """
    mp = Path(mcap_path)
    if not mp.exists():
        return None
    try:
        from mcap_ros2.reader import read_ros2_messages
    except ImportError:
        logger.warning("mcap-ros2-support not installed; skipping pose overlay.")
        return None

    import math

    gt_pts, odom_pts = [], []
    for msg in read_ros2_messages(str(mp), topics=["/warehouse/ground_truth", "/odom"]):
        p = msg.ros_msg.pose.pose.position
        q = msg.ros_msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw_deg = math.degrees(math.atan2(siny_cosp, cosy_cosp))
        entry = (msg.log_time_ns, float(p.x), float(p.y), yaw_deg)
        if msg.channel.topic == "/warehouse/ground_truth":
            gt_pts.append(entry)
        else:
            odom_pts.append(entry)

    pts = gt_pts if gt_pts else odom_pts
    if not pts:
        return None
    pts.sort(key=lambda r: r[0])
    t0 = pts[0][0]
    return {
        "times_s": np.array([(r[0] - t0) / 1e9 for r in pts], dtype=np.float64),
        "xs":      np.array([r[1] for r in pts], dtype=np.float64),
        "ys":      np.array([r[2] for r in pts], dtype=np.float64),
        "yaws":    np.array([r[3] for r in pts], dtype=np.float64),
    }


def lookup_pose_for_frame(
    poses: Optional[dict], frame_idx: int, total_frames: int
) -> Optional[tuple[float, float, float]]:
    """Interpolate (x, y, yaw_deg) for a video frame index."""
    if not poses or total_frames <= 1:
        return None
    times = poses["times_s"]
    t_query = (frame_idx / max(1, total_frames - 1)) * float(times[-1])
    x = float(np.interp(t_query, times, poses["xs"]))
    y = float(np.interp(t_query, times, poses["ys"]))
    idx = int(np.searchsorted(times, t_query, side="left"))
    idx = min(max(idx, 0), len(times) - 1)
    return (x, y, float(poses["yaws"][idx]))


def annotate_frame(
    frame: np.ndarray,
    result: dict,
    frame_idx: Optional[int] = None,
    robot_pose: Optional[tuple[float, float, float]] = None,
) -> np.ndarray:
    """Draw YOLO boxes + clean dark HUD panel onto a BGR frame."""
    vis = frame.copy()
    color_map = {
        "person":   (0, 255, 0),      # green
        "bed":      (255, 200, 0),    # cyan-blue
        "doorway":  (0, 215, 255),    # gold
        "obstacle": (0, 0, 255),      # red
    }
    for d in result.get("detections", []):
        col = color_map.get(d["class_name"], (200, 200, 200))
        cv2.rectangle(vis, (d["x1"], d["y1"]), (d["x2"], d["y2"]), col, 2)
        lbl = f"{d['class_name']} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ly = max(th + 8, d["y1"])
        cv2.rectangle(vis, (d["x1"], ly - th - 8), (d["x1"] + tw + 8, ly), col, -1)
        cv2.putText(vis, lbl, (d["x1"] + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2)

    # HUD lines
    hud_lines = []
    dw = result.get("doorway")
    if dw:
        pstate = dw["passage_state"].upper()
        dw_col = (0, 0, 255) if pstate == "BLOCKED" else ((0, 255, 0) if pstate == "CLEAR" else (0, 215, 255))
        reasons = dw.get("reasons", {})
        if pstate == "BLOCKED" and "threshold_occupied" in reasons and not any(k.startswith("obstacle_") for k in reasons):
            hud_lines.append(("DOORWAY: BLOCKED (unseen)", dw_col))
        else:
            hud_lines.append((f"DOORWAY: {pstate}", dw_col))

        # Draw inspected threshold floor strip (Option 5 ROI)
        fs = dw.get("free_space")
        if fs and fs.get("threshold_rect"):
            tx1, ty1, tx2, ty2 = fs["threshold_rect"]
            if tx2 > tx1 and ty2 > ty1:
                fs_col = (0, 0, 255) if fs.get("is_obstructed") else (0, 255, 0)
                cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), fs_col, 2)
                cv2.putText(
                    vis,
                    f"Floor: {fs.get('clear_floor_ratio', 1.0):.0%}",
                    (tx1, max(20, ty1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, fs_col, 2,
                )
    for b in result.get("bed_occupancy", []):
        ostate = b["occupancy_state"].upper()
        b_col = (0, 255, 0) if ostate == "OCCUPIED" else ((0, 140, 255) if ostate == "EMPTY" else (0, 215, 255))
        hud_lines.append((f"{b['bed_id']}: {ostate}", b_col))
    if not hud_lines:
        hud_lines.append(("PATROL: SCANNING...", (0, 215, 255)))
    if frame_idx is not None:
        hud_lines.append((f"Frame: {frame_idx}", (220, 220, 220)))

    # Semi-transparent dark backdrop for readability
    box_h = 18 + len(hud_lines) * 32
    overlay = vis.copy()
    cv2.rectangle(overlay, (12, 12), (370, box_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)
    cv2.rectangle(vis, (12, 12), (370, box_h), (0, 215, 255), 1)

    y_cursor = 40
    for text, col in hud_lines:
        cv2.putText(vis, text, (24, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.78, col, 2)
        y_cursor += 32

    # Bottom telemetry bar: Robot Position / Coordinates + Active Detection Summary
    fh, fw = vis.shape[:2]
    bar_h = 42
    bot_overlay = vis.copy()
    cv2.rectangle(bot_overlay, (0, fh - bar_h), (fw, fh), (12, 12, 12), -1)
    cv2.addWeighted(bot_overlay, 0.72, vis, 0.28, 0, vis)
    cv2.line(vis, (0, fh - bar_h), (fw, fh - bar_h), (0, 215, 255), 1)

    if robot_pose is not None:
        rx, ry, ryaw = robot_pose
        pose_txt = f"ROBOT POS:  X = {rx:+.2f} m   Y = {ry:+.2f} m   Yaw = {ryaw:+.1f} deg"
    else:
        pose_txt = "ROBOT POS:  N/A (no .mcap bag for this recording)"

    det_summary = ", ".join(
        f"{k}:{v}" for k, v in sorted(
            {d["class_name"]: sum(1 for x in result.get("detections", []) if x["class_name"] == d["class_name"])
             for d in result.get("detections", [])}.items()
        )
    ) or "none"
    cv2.putText(vis, pose_txt, (18, fh - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)
    cv2.putText(vis, f"Detections: {det_summary}", (fw - 430, fh - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (230, 230, 230), 1)

    return vis


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Ward Patrol — Offline Video or Webcam Inference")
    parser.add_argument("--config",     default="config/hospital/ward_defaults.yaml")
    parser.add_argument("--det-config", default="config/hospital/detection_config.yaml")
    parser.add_argument("--dw-config",  default="config/hospital/doorway_config.yaml")
    parser.add_argument("--video",      default=None, help="Path to MP4 video file")
    parser.add_argument("--mcap",       default=None, help="Optional .mcap ROS2 bag for robot pose overlay")
    parser.add_argument("--camera",     type=int, default=0, help="Webcam index if --video omitted")
    parser.add_argument("--output",     default=None, help="Optional annotated MP4 output path")
    parser.add_argument("--step",       type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--headless",   action="store_true", help="Do not open GUI window")
    args = parser.parse_args()

    pipeline = WardPatrolPipeline(
        ward_cfg_path=args.config,
        detection_cfg_path=args.det_config,
        doorway_cfg_path=args.dw_config,
    )

    source = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open source: %s", source)
        raise SystemExit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if args.video else 0
    poses = load_mcap_poses(args.mcap) if args.mcap else None

    writer = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps / max(1, args.step), (w, h))

    frame_idx = 0
    processed = 0
    det_counts: dict[str, int] = {}
    doorway_states: dict[str, int] = {}
    bed_states: dict[str, int] = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % args.step != 0:
            frame_idx += 1
            continue

        result = pipeline.process_frame(bgr_frame=frame, scan_signs=False)
        processed += 1

        for d in result["detections"]:
            det_counts[d["class_name"]] = det_counts.get(d["class_name"], 0) + 1
        if result["doorway"]:
            ps = result["doorway"]["passage_state"]
            doorway_states[ps] = doorway_states.get(ps, 0) + 1
        for b in result["bed_occupancy"]:
            os_val = b["occupancy_state"]
            bed_states[os_val] = bed_states.get(os_val, 0) + 1

        rpose = lookup_pose_for_frame(poses, frame_idx, total_frames) if poses else None
        vis = annotate_frame(frame, result, frame_idx=frame_idx, robot_pose=rpose)
        if writer:
            writer.write(vis)
        if not args.headless:
            disp = cv2.resize(vis, (1280, 720)) if vis.shape[1] > 1280 else vis
            cv2.imshow("Ward Patrol - Live ONNX Inference (Press Q to quit)", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    print(f"Processed {processed} frames | Detections: {det_counts}")
    print(f"Doorway states: {doorway_states} | Bed states: {bed_states}")
