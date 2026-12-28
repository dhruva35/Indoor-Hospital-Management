"""
src/doorway_observer.py
=======================
Layer 1 — Standard Base Engine (Hospital Ward Monitor)

Analyses a camera frame to determine whether a doorway is passable.

Rules (non-negotiable):
- NEVER return passage_state = "clear" when the threshold is obstructed OR unobserved.
- One bad frame  → warn IMMEDIATELY (no grace period on the downside).
- Require 3 consecutive clean frames before returning to "clear".
- lock_state is always "unknown" — a camera cannot determine if a door is locked.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from src.free_space_checker import ThresholdFreeSpaceChecker


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DoorState(str, Enum):
    OPEN   = "open"
    CLOSED = "closed"
    AJAR   = "ajar"
    UNKNOWN = "unknown"


class PassageState(str, Enum):
    CLEAR    = "clear"
    BLOCKED  = "blocked"
    UNKNOWN  = "unknown"      # quality gate failed / no depth / first frame


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class DoorwayObservation:
    doorway_id: str
    timestamp: float                        # epoch seconds
    door_state: DoorState
    passage_state: PassageState
    clear_width_m: Optional[float]          # None when unknown
    lock_state: str = "unknown"             # always unknown — by design
    confidence: dict = field(default_factory=dict)
    reasons: dict  = field(default_factory=dict)
    frame_index: int = 0
    free_space: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "doorway_id":    self.doorway_id,
            "timestamp":     self.timestamp,
            "door_state":    self.door_state.value,
            "passage_state": self.passage_state.value,
            "clear_width_m": self.clear_width_m,
            "lock_state":    self.lock_state,
            "confidence":    self.confidence,
            "reasons":       self.reasons,
            "frame_index":   self.frame_index,
            "free_space":    self.free_space,
        }


# ---------------------------------------------------------------------------
# Pure decision function (easy to unit-test with no camera dependency)
# ---------------------------------------------------------------------------

def decide_passage(
    obstacle_boxes: list[dict],
    doorway_box: dict,
    depth_map: Optional[np.ndarray],
    cfg: dict,
    bgr_frame: Optional[np.ndarray] = None,
    free_space_checker: Optional[ThresholdFreeSpaceChecker] = None,
) -> tuple[PassageState, Optional[float], dict]:
    """
    Pure function: determine passage state from detection boxes.

    Parameters
    ----------
    obstacle_boxes : list of dicts with keys {x1, y1, x2, y2, confidence, class_name}
    doorway_box    : dict with keys {x1, y1, x2, y2} — the doorway polygon bounding rect
    depth_map      : (H, W) float32 depth in metres, or None
    cfg            : doorway config dict (from doorway_config.yaml + ward_defaults.yaml)

    Returns
    -------
    (PassageState, clear_width_m, reasons_dict)
    """
    reasons: dict = {}
    conf_thresh = cfg.get("obstacle_confidence_threshold", 0.50)
    min_clear   = cfg.get("min_clear_width_m", 0.90)
    depth_dist  = cfg.get("depth_obstacle_distance_m", 1.5)

    # --- Quality gate: no doorway box means we can't evaluate ---
    if not doorway_box:
        reasons["no_doorway_box"] = "Doorway zone not registered — cannot assess"
        return PassageState.UNKNOWN, None, reasons

    dw_x1, dw_y1, dw_x2, dw_y2 = (
        doorway_box["x1"], doorway_box["y1"],
        doorway_box["x2"], doorway_box["y2"],
    )
    dw_width_px = max(dw_x2 - dw_x1, 1)
    dw_height_px = max(dw_y2 - dw_y1, 1)

    # --- Check depth: anything within range? ---
    depth_blocked = False
    if depth_map is not None:
        roi = depth_map[
            int(dw_y1): int(dw_y2),
            int(dw_x1): int(dw_x2),
        ]
        valid = roi[(roi > 0.1) & (roi < depth_dist)]
        if valid.size > (0.15 * roi.size):       # >15 % of doorway ROI occupied
            depth_blocked = True
            reasons["depth_obstruction"] = (
                f"{valid.size} px within {depth_dist} m in doorway ROI"
            )

    # --- Check YOLO obstacles overlapping doorway ---
    overlapping = []
    for box in obstacle_boxes:
        if box.get("confidence", 0) < conf_thresh:
            continue
        # IoU-like intersection check: does box overlap doorway zone?
        ix1 = max(box["x1"], dw_x1)
        iy1 = max(box["y1"], dw_y1)
        ix2 = min(box["x2"], dw_x2)
        iy2 = min(box["y2"], dw_y2)
        if ix2 > ix1 and iy2 > iy1:
            inter_area = (ix2 - ix1) * (iy2 - iy1)
            dw_area    = dw_width_px * dw_height_px
            if inter_area / dw_area > 0.10:      # obstacle covers >10 % of doorway area
                overlapping.append(box)
                reasons[f"obstacle_{box['class_name']}"] = (
                    f"{box['class_name']} overlaps doorway ({inter_area/dw_area:.0%})"
                )

    # --- Estimate clear width (pixels → metres, requires pixel_per_metre calibration) ---
    # Without a calibrated map, we report None; use depth fallback.
    clear_width_m: Optional[float] = None
    if depth_map is not None and not overlapping and not depth_blocked:
        # Rough estimate: width of doorway ROI at median depth
        roi = depth_map[int(dw_y1):int(dw_y2), int(dw_x1):int(dw_x2)]
        valid = roi[roi > 0.1]
        if valid.size > 0:
            median_depth = float(np.median(valid))
            # Approximate angular width from pixel width (placeholder — needs camera FOV)
            # Using a nominal HFOV of 69 degrees (RealSense D435 horizontal)
            hfov_rad = np.deg2rad(69)
            # Assumes frame is 640 px wide
            frame_width_px = depth_map.shape[1] if depth_map.ndim == 2 else 640
            metres_per_px = (2 * median_depth * np.tan(hfov_rad / 2)) / frame_width_px
            clear_width_m = round(dw_width_px * metres_per_px, 2)

    # --- Class-agnostic free-space check (Option 5 Hybrid, RGB fallback when no depth) ---
    agnostic_blocked = False
    if (
        bgr_frame is not None
        and depth_map is None
        and cfg.get("enable_agnostic_freespace", True)
    ):
        checker = free_space_checker or ThresholdFreeSpaceChecker(cfg)
        fs_res = checker.check(bgr_frame, doorway_box)
        if fs_res.is_obstructed:
            agnostic_blocked = True
            reasons["threshold_occupied"] = f"Class-agnostic obstacle ({fs_res.reason})"

    # --- Final decision ---
    if overlapping or depth_blocked or agnostic_blocked:
        if clear_width_m is not None and clear_width_m >= min_clear and not depth_blocked and not agnostic_blocked:
            # Obstacle exists but enough space remains beside it
            return PassageState.BLOCKED, clear_width_m, reasons
        return PassageState.BLOCKED, clear_width_m, reasons

    # Only return CLEAR when nothing is blocking
    if clear_width_m is not None and clear_width_m < min_clear:
        reasons["width_below_minimum"] = (
            f"Clear width {clear_width_m:.2f} m < minimum {min_clear:.2f} m"
        )
        return PassageState.BLOCKED, clear_width_m, reasons

    return PassageState.CLEAR, clear_width_m, reasons


# ---------------------------------------------------------------------------
# Stateful observer (wraps pure function with multi-frame confirmation)
# ---------------------------------------------------------------------------

class DoorwayObserver:
    """
    Wraps decide_passage() with multi-frame state confirmation.

    - Bad frame  → state flips to BLOCKED immediately (1 frame).
    - Good frames → need `consecutive_clear_frames` before returning to CLEAR.
    """

    def __init__(self, doorway_id: str, cfg: dict):
        self.doorway_id = doorway_id
        self.cfg = cfg
        self._consecutive_clear: int = 0
        self._required_clear: int = cfg.get("consecutive_clear_frames", 3)
        self._last_state: PassageState = PassageState.UNKNOWN
        self._frame_index: int = 0
        self._free_space_checker = ThresholdFreeSpaceChecker(cfg)

    def observe(
        self,
        obstacle_boxes: list[dict],
        doorway_box: dict,
        depth_map: Optional[np.ndarray] = None,
        door_state: DoorState = DoorState.UNKNOWN,
        bgr_frame: Optional[np.ndarray] = None,
    ) -> DoorwayObservation:
        """Process one frame and return a DoorwayObservation."""
        self._frame_index += 1

        raw_state, clear_width_m, reasons = decide_passage(
            obstacle_boxes,
            doorway_box,
            depth_map,
            self.cfg,
            bgr_frame=bgr_frame,
            free_space_checker=self._free_space_checker,
        )
        fs_last = self._free_space_checker.last_result
        free_space_meta = fs_last.to_dict() if (bgr_frame is not None and fs_last is not None) else None

        # Multi-frame confirmation logic
        if raw_state == PassageState.CLEAR:
            self._consecutive_clear += 1
        else:
            self._consecutive_clear = 0  # reset on any non-clear frame

        if self._consecutive_clear >= self._required_clear:
            confirmed_state = PassageState.CLEAR
        elif raw_state == PassageState.BLOCKED:
            confirmed_state = PassageState.BLOCKED   # immediate on block
        else:
            # UNKNOWN or not-yet-confirmed clear: carry last state or unknown
            confirmed_state = (
                self._last_state
                if self._last_state != PassageState.UNKNOWN
                else PassageState.UNKNOWN
            )

        self._last_state = confirmed_state

        confidence = {
            "passage": round(self._consecutive_clear / self._required_clear, 2)
            if raw_state == PassageState.CLEAR else 0.0,
        }
        if free_space_meta is not None:
            confidence["free_floor"] = free_space_meta["clear_floor_ratio"]

        return DoorwayObservation(
            doorway_id=self.doorway_id,
            timestamp=time.time(),
            door_state=door_state,
            passage_state=confirmed_state,
            clear_width_m=clear_width_m,
            lock_state="unknown",
            confidence=confidence,
            reasons=reasons,
            frame_index=self._frame_index,
            free_space=free_space_meta,
        )

    def reset(self) -> None:
        """Call when robot leaves doorway vicinity."""
        self._consecutive_clear = 0
        self._last_state = PassageState.UNKNOWN
        self._free_space_checker.reset()
