"""
src/free_space_checker.py
=========================
Layer 1 — Standard Base Engine (Hospital Ward Monitor)

Class-agnostic doorway threshold free-space checker (Option 5 Hybrid).

Environment-agnostic design (works across any corridor/room floor color):
  1. Structural clutter check inside the lower doorway threshold band
     (bottom ~40% of doorway_box, trimmed slightly on sides):
       - Canny edge density & horizontal-Sobel vertical edge density.
       - Flat floors (grey, blue, tile, wood) have low vertical edge clutter;
         standing obstacles (wheelchairs, chairs, carts, boxes) create high
         vertical gradients & edges.
  2. Dual-surface floor continuity check (handles smooth solid obstacles):
       - Primary: matches rolling foreground hallway floor reference (CIE Lab).
       - Secondary (room-floor transition): if the left and right edges of the
         doorway threshold share a cohesive smooth surface (e.g. grey corridor
         entering a blue ward room) with low clutter, pixels matching that room
         floor also count as clear floor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class FreeSpaceResult:
    is_obstructed: bool
    clear_floor_ratio: float
    edge_density: float
    vertical_edge_density: float
    threshold_rect: Tuple[int, int, int, int]
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "is_obstructed":         self.is_obstructed,
            "clear_floor_ratio":     round(self.clear_floor_ratio, 3),
            "edge_density":          round(self.edge_density, 3),
            "vertical_edge_density": round(self.vertical_edge_density, 3),
            "threshold_rect":        list(self.threshold_rect),
            "reason":                self.reason,
        }


class ThresholdFreeSpaceChecker:
    """
    Stateful, environment-agnostic doorway threshold free-space checker.
    """

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        self.bottom_ratio: float = float(cfg.get("threshold_band_bottom_ratio", 0.30))
        self.side_trim_ratio: float = float(cfg.get("threshold_side_trim_ratio", 0.10))
        self.min_clear_floor_ratio: float = float(cfg.get("min_clear_floor_ratio", 0.55))
        self.max_chroma_diff: float = float(cfg.get("max_chroma_diff", 12.0))
        self.max_lightness_diff: float = float(cfg.get("max_lightness_diff", 65.0))
        self.max_threshold_edge_density: float = float(cfg.get("max_threshold_edge_density", 0.045))
        self.max_vertical_edge_density: float = float(cfg.get("max_vertical_edge_density", 0.035))
        self.max_floor_sample_edge_density: float = float(cfg.get("max_floor_sample_edge_density", 0.08))

        self._floor_lab: Optional[np.ndarray] = None
        self.last_result: Optional[FreeSpaceResult] = None

    def reset(self) -> None:
        self._floor_lab = None
        self.last_result = None

    def _compute_threshold_rect(
        self, frame_shape: Tuple[int, ...], doorway_box: dict
    ) -> Tuple[int, int, int, int]:
        fh, fw = frame_shape[:2]
        dw_x1 = max(0, min(int(doorway_box["x1"]), fw - 1))
        dw_y1 = max(0, min(int(doorway_box["y1"]), fh - 1))
        dw_x2 = max(dw_x1 + 1, min(int(doorway_box["x2"]), fw))
        dw_y2 = max(dw_y1 + 1, min(int(doorway_box["y2"]), fh))

        dw_w = dw_x2 - dw_x1
        dw_h = dw_y2 - dw_y1

        trim_px = int(dw_w * self.side_trim_ratio)
        tx1 = min(dw_x2 - 1, dw_x1 + trim_px)
        tx2 = max(tx1 + 1, dw_x2 - trim_px)
        ty1 = max(dw_y1, int(dw_y2 - dw_h * self.bottom_ratio))
        ty2 = dw_y2
        return tx1, ty1, tx2, ty2

    def _update_floor_reference(self, bgr_frame: np.ndarray) -> Optional[np.ndarray]:
        fh, fw = bgr_frame.shape[:2]
        fx1, fx2 = int(0.35 * fw), int(0.65 * fw)
        fy1, fy2 = int(0.86 * fh), int(0.97 * fh)
        if fx2 <= fx1 or fy2 <= fy1:
            return self._floor_lab

        fg_bgr = bgr_frame[fy1:fy2, fx1:fx2]
        fg_gray = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2GRAY)
        fg_edge_density = float(np.mean(cv2.Canny(fg_gray, 50, 140) > 0))

        fg_lab = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        sample_median = np.median(fg_lab.reshape(-1, 3), axis=0)

        if fg_edge_density <= self.max_floor_sample_edge_density:
            if self._floor_lab is None:
                self._floor_lab = sample_median
            else:
                self._floor_lab = 0.7 * self._floor_lab + 0.3 * sample_median
        elif self._floor_lab is None:
            return sample_median

        return self._floor_lab

    def _matches_lab(self, roi_lab: np.ndarray, ref_lab: np.ndarray) -> np.ndarray:
        l_diff = np.abs(roi_lab[:, :, 0] - ref_lab[0])
        chroma_dist = np.hypot(roi_lab[:, :, 1] - ref_lab[1], roi_lab[:, :, 2] - ref_lab[2])
        return (chroma_dist <= self.max_chroma_diff) & (l_diff <= self.max_lightness_diff)

    def _detect_room_floor_ref(
        self, roi_lab: np.ndarray, edge_density: float, vert_edge_density: float
    ) -> Optional[np.ndarray]:
        """
        If the threshold is smooth (low clutter) and both outer strips AND top-center
        of the threshold share the same cohesive Lab color (e.g., entering a room with
        a different floor color than the corridor), return that room floor color.
        A bounded box/obstacle inside the threshold fails outer-corner/top continuity.
        """
        if edge_density > self.max_threshold_edge_density or vert_edge_density > self.max_vertical_edge_density:
            return None
        h, w = roi_lab.shape[:2]
        side_w = max(3, int(0.08 * w))
        top_h = max(3, int(0.10 * h))
        left_med = np.median(roi_lab[:, :side_w, :].reshape(-1, 3), axis=0)
        right_med = np.median(roi_lab[:, -side_w:, :].reshape(-1, 3), axis=0)
        top_med = np.median(roi_lab[:top_h, int(0.35 * w):int(0.65 * w), :].reshape(-1, 3), axis=0)

        lr_chroma = float(np.hypot(left_med[1] - right_med[1], left_med[2] - right_med[2]))
        lr_l = float(abs(left_med[0] - right_med[0]))
        lt_chroma = float(np.hypot(left_med[1] - top_med[1], left_med[2] - top_med[2]))
        lt_l = float(abs(left_med[0] - top_med[0]))
        rt_chroma = float(np.hypot(right_med[1] - top_med[1], right_med[2] - top_med[2]))
        rt_l = float(abs(right_med[0] - top_med[0]))

        # All 3 agree, OR top-center agrees with at least one unobstructed side strip
        # (handles an open door leaf resting along one side of the doorway frame)
        if lr_chroma <= self.max_chroma_diff and lr_l <= self.max_lightness_diff and lt_chroma <= self.max_chroma_diff and lt_l <= self.max_lightness_diff:
            return (left_med + right_med + top_med) / 3.0
        if lt_chroma <= self.max_chroma_diff and lt_l <= self.max_lightness_diff:
            return 0.5 * (left_med + top_med)
        if rt_chroma <= self.max_chroma_diff and rt_l <= self.max_lightness_diff:
            return 0.5 * (right_med + top_med)
        return None

    def check(self, bgr_frame: Optional[np.ndarray], doorway_box: dict) -> FreeSpaceResult:
        if bgr_frame is None or bgr_frame.size == 0 or not doorway_box:
            return FreeSpaceResult(
                is_obstructed=False,
                clear_floor_ratio=1.0,
                edge_density=0.0,
                vertical_edge_density=0.0,
                threshold_rect=(0, 0, 0, 0),
                reason="skipped_missing_input",
            )

        tx1, ty1, tx2, ty2 = self._compute_threshold_rect(bgr_frame.shape, doorway_box)
        if (tx2 - tx1) < 10 or (ty2 - ty1) < 10:
            return FreeSpaceResult(
                is_obstructed=False,
                clear_floor_ratio=1.0,
                edge_density=0.0,
                vertical_edge_density=0.0,
                threshold_rect=(tx1, ty1, tx2, ty2),
                reason="threshold_roi_too_small",
            )

        floor_ref = self._update_floor_reference(bgr_frame)
        if floor_ref is None:
            return FreeSpaceResult(
                is_obstructed=False,
                clear_floor_ratio=1.0,
                edge_density=0.0,
                vertical_edge_density=0.0,
                threshold_rect=(tx1, ty1, tx2, ty2),
                reason="no_floor_reference",
            )

        roi_bgr = bgr_frame[ty1:ty2, tx1:tx2]
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(roi_gray, 50, 140) > 0
        edge_density = float(np.mean(edges))

        gx = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3))
        vert_edge_density = float(np.mean(gx > 45.0))

        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        floor_mask = self._matches_lab(roi_lab, floor_ref)

        # Allow cohesive room-floor transition across doorway sill
        room_ref = self._detect_room_floor_ref(roi_lab, edge_density, vert_edge_density)
        if room_ref is not None:
            floor_mask = floor_mask | self._matches_lab(roi_lab, room_ref)

        clear_floor_ratio = float(np.mean(floor_mask & (~edges)))

        reasons = []
        if clear_floor_ratio < self.min_clear_floor_ratio:
            reasons.append(f"clear_floor {clear_floor_ratio:.0%} < {self.min_clear_floor_ratio:.0%}")
        if edge_density > self.max_threshold_edge_density:
            reasons.append(f"edge_clutter {edge_density:.0%} > {self.max_threshold_edge_density:.0%}")
        if vert_edge_density > self.max_vertical_edge_density:
            reasons.append(f"vertical_clutter {vert_edge_density:.0%} > {self.max_vertical_edge_density:.0%}")

        res = FreeSpaceResult(
            is_obstructed=len(reasons) > 0,
            clear_floor_ratio=clear_floor_ratio,
            edge_density=edge_density,
            vertical_edge_density=vert_edge_density,
            threshold_rect=(tx1, ty1, tx2, ty2),
            reason="; ".join(reasons) if reasons else f"clear_floor {clear_floor_ratio:.0%}",
        )
        self.last_result = res
        return res
