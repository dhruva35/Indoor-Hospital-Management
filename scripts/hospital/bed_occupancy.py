"""
scripts/hospital/bed_occupancy.py
==================================
Layer 3 — Use Case Script (Hospital Ward Monitor)
Use Case: Bed Occupancy Check

What it does
------------
Checks whether a patient is present in a registered bed's mattress zone.
Uses the base YOLO detector's existing "person" class — no new model training needed.

Input
-----
- RGB frame (numpy array)
- Detector output: list of YOLO detections from src/detector.py
- Mattress zone polygon from config/hospital/patient_overrides/bed_XX.yaml
- BedStateRegistry instance
- Ward config dict

Output (dict)
-------------
{
    "bed_id": "BED_01",
    "occupancy_state": "occupied" | "empty" | "unknown",
    "occupancy_confidence": 0.0–1.0,
    "reason": "...",
    "timestamp": <epoch>,
    "detections_in_zone": [...]
}
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from src.bed_state_registry import BedStateRegistry, OccupancyState


# ---------------------------------------------------------------------------
# Helper: check if a bbox centre or overlap falls within mattress zone polygon
# ---------------------------------------------------------------------------

def _bbox_overlaps_zone(
    box: dict,
    zone_polygon: list,
    min_overlap_ratio: float = 0.30,
) -> bool:
    """
    Check if a detection bbox overlaps the mattress zone polygon by at least
    min_overlap_ratio of the box's area.

    For simplicity, we use the polygon's axis-aligned bounding box (AABB).
    A full polygon test can be added when site survey provides exact coords.
    """
    if not zone_polygon:
        return False

    # Compute AABB of zone polygon
    xs = [p[0] for p in zone_polygon]
    ys = [p[1] for p in zone_polygon]
    z_x1, z_y1, z_x2, z_y2 = min(xs), min(ys), max(xs), max(ys)

    # Intersection
    ix1 = max(box["x1"], z_x1)
    iy1 = max(box["y1"], z_y1)
    ix2 = min(box["x2"], z_x2)
    iy2 = min(box["y2"], z_y2)

    if ix2 <= ix1 or iy2 <= iy1:
        return False  # no overlap

    inter_area = (ix2 - ix1) * (iy2 - iy1)
    box_area   = max((box["x2"] - box["x1"]) * (box["y2"] - box["y1"]), 1)
    return (inter_area / box_area) >= min_overlap_ratio


# ---------------------------------------------------------------------------
# Main checker class
# ---------------------------------------------------------------------------

class BedOccupancyChecker:
    """
    Checks occupancy for one or more registered beds per frame.

    Parameters
    ----------
    registry : BedStateRegistry — shared state tracker
    cfg      : ward config dict (from ward_defaults.yaml)
    """

    def __init__(self, registry: BedStateRegistry, cfg: dict):
        self._registry = registry
        self._cfg      = cfg
        occ_cfg = cfg.get("bed_occupancy", {})
        self._conf_threshold  = occ_cfg.get("confidence_threshold", 0.60)
        self._min_overlap     = occ_cfg.get("min_overlap_ratio", 0.30)
        self._occupancy_classes = set(
            cfg.get("bed_occupancy_classes", ["person"])
        )

    def check_bed(
        self,
        bed_id: str,
        detections: list[dict],
        mattress_polygon: list,
        frame: Optional[np.ndarray] = None,  # reserved for future crop saving
    ) -> dict:
        """
        Process one frame for one bed.

        Parameters
        ----------
        bed_id           : e.g. "BED_01"
        detections       : list of dicts from src/detector.py
                           Each: {x1, y1, x2, y2, confidence, class_name, ...}
        mattress_polygon : [[x,y], ...] pixel coords from bed_XX.yaml
        frame            : optional — not used yet, reserved for evidence crops

        Returns
        -------
        dict with occupancy result
        """
        # Filter to relevant classes
        relevant = [
            d for d in detections
            if d.get("class_name") in self._occupancy_classes
            and d.get("confidence", 0) >= self._conf_threshold
        ]

        # Find detections inside the mattress zone
        in_zone = [
            d for d in relevant
            if _bbox_overlaps_zone(d, mattress_polygon, self._min_overlap)
        ]

        detected    = len(in_zone) > 0
        confidence  = max((d["confidence"] for d in in_zone), default=0.0)
        reason      = (
            f"{len(in_zone)} person(s) detected in mattress zone"
            if detected
            else "No person in mattress zone"
        )

        # Update registry (handles hysteresis / hold timers)
        rec = self._registry.update_occupancy(
            bed_id=bed_id,
            detected=detected,
            confidence=confidence,
            reason=reason,
        )

        return {
            "bed_id":               bed_id,
            "occupancy_state":      rec.occupancy_state.value,
            "occupancy_confidence": round(rec.occupancy_confidence, 3),
            "reason":               rec.occupancy_reason,
            "timestamp":            rec.occupancy_last_updated,
            "detections_in_zone":   in_zone,
        }

    def check_all_beds(
        self,
        detections: list[dict],
        bed_zones: dict[str, list],     # {bed_id: mattress_polygon}
    ) -> list[dict]:
        """
        Run check_bed for every registered bed in one call.

        Parameters
        ----------
        detections : YOLO detections for the current frame
        bed_zones  : dict mapping bed_id to mattress polygon coords
        """
        results = []
        for bed_id, polygon in bed_zones.items():
            result = self.check_bed(bed_id, detections, polygon)
            results.append(result)
        return results
