"""
src/bed_state_registry.py
=========================
Layer 1 — Standard Base Engine (Hospital Ward Monitor)

Per-bed zone state tracker.
Extends the same pattern as AssetStateRegistry in the container project.

Each bed has:
  - occupancy_state: occupied | empty | unknown
  - per-zone confidence and last-seen timestamps
  - alert countdown timers
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class OccupancyState(str, Enum):
    OCCUPIED = "occupied"
    EMPTY    = "empty"
    UNKNOWN  = "unknown"


@dataclass
class BedRecord:
    bed_id: str
    label: str = ""
    active: bool = True

    # Occupancy
    occupancy_state: OccupancyState = OccupancyState.UNKNOWN
    occupancy_confidence: float = 0.0
    occupancy_reason: str = ""
    occupancy_last_updated: float = field(default_factory=time.time)

    # Consecutive frame counts (for hysteresis)
    _consecutive_occupied: int = field(default=0, repr=False)
    _consecutive_empty: int    = field(default=0, repr=False)

    # Per-zone state
    last_seen_per_zone: Dict[str, float] = field(default_factory=dict)
    confidence_per_zone: Dict[str, float] = field(default_factory=dict)

    # Alert tracking
    empty_alert_started: Optional[float] = None   # epoch when unexpected empty started

    def to_dict(self) -> dict:
        return {
            "bed_id":               self.bed_id,
            "label":                self.label,
            "active":               self.active,
            "occupancy_state":      self.occupancy_state.value,
            "occupancy_confidence": round(self.occupancy_confidence, 3),
            "occupancy_reason":     self.occupancy_reason,
            "occupancy_last_updated": self.occupancy_last_updated,
            "last_seen_per_zone":   self.last_seen_per_zone,
            "confidence_per_zone":  self.confidence_per_zone,
        }


class BedStateRegistry:
    """
    Maintains state for all registered beds in the ward.

    Usage
    -----
    registry = BedStateRegistry(cfg=ward_defaults)
    registry.register_bed("BED_01", label="Bed 1")
    registry.update_occupancy("BED_01", detected=True, confidence=0.85, reason="person in mattress zone")
    state = registry.get_bed("BED_01")
    """

    def __init__(self, cfg: dict):
        self._beds: Dict[str, BedRecord] = {}
        self._cfg = cfg
        occ_cfg = cfg.get("bed_occupancy", {})
        self._required_occupied: int = occ_cfg.get("consecutive_frames_required", 3)
        self._required_empty: int    = occ_cfg.get("consecutive_frames_required", 3)
        self._empty_hold_s: float    = occ_cfg.get("empty_hold_seconds", 5.0)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_bed(self, bed_id: str, label: str = "", active: bool = True) -> BedRecord:
        if bed_id not in self._beds:
            self._beds[bed_id] = BedRecord(bed_id=bed_id, label=label, active=active)
        return self._beds[bed_id]

    def deregister_bed(self, bed_id: str) -> None:
        self._beds.pop(bed_id, None)

    # ------------------------------------------------------------------
    # Updates
    # ------------------------------------------------------------------

    def update_occupancy(
        self,
        bed_id: str,
        detected: bool,
        confidence: float,
        reason: str = "",
    ) -> BedRecord:
        """
        Update occupancy for one bed based on current frame detection result.

        Parameters
        ----------
        bed_id    : registered bed identifier
        detected  : True if person detected in mattress zone this frame
        confidence: YOLO detection confidence (0–1)
        reason    : human-readable explanation for logging
        """
        rec = self._beds.get(bed_id)
        if rec is None:
            rec = self.register_bed(bed_id)

        now = time.time()

        if detected:
            rec._consecutive_occupied += 1
            rec._consecutive_empty = 0
        else:
            # Apply hold timer: don't flip to empty immediately
            if rec.occupancy_state == OccupancyState.OCCUPIED:
                time_since_last_seen = now - rec.occupancy_last_updated
                if time_since_last_seen < self._empty_hold_s:
                    # Still within hold window — keep occupied
                    return rec
            rec._consecutive_empty += 1
            rec._consecutive_occupied = 0

        # Flip state only after required consecutive frames
        if detected and rec._consecutive_occupied >= self._required_occupied:
            rec.occupancy_state = OccupancyState.OCCUPIED
            rec.empty_alert_started = None           # cancel empty alert timer
        elif not detected and rec._consecutive_empty >= self._required_empty:
            if rec.occupancy_state != OccupancyState.EMPTY:
                rec.empty_alert_started = now        # start empty alert timer
            rec.occupancy_state = OccupancyState.EMPTY
        elif rec.occupancy_state == OccupancyState.UNKNOWN:
            pass  # stay unknown until enough frames

        rec.occupancy_confidence    = confidence
        rec.occupancy_reason        = reason
        rec.occupancy_last_updated  = now

        return rec

    def update_zone_confidence(
        self, bed_id: str, zone_name: str, confidence: float
    ) -> None:
        rec = self._beds.get(bed_id)
        if rec:
            rec.confidence_per_zone[zone_name] = confidence
            rec.last_seen_per_zone[zone_name]  = time.time()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_bed(self, bed_id: str) -> Optional[BedRecord]:
        return self._beds.get(bed_id)

    def all_beds(self) -> list[BedRecord]:
        return list(self._beds.values())

    def beds_needing_alert(self, cfg: dict) -> list[BedRecord]:
        """Return beds whose empty-alert timer has expired."""
        threshold_s = (
            cfg.get("alerts", {}).get("bed_empty_unexpected_p2_seconds", 60)
        )
        now = time.time()
        result = []
        for rec in self._beds.values():
            if (
                rec.empty_alert_started is not None
                and (now - rec.empty_alert_started) >= threshold_s
            ):
                result.append(rec)
        return result

    def dump(self) -> list[dict]:
        return [r.to_dict() for r in self._beds.values()]
