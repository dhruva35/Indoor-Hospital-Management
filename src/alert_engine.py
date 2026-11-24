"""
src/alert_engine.py
====================
Layer 1 — Standard Base Engine (Hospital Ward Monitor)

Clinical alert priority system.

Priorities
----------
P1  Immediate    — safety-critical, act now
P2  Urgent       — clinical attention needed soon
P3  Advisory     — log and monitor

Rules
-----
- Alerts persist for configurable durations (P1: 30s, P2: 60s, P3: 120s).
- De-duplicated per (bed_id, condition_key) — won't re-fire until resolved.
- Each alert carries: bed_id, condition_key, value, confidence, timestamp,
  optional cropped_image_path.
- alert_engine never makes clinical decisions itself — only receives them
  from use-case scripts and routes/stores them.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class AlertPriority(str, Enum):
    P1 = "P1"  # Immediate
    P2 = "P2"  # Urgent
    P3 = "P3"  # Advisory


PRIORITY_PERSISTENCE: Dict[AlertPriority, float] = {
    AlertPriority.P1: 30.0,
    AlertPriority.P2: 60.0,
    AlertPriority.P3: 120.0,
}

PRIORITY_LABEL: Dict[AlertPriority, str] = {
    AlertPriority.P1: "Immediate",
    AlertPriority.P2: "Urgent",
    AlertPriority.P3: "Advisory",
}


@dataclass
class Alert:
    alert_id: str
    priority: AlertPriority
    bed_id: str
    condition_key: str              # e.g. "doorway_blocked", "bed_empty_unexpected"
    description: str
    value: Optional[str] = None    # e.g. "blocked 12s", "empty 75s"
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    cropped_image_path: Optional[str] = None
    resolved: bool = False
    resolved_at: Optional[float] = None

    def is_expired(self, cfg_overrides: Optional[Dict] = None) -> bool:
        """Check whether this alert's persistence window has elapsed."""
        persistence = PRIORITY_PERSISTENCE[self.priority]
        if cfg_overrides:
            persistence = cfg_overrides.get(self.priority.value, persistence)
        return (time.time() - self.timestamp) > persistence

    def to_dict(self) -> dict:
        return {
            "alert_id":           self.alert_id,
            "priority":           self.priority.value,
            "priority_label":     PRIORITY_LABEL[self.priority],
            "bed_id":             self.bed_id,
            "condition_key":      self.condition_key,
            "description":        self.description,
            "value":              self.value,
            "confidence":         round(self.confidence, 3),
            "timestamp":          self.timestamp,
            "cropped_image_path": self.cropped_image_path,
            "resolved":           self.resolved,
            "resolved_at":        self.resolved_at,
        }


class AlertEngine:
    """
    Receives alert signals from use-case scripts and manages their lifecycle.

    Usage
    -----
    engine = AlertEngine(cfg=ward_defaults)
    engine.raise_alert("BED_01", "doorway_blocked", AlertPriority.P1,
                        "Main entrance blocked", value="15s", confidence=0.9)
    active = engine.active_alerts()
    engine.resolve("BED_01", "doorway_blocked")
    """

    def __init__(self, cfg: dict):
        self._cfg = cfg
        # Key: (bed_id, condition_key) → Alert
        self._active: Dict[tuple, Alert] = {}
        # Historical log — all alerts ever raised this session
        self._history: List[Alert] = []

    # ------------------------------------------------------------------
    # Raising alerts
    # ------------------------------------------------------------------

    def raise_alert(
        self,
        bed_id: str,
        condition_key: str,
        priority: AlertPriority,
        description: str,
        value: Optional[str] = None,
        confidence: float = 0.0,
        cropped_image_path: Optional[str] = None,
    ) -> Alert:
        """
        Raise or refresh an alert. If the same (bed_id, condition_key) is already
        active and not expired, it is NOT re-raised (de-duplication).
        """
        key = (bed_id, condition_key)
        existing = self._active.get(key)

        if existing and not existing.resolved and not existing.is_expired():
            # Refresh value/confidence without resetting timestamp
            existing.value      = value
            existing.confidence = confidence
            return existing

        alert = Alert(
            alert_id=str(uuid.uuid4()),
            priority=priority,
            bed_id=bed_id,
            condition_key=condition_key,
            description=description,
            value=value,
            confidence=confidence,
            cropped_image_path=cropped_image_path,
        )
        self._active[key] = alert
        self._history.append(alert)
        return alert

    # ------------------------------------------------------------------
    # Resolving alerts
    # ------------------------------------------------------------------

    def resolve(self, bed_id: str, condition_key: str) -> bool:
        """Mark an alert as resolved. Returns True if one was found."""
        key = (bed_id, condition_key)
        alert = self._active.get(key)
        if alert and not alert.resolved:
            alert.resolved    = True
            alert.resolved_at = time.time()
            return True
        return False

    def resolve_all_for_bed(self, bed_id: str) -> int:
        """Resolve all active alerts for a given bed. Returns count resolved."""
        count = 0
        for (b_id, _), alert in self._active.items():
            if b_id == bed_id and not alert.resolved:
                alert.resolved    = True
                alert.resolved_at = time.time()
                count += 1
        return count

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def active_alerts(self) -> List[Alert]:
        """Return all non-resolved, non-expired alerts."""
        result = []
        for alert in self._active.values():
            if not alert.resolved and not alert.is_expired():
                result.append(alert)
        return sorted(result, key=lambda a: a.priority.value)

    def active_alerts_for_bed(self, bed_id: str) -> List[Alert]:
        return [a for a in self.active_alerts() if a.bed_id == bed_id]

    def history(self) -> List[dict]:
        return [a.to_dict() for a in self._history]

    def cleanup_expired(self) -> int:
        """Remove expired resolved alerts from active dict. Returns count removed."""
        to_remove = [
            k for k, a in self._active.items()
            if a.resolved or a.is_expired()
        ]
        for k in to_remove:
            del self._active[k]
        return len(to_remove)
