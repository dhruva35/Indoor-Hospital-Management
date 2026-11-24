"""
tests/test_alert_engine.py
===========================
Unit tests for src/alert_engine.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.alert_engine import AlertEngine, AlertPriority, PRIORITY_PERSISTENCE


@pytest.fixture
def cfg():
    return {
        "alerts": {
            "p1": {"persistence_seconds": 30},
            "p2": {"persistence_seconds": 60},
            "p3": {"persistence_seconds": 120},
        }
    }


@pytest.fixture
def engine(cfg):
    return AlertEngine(cfg)


class TestAlertEngine:
    def test_raise_alert_returns_alert(self, engine):
        a = engine.raise_alert(
            "BED_01", "doorway_blocked", AlertPriority.P1,
            "Doorway blocked", confidence=0.9
        )
        assert a.alert_id is not None
        assert a.priority == AlertPriority.P1

    def test_active_alerts_includes_raised(self, engine):
        engine.raise_alert("BED_01", "doorway_blocked", AlertPriority.P1, "test")
        active = engine.active_alerts()
        assert len(active) == 1

    def test_resolve_removes_from_active(self, engine):
        engine.raise_alert("BED_01", "doorway_blocked", AlertPriority.P2, "test")
        engine.resolve("BED_01", "doorway_blocked")
        active = engine.active_alerts()
        assert len(active) == 0

    def test_deduplication_no_double_fire(self, engine):
        a1 = engine.raise_alert("BED_01", "doorway_blocked", AlertPriority.P2, "first")
        a2 = engine.raise_alert("BED_01", "doorway_blocked", AlertPriority.P2, "second")
        # Same alert_id — de-duplicated
        assert a1.alert_id == a2.alert_id
        assert len(engine.active_alerts()) == 1

    def test_different_conditions_both_active(self, engine):
        engine.raise_alert("BED_01", "doorway_blocked",        AlertPriority.P1, "d")
        engine.raise_alert("BED_01", "bed_empty_unexpected",   AlertPriority.P2, "b")
        assert len(engine.active_alerts()) == 2

    def test_different_beds_both_active(self, engine):
        engine.raise_alert("BED_01", "doorway_blocked", AlertPriority.P2, "d")
        engine.raise_alert("BED_02", "doorway_blocked", AlertPriority.P2, "d")
        assert len(engine.active_alerts()) == 2

    def test_to_dict_has_required_keys(self, engine):
        a = engine.raise_alert("BED_01", "test_cond", AlertPriority.P3, "desc")
        d = a.to_dict()
        required = {
            "alert_id", "priority", "priority_label", "bed_id",
            "condition_key", "description", "value", "confidence",
            "timestamp", "resolved",
        }
        assert required.issubset(set(d.keys()))

    def test_resolve_all_for_bed(self, engine):
        engine.raise_alert("BED_01", "cond_a", AlertPriority.P2, "a")
        engine.raise_alert("BED_01", "cond_b", AlertPriority.P3, "b")
        engine.raise_alert("BED_02", "cond_a", AlertPriority.P2, "c")
        engine.resolve_all_for_bed("BED_01")
        active = engine.active_alerts()
        # Only BED_02 alert remains
        assert all(a.bed_id == "BED_02" for a in active)

    def test_history_preserved_after_resolve(self, engine):
        engine.raise_alert("BED_01", "doorway_blocked", AlertPriority.P1, "test")
        engine.resolve("BED_01", "doorway_blocked")
        assert len(engine.history()) == 1

    def test_active_alerts_for_bed(self, engine):
        engine.raise_alert("BED_01", "cond_a", AlertPriority.P1, "a")
        engine.raise_alert("BED_02", "cond_a", AlertPriority.P2, "b")
        result = engine.active_alerts_for_bed("BED_01")
        assert len(result) == 1
        assert result[0].bed_id == "BED_01"
