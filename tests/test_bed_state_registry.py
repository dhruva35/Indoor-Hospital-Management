"""
tests/test_bed_state_registry.py
=================================
Unit tests for src/bed_state_registry.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from src.bed_state_registry import BedStateRegistry, OccupancyState


@pytest.fixture
def cfg():
    return {
        "bed_occupancy": {
            "confidence_threshold": 0.60,
            "min_overlap_ratio": 0.30,
            "consecutive_frames_required": 3,
            "empty_hold_seconds": 0.0,  # zero for test speed
        },
        "alerts": {
            "bed_empty_unexpected_p2_seconds": 60,
        },
    }


@pytest.fixture
def registry(cfg):
    r = BedStateRegistry(cfg)
    r.register_bed("BED_01", label="Bed 1")
    return r


class TestBedStateRegistry:
    def test_initial_state_is_unknown(self, registry):
        rec = registry.get_bed("BED_01")
        assert rec.occupancy_state == OccupancyState.UNKNOWN

    def test_three_occupied_frames_flip_to_occupied(self, registry):
        for _ in range(3):
            registry.update_occupancy("BED_01", detected=True, confidence=0.85)
        rec = registry.get_bed("BED_01")
        assert rec.occupancy_state == OccupancyState.OCCUPIED

    def test_fewer_than_required_frames_stays_unknown(self, registry):
        for _ in range(2):
            registry.update_occupancy("BED_01", detected=True, confidence=0.85)
        rec = registry.get_bed("BED_01")
        assert rec.occupancy_state == OccupancyState.UNKNOWN

    def test_three_empty_frames_flip_to_empty(self, registry):
        # First get to occupied
        for _ in range(3):
            registry.update_occupancy("BED_01", detected=True, confidence=0.85)
        # Then 3 empty frames
        for _ in range(3):
            registry.update_occupancy("BED_01", detected=False, confidence=0.0)
        rec = registry.get_bed("BED_01")
        assert rec.occupancy_state == OccupancyState.EMPTY

    def test_confidence_stored_on_update(self, registry):
        registry.update_occupancy("BED_01", detected=True, confidence=0.72)
        rec = registry.get_bed("BED_01")
        assert rec.occupancy_confidence == pytest.approx(0.72)

    def test_to_dict_has_required_keys(self, registry):
        d = registry.get_bed("BED_01").to_dict()
        required = {
            "bed_id", "label", "active", "occupancy_state",
            "occupancy_confidence", "occupancy_reason", "occupancy_last_updated",
        }
        assert required.issubset(set(d.keys()))

    def test_dump_returns_list(self, registry):
        result = registry.dump()
        assert isinstance(result, list)
        assert len(result) == 1

    def test_unregistered_bed_auto_registered_on_update(self, registry):
        registry.update_occupancy("BED_99", detected=True, confidence=0.9)
        assert registry.get_bed("BED_99") is not None

    def test_all_beds_returns_all(self, registry):
        registry.register_bed("BED_02")
        assert len(registry.all_beds()) == 2
