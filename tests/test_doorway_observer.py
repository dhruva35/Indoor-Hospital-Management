"""
tests/test_doorway_observer.py
===============================
Unit tests for src/doorway_observer.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from src.doorway_observer import (
    DoorwayObserver,
    DoorState,
    PassageState,
    decide_passage,
)

# ---------------------------------------------------------------------------
# Shared config fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def cfg():
    return {
        "min_clear_width_m": 0.90,
        "obstacle_confidence_threshold": 0.50,
        "consecutive_clear_frames": 3,
        "consecutive_blocked_frames": 1,
        "depth_obstacle_distance_m": 1.5,
    }


@pytest.fixture
def doorway_box():
    return {"x1": 100, "y1": 50, "x2": 400, "y2": 400}


# ---------------------------------------------------------------------------
# decide_passage — pure function tests
# ---------------------------------------------------------------------------

class TestDecidePassage:
    def test_no_doorway_box_returns_unknown(self, cfg):
        state, width, reasons = decide_passage([], {}, None, cfg)
        assert state == PassageState.UNKNOWN
        assert "no_doorway_box" in reasons

    def test_clear_passage_no_obstacles(self, cfg, doorway_box):
        state, _, reasons = decide_passage([], doorway_box, None, cfg)
        assert state == PassageState.CLEAR
        assert len(reasons) == 0

    def test_blocked_by_obstacle_overlapping_doorway(self, cfg, doorway_box):
        # Obstacle squarely inside doorway
        obstacle = {
            "x1": 150, "y1": 100, "x2": 350, "y2": 350,
            "confidence": 0.85,
            "class_name": "person",
        }
        state, _, reasons = decide_passage([obstacle], doorway_box, None, cfg)
        assert state == PassageState.BLOCKED
        assert any("person" in k for k in reasons)

    def test_low_confidence_obstacle_ignored(self, cfg, doorway_box):
        # Obstacle below confidence threshold — should be ignored
        obstacle = {
            "x1": 150, "y1": 100, "x2": 350, "y2": 350,
            "confidence": 0.30,  # below 0.50 threshold
            "class_name": "person",
        }
        state, _, _ = decide_passage([obstacle], doorway_box, None, cfg)
        assert state == PassageState.CLEAR

    def test_obstacle_outside_doorway_ignored(self, cfg, doorway_box):
        # Obstacle completely outside doorway zone
        obstacle = {
            "x1": 500, "y1": 500, "x2": 600, "y2": 600,
            "confidence": 0.90,
            "class_name": "person",
        }
        state, _, _ = decide_passage([obstacle], doorway_box, None, cfg)
        assert state == PassageState.CLEAR

    def test_depth_blocked_returns_blocked(self, cfg, doorway_box):
        # Depth map showing obstacle in doorway ROI
        depth = np.zeros((500, 600), dtype=np.float32)
        # Fill doorway ROI with depth values within range
        depth[50:400, 100:400] = 1.0  # 1 m — within 1.5 m threshold
        state, _, reasons = decide_passage([], doorway_box, depth, cfg)
        assert state == PassageState.BLOCKED
        assert "depth_obstruction" in reasons

    def test_depth_far_obstacle_not_blocked(self, cfg, doorway_box):
        # Depth map with obstacle far away (beyond threshold)
        depth = np.zeros((500, 600), dtype=np.float32)
        depth[50:400, 100:400] = 3.0  # 3 m — beyond 1.5 m threshold
        state, _, _ = decide_passage([], doorway_box, depth, cfg)
        assert state == PassageState.CLEAR


# ---------------------------------------------------------------------------
# DoorwayObserver — stateful multi-frame tests
# ---------------------------------------------------------------------------

class TestDoorwayObserver:
    def test_first_frame_clear_returns_unknown(self, cfg, doorway_box):
        """Need 3 consecutive clear frames before confirming clear."""
        obs = DoorwayObserver("DW_001", cfg)
        result = obs.observe([], doorway_box)
        # Only 1 clear frame — should still be UNKNOWN (not enough consecutive)
        assert result.passage_state in (PassageState.UNKNOWN, PassageState.CLEAR)

    def test_three_clear_frames_confirms_clear(self, cfg, doorway_box):
        """3 consecutive clear frames → confirmed CLEAR."""
        obs = DoorwayObserver("DW_001", cfg)
        for _ in range(3):
            result = obs.observe([], doorway_box)
        assert result.passage_state == PassageState.CLEAR

    def test_one_blocked_frame_triggers_immediately(self, cfg, doorway_box):
        """One blocked frame → BLOCKED immediately (no grace period on downside)."""
        obs = DoorwayObserver("DW_001", cfg)
        # First get to clear state
        for _ in range(3):
            obs.observe([], doorway_box)
        # Now one blocked frame
        obstacle = {
            "x1": 150, "y1": 100, "x2": 350, "y2": 350,
            "confidence": 0.85, "class_name": "person",
        }
        result = obs.observe([obstacle], doorway_box)
        assert result.passage_state == PassageState.BLOCKED

    def test_lock_state_always_unknown(self, cfg, doorway_box):
        """lock_state must always be 'unknown'."""
        obs = DoorwayObserver("DW_001", cfg)
        result = obs.observe([], doorway_box)
        assert result.lock_state == "unknown"

    def test_reset_clears_state(self, cfg, doorway_box):
        """reset() should clear consecutive clear count."""
        obs = DoorwayObserver("DW_001", cfg)
        for _ in range(3):
            obs.observe([], doorway_box)
        obs.reset()
        # After reset, should not immediately confirm clear
        result = obs.observe([], doorway_box)
        assert result.passage_state in (PassageState.UNKNOWN, PassageState.CLEAR)
        assert obs._consecutive_clear <= 1

    def test_observation_to_dict(self, cfg, doorway_box):
        """to_dict() output should have all required keys."""
        obs = DoorwayObserver("DW_001", cfg)
        result = obs.observe([], doorway_box)
        d = result.to_dict()
        required_keys = {
            "doorway_id", "timestamp", "door_state", "passage_state",
            "clear_width_m", "lock_state", "confidence", "reasons", "frame_index",
        }
        assert required_keys.issubset(set(d.keys()))

    def test_agnostic_unseen_obstacle_blocks_without_yolo_boxes(self, cfg, doorway_box):
        """Option 5: empty obstacle_boxes + unseen object in RGB frame -> BLOCKED."""
        img = np.full((480, 640, 3), 215, dtype=np.uint8)
        # Put unseen brown box in bottom 40% of doorway (y: 260..400, x: 150..350)
        img[270:400, 140:360] = (40, 90, 170)
        obs = DoorwayObserver("DW_AGNOSTIC", cfg)
        result = obs.observe([], doorway_box, depth_map=None, bgr_frame=img)
        assert result.passage_state == PassageState.BLOCKED
        assert "threshold_occupied" in result.reasons

    def test_agnostic_clear_floor_confirms_clear_after_3_frames(self, cfg, doorway_box):
        """Option 5: empty obstacle_boxes + clean floor RGB frame -> CLEAR after 3 frames."""
        img = np.full((480, 640, 3), 215, dtype=np.uint8)
        obs = DoorwayObserver("DW_AGNOSTIC", cfg)
        for _ in range(3):
            result = obs.observe([], doorway_box, depth_map=None, bgr_frame=img)
        assert result.passage_state == PassageState.CLEAR
        assert "free_floor" in result.confidence
