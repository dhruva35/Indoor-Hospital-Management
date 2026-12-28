"""
tests/test_free_space_checker.py
=================================
Unit tests for src/free_space_checker.py (Option 5 class-agnostic gate)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import pytest

from src.free_space_checker import ThresholdFreeSpaceChecker


@pytest.fixture
def cfg():
    return {
        "threshold_band_bottom_ratio": 0.40,
        "threshold_side_trim_ratio": 0.10,
        "min_clear_floor_ratio": 0.55,
        "max_chroma_diff": 12.0,
        "max_lightness_diff": 65.0,
        "max_threshold_edge_density": 0.045,
        "max_vertical_edge_density": 0.035,
        "max_floor_sample_edge_density": 0.08,
    }


@pytest.fixture
def doorway_box():
    return {"x1": 160, "y1": 80, "x2": 480, "y2": 420}


def make_clean_corridor(h=480, w=640, floor_bgr=(215, 215, 210), upper_bgr=(120, 120, 120)):
    """Create a synthetic corridor frame: upper walls/room + uniform light floor."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:250, :] = upper_bgr
    img[250:, :] = floor_bgr
    return img


class TestThresholdFreeSpaceChecker:
    def test_clean_floor_doorway_is_clear(self, cfg, doorway_box):
        img = make_clean_corridor()
        checker = ThresholdFreeSpaceChecker(cfg)
        res = checker.check(img, doorway_box)
        assert res.is_obstructed is False
        assert res.clear_floor_ratio >= 0.90

    def test_unseen_colored_box_in_threshold_blocks(self, cfg, doorway_box):
        """An unseen cardboard-colored box sitting in the bottom of the doorway must trigger."""
        img = make_clean_corridor()
        # Paint brown cardboard box inside lower threshold (y: 300..420, x: 220..420)
        cv2.rectangle(img, (220, 300), (420, 420), (60, 110, 165), -1)
        checker = ThresholdFreeSpaceChecker(cfg)
        res = checker.check(img, doorway_box)
        assert res.is_obstructed is True
        assert res.clear_floor_ratio < 0.55

    def test_shadow_on_floor_stays_clear(self, cfg, doorway_box):
        """Moderate floor shadow alters brightness but keeps chroma consistent -> clear."""
        img = make_clean_corridor(floor_bgr=(215, 215, 210))
        # Cast subtle shadow (-35 intensity across threshold)
        img[290:420, 180:460] = (180, 180, 175)
        checker = ThresholdFreeSpaceChecker(cfg)
        res = checker.check(img, doorway_box)
        assert res.is_obstructed is False

    def test_object_high_in_upper_doorway_does_not_block(self, cfg, doorway_box):
        """Objects visible deep in the room above the threshold strip are ignored."""
        img = make_clean_corridor()
        # High colored monitor/bed visible at y=100..220 (above bottom 40% strip y>=284)
        cv2.rectangle(img, (220, 100), (420, 220), (30, 50, 200), -1)
        checker = ThresholdFreeSpaceChecker(cfg)
        res = checker.check(img, doorway_box)
        assert res.is_obstructed is False

    def test_white_textured_object_caught_by_edge_clutter(self, cfg, doorway_box):
        """Floor-colored obstacle with structural edges/grid is caught via edge clutter."""
        img = make_clean_corridor(floor_bgr=(215, 215, 210))
        # Draw white-ish wire rack / grid lines inside threshold band
        for x in range(200, 440, 12):
            cv2.line(img, (x, 290), (x, 415), (90, 90, 90), 2)
        for y in range(290, 415, 14):
            cv2.line(img, (200, y), (440, y), (90, 90, 90), 2)
        checker = ThresholdFreeSpaceChecker(cfg)
        res = checker.check(img, doorway_box)
        assert res.is_obstructed is True
        assert "edge_clutter" in res.reason

    def test_foreground_dynamic_obstacle_does_not_poison_floor_ref(self, cfg, doorway_box):
        """
        Frame 1 calibrates clean floor; Frame 2 drops a cluttered dynamic obstacle
        over the bottom-center sample; rolling floor profile must stay preserved.
        """
        checker = ThresholdFreeSpaceChecker(cfg)
        clean_img = make_clean_corridor(floor_bgr=(215, 215, 210))
        checker.check(clean_img, doorway_box)
        saved_lab = checker._floor_lab.copy()

        # Cluttered object steps into bottom-center foreground (y: 410..470, x: 220..420)
        cluttered_fg = clean_img.copy()
        for x in range(220, 420, 8):
            cv2.line(cluttered_fg, (x, 410), (x, 470), (20, 40, 180), 2)
        checker.check(cluttered_fg, doorway_box)

        # Rolling floor reference must remain equal to original clean floor
        assert np.allclose(checker._floor_lab, saved_lab, atol=1e-4)

    def test_missing_inputs_do_not_crash(self, cfg, doorway_box):
        checker = ThresholdFreeSpaceChecker(cfg)
        res_none = checker.check(None, doorway_box)
        assert res_none.is_obstructed is False
        res_empty_dw = checker.check(make_clean_corridor(), {})
        assert res_empty_dw.is_obstructed is False

    def test_room_floor_color_transition_stays_clear(self, cfg, doorway_box):
        """Grey hallway entering a clean blue-floored ward room must stay CLEAR."""
        img = make_clean_corridor(floor_bgr=(215, 215, 210))
        # Paint blue vinyl floor cleanly across the doorway threshold (edge-to-edge)
        img[260:420, 140:500] = (230, 175, 110)
        checker = ThresholdFreeSpaceChecker(cfg)
        res = checker.check(img, doorway_box)
        assert res.is_obstructed is False
        assert res.clear_floor_ratio >= 0.85
