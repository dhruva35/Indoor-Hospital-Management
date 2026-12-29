"""
Unit tests for pure-Python ROS 2 helpers in src/ros2_node.py.
Runs on Windows/Linux without requiring rclpy or ROS 2 installed.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from src.ros2_node import (
    TOPIC_BED_OCCUPANCY,
    TOPIC_DETECTIONS,
    TOPIC_DOORWAY_OBS,
    TOPIC_HAZARD_OBS,
    TOPIC_VIEW_QUALITY,
    build_frame_messages,
    decode_compressed_image,
    decode_raw_depth,
    decode_raw_image,
    encode_jpeg,
    extract_pose_from_odometry,
    load_detection_config_resolved,
    resolve_runtime_path,
    to_json,
)


def test_decode_raw_image_bgr8():
    img = np.zeros((4, 6, 3), dtype=np.uint8)
    img[:, :] = (10, 20, 30)  # B=10, G=20, R=30
    out = decode_raw_image(img.tobytes(), 4, 6, "bgr8")
    assert out is not None
    assert out.shape == (4, 6, 3)
    assert tuple(out[0, 0]) == (10, 20, 30)


def test_decode_raw_image_rgb8_swaps_to_bgr():
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[:, :] = (200, 100, 50)  # R=200, G=100, B=50
    out = decode_raw_image(rgb.tobytes(), 4, 6, "rgb8")
    assert out is not None
    assert tuple(out[0, 0]) == (50, 100, 200)  # BGR


def test_decode_raw_image_respects_row_step_padding():
    w, h = 4, 3
    pad = 5
    step = w * 3 + pad
    buf = np.zeros((h, step), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            buf[y, x * 3 : x * 3 + 3] = (1, 2, 3)
        buf[y, w * 3 :] = 255  # padding garbage must be ignored
    out = decode_raw_image(buf.tobytes(), h, w, "bgr8", step=step)
    assert out is not None
    assert out.shape == (h, w, 3)
    assert (out == np.array([1, 2, 3], dtype=np.uint8)).all()


def test_decode_raw_image_mono8_and_rgba8():
    gray = np.full((3, 5), 120, dtype=np.uint8)
    out_gray = decode_raw_image(gray.tobytes(), 3, 5, "mono8")
    assert out_gray is not None and out_gray.shape == (3, 5, 3)
    assert tuple(out_gray[0, 0]) == (120, 120, 120)

    rgba = np.zeros((2, 3, 4), dtype=np.uint8)
    rgba[:, :] = (255, 10, 20, 255)  # R=255, G=10, B=20, A=255
    out_rgba = decode_raw_image(rgba.tobytes(), 2, 3, "rgba8")
    assert out_rgba is not None and out_rgba.shape == (2, 3, 3)
    assert tuple(out_rgba[0, 0]) == (20, 10, 255)


def test_decode_raw_image_invalid_cases():
    assert decode_raw_image(b"", 0, 10, "bgr8") is None
    assert decode_raw_image(b"short", 10, 10, "bgr8") is None
    assert decode_raw_image(bytes(10 * 10 * 3), 10, 10, "yuv422_unknown") is None


def test_decode_raw_depth_16uc1_and_32fc1():
    d_mm = np.array([[1000, 2500], [0, 500]], dtype=np.uint16)
    out_mm = decode_raw_depth(d_mm.tobytes(), 2, 2, "16UC1")
    assert out_mm is not None and out_mm.dtype == np.float32
    assert np.isclose(out_mm[0, 0], 1.0)
    assert np.isclose(out_mm[0, 1], 2.5)
    assert np.isclose(out_mm[1, 1], 0.5)

    d_m = np.array([[1.25, 3.75]], dtype=np.float32)
    out_m = decode_raw_depth(d_m.tobytes(), 1, 2, "32FC1")
    assert out_m is not None
    assert np.allclose(out_m, d_m)


def test_compressed_jpeg_roundtrip():
    img = np.full((32, 48, 3), (40, 120, 200), dtype=np.uint8)
    jpeg = encode_jpeg(img, quality=85)
    assert jpeg is not None and len(jpeg) > 0
    decoded = decode_compressed_image(jpeg)
    assert decoded is not None and decoded.shape == img.shape
    assert np.abs(decoded.astype(np.int16) - img.astype(np.int16)).mean() < 5.0


def test_extract_pose_from_odometry_yaw_90_deg():
    yaw = math.radians(90.0)
    pose = extract_pose_from_odometry(
        pos_x=1.23456,
        pos_y=-2.5,
        qx=0.0,
        qy=0.0,
        qz=math.sin(yaw / 2.0),
        qw=math.cos(yaw / 2.0),
        source="ground_truth",
    )
    assert np.isclose(pose["x"], 1.2346)
    assert np.isclose(pose["y"], -2.5)
    assert np.isclose(pose["yaw_deg"], 90.0, atol=0.1)
    assert pose["source"] == "ground_truth"


def test_build_frame_messages_and_json_serialization():
    result = {
        "timestamp": 123.45,
        "quality": {"quality": "GOOD", "blur_score": np.float32(150.2)},
        "detections": [{"class_name": "doorway", "confidence": np.float32(0.93)}],
        "doorway": {"passage_state": "clear", "doorway_id": "AUTO_DOORWAY"},
        "bed_occupancy": [{"bed_id": "BED_01", "occupancy_state": "occupied"}],
        "hazards": [],
        "alerts": [],
    }
    pose = {"x": 1.0, "y": 2.0, "yaw_deg": 45.0, "source": "odom"}
    msgs = build_frame_messages(result, pose, frame_seq=7, stamp_sec=100.5)

    assert TOPIC_VIEW_QUALITY in msgs
    assert TOPIC_DETECTIONS in msgs
    assert TOPIC_DOORWAY_OBS in msgs
    assert TOPIC_BED_OCCUPANCY in msgs
    assert TOPIC_HAZARD_OBS not in msgs

    parsed = json.loads(to_json(msgs[TOPIC_DOORWAY_OBS]))
    assert parsed["passage_state"] == "clear"
    assert parsed["frame_seq"] == 7
    assert parsed["robot_pose"]["x"] == 1.0


def test_resolve_runtime_path_and_detection_config(tmp_path: Path):
    cfg_file = tmp_path / "det.yaml"
    model_file = tmp_path / "models" / "custom.onnx"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"fake")
    cfg_file.write_text("model:\n  path: models/custom.onnx\n  confidence_threshold: 0.25\n", encoding="utf-8")

    resolved = resolve_runtime_path("models/custom.onnx", share_dir=tmp_path)
    assert Path(resolved) == model_file.resolve()

    loaded = load_detection_config_resolved(str(cfg_file), share_dir=tmp_path)
    assert Path(loaded["model"]["path"]) == model_file.resolve()
