"""
Perception System — ROS 2 Integration Node (Jazzy-ready)
Spec: PER-ROS-001 → 005

Bridges the hospital perception pipeline (WardPatrolPipeline) to the ROS 2
navigation stack while remaining importable on standalone Windows machines
where rclpy is not installed.

SUBSCRIBES TO (configurable via ROS 2 parameters):
  - /warehouse/sensors/panoramic/front/image_raw  → sensor_msgs/msg/Image (raw, default for final bags)
  - /benchmark/camera/image/compressed            → sensor_msgs/msg/CompressedImage (Lite bags)
  - /odom                                         → nav_msgs/msg/Odometry
  - /warehouse/ground_truth                       → nav_msgs/msg/Odometry (preferred if present)
  - /camera/depth/image_raw                       → sensor_msgs/msg/Image (optional, use_depth:=true)

PUBLISHES TO:
  - /perception/doorway_observation   → std_msgs/msg/String (JSON DoorwayObservation + robot_pose)
  - /perception/bed_occupancy         → std_msgs/msg/String (JSON list of BedOccupancy + robot_pose)
  - /perception/view_quality          → std_msgs/msg/String (JSON quality gate result)
  - /perception/detections            → std_msgs/msg/String (JSON summary: detections + alerts + pose)
  - /perception/annotated/compressed  → sensor_msgs/msg/CompressedImage (optional debug overlay)
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml

# ==========================================================================
# CONFIRMED TOPIC NAMES (from Nav Team ROS 2 bag files)
# ==========================================================================
TOPIC_CAMERA_RAW        = "/warehouse/sensors/panoramic/front/image_raw"  # sensor_msgs/Image (final bags)
TOPIC_CAMERA_COMPRESSED = "/benchmark/camera/image/compressed"            # sensor_msgs/CompressedImage (Lite bags)
TOPIC_LOCALIZED_POSE    = "/benchmark/localized_pose"                     # geometry_msgs/PoseStamped
TOPIC_ODOM              = "/odom"                                         # nav_msgs/Odometry
TOPIC_GROUND_TRUTH      = "/warehouse/ground_truth"                       # nav_msgs/Odometry
TOPIC_TF                = "/tf"                                           # tf2_msgs/TFMessage
TOPIC_DETECTIONS        = "/perception/detections"                        # Outbound JSON summary + alerts
TOPIC_EVIDENCE          = "/perception/evidence_events"                   # Outbound JSON alert evidence events

# ==========================================================================
# HOSPITAL WARD MONITOR — Publish topics
# ==========================================================================
TOPIC_DOORWAY_OBS          = "/perception/doorway_observation"            # JSON DoorwayObservation
TOPIC_HAZARD_OBS           = "/perception/hazard_observations"            # JSON list of hazard/sign detections
TOPIC_VIEW_QUALITY         = "/perception/view_quality"                   # JSON quality gate result
TOPIC_TRACKS               = "/perception/tracks"                         # JSON approaching person/trolley tracking
TOPIC_BED_OCCUPANCY        = "/perception/bed_occupancy"                  # JSON list of BedOccupancy
TOPIC_ANNOTATED_COMPRESSED = "/perception/annotated/compressed"           # Optional JPEG debug overlay

# Hospital depth camera topic (optional — set use_depth:=true if present)
TOPIC_DEPTH_IMAGE       = "/camera/depth/image_raw"

# Legacy aliases
TOPIC_CAMERA_RGB        = TOPIC_CAMERA_COMPRESSED
TOPIC_CAMERA_INFO       = "/warehouse/sensors/panoramic/front/camera_info"
# ==========================================================================

PACKAGE_NAME = "hospital_ward_monitor"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)


# ==========================================================================
# Pure OpenCV / NumPy helpers (no cv_bridge, no rclpy dependency)
# ==========================================================================

def _json_default(obj: Any) -> Any:
    """Convert numpy scalars/arrays to native Python types for json.dumps."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def to_json(payload: Any) -> str:
    """Serialize payload cleanly to compact JSON string."""
    return json.dumps(payload, default=_json_default)


def decode_raw_image(
    data: bytes | bytearray | memoryview | np.ndarray,
    height: int,
    width: int,
    encoding: str,
    step: int = 0,
) -> Optional[np.ndarray]:
    """
    Decode a ROS 2 sensor_msgs/msg/Image buffer into a contiguous BGR uint8 frame.
    Avoids cv_bridge ABI/NumPy version conflicts across Ubuntu/ROS 2 environments.
    """
    if height <= 0 or width <= 0:
        return None

    enc = (encoding or "").strip().lower()
    if enc in ("bgr8", "rgb8", "8uc3"):
        channels = 3
    elif enc in ("bgra8", "rgba8", "8uc4"):
        channels = 4
    elif enc in ("mono8", "8uc1"):
        channels = 1
    else:
        logger.warning("Unsupported raw image encoding: %s", encoding)
        return None

    min_row_bytes = width * channels
    row_stride = step if step and step >= min_row_bytes else min_row_bytes
    expected_bytes = height * row_stride

    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size < expected_bytes:
        logger.warning(
            "Truncated raw image buffer: got %d bytes, expected >= %d (%dx%d %s, step=%d)",
            buf.size, expected_bytes, width, height, enc, row_stride,
        )
        return None

    rows = buf[:expected_bytes].reshape((height, row_stride))
    pixels = rows[:, :min_row_bytes]

    if channels == 1:
        img = pixels.reshape((height, width))
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    img = pixels.reshape((height, width, channels))
    if enc in ("bgr8", "8uc3"):
        return np.ascontiguousarray(img)
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc in ("bgra8", "8uc4"):
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return None


def decode_raw_depth(
    data: bytes | bytearray | memoryview | np.ndarray,
    height: int,
    width: int,
    encoding: str,
    step: int = 0,
) -> Optional[np.ndarray]:
    """
    Decode a ROS 2 depth sensor_msgs/msg/Image into a float32 depth map in meters.
    Supports '16UC1' (millimeters) and '32FC1' (meters).
    """
    if height <= 0 or width <= 0:
        return None

    enc = (encoding or "").strip().lower()
    if enc == "16uc1":
        dtype = np.uint16
        elem_size = 2
        scale = 0.001
    elif enc == "32fc1":
        dtype = np.float32
        elem_size = 4
        scale = 1.0
    else:
        logger.warning("Unsupported depth encoding: %s", encoding)
        return None

    min_row_bytes = width * elem_size
    row_stride = step if step and step >= min_row_bytes else min_row_bytes
    expected_bytes = height * row_stride

    raw = np.frombuffer(data, dtype=np.uint8)
    if raw.size < expected_bytes:
        return None

    rows = raw[:expected_bytes].reshape((height, row_stride))[:, :min_row_bytes]
    depth = np.ascontiguousarray(rows).view(dtype).reshape((height, width)).astype(np.float32)
    return depth * scale


def decode_compressed_image(
    data: bytes | bytearray | memoryview | np.ndarray,
) -> Optional[np.ndarray]:
    """Decode a ROS 2 sensor_msgs/msg/CompressedImage buffer (JPEG/PNG) into BGR uint8."""
    if data is None:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size == 0:
        return None
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return frame


def encode_jpeg(frame: np.ndarray, quality: int = 75) -> Optional[bytes]:
    """Encode a BGR frame to JPEG bytes for optional debug overlay publishing."""
    if frame is None or frame.size == 0:
        return None
    q = max(10, min(100, int(quality)))
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return None
    return buf.tobytes()


def extract_pose_from_odometry(
    pos_x: float,
    pos_y: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    source: str = "odom",
) -> dict:
    """Convert odometry position + quaternion into a clean JSON-ready planar pose dict."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw_rad = math.atan2(siny_cosp, cosy_cosp)
    return {
        "x": round(float(pos_x), 4),
        "y": round(float(pos_y), 4),
        "yaw_rad": round(yaw_rad, 4),
        "yaw_deg": round(math.degrees(yaw_rad), 2),
        "source": source,
    }


def _get_package_share_dir() -> Optional[Path]:
    """Return ament share directory when installed via colcon, else None."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory(PACKAGE_NAME))
    except Exception:
        return None


def resolve_runtime_path(path_str: str, share_dir: Optional[Path] = None) -> str:
    """
    Resolve a relative config/model path across:
      1. Exact path (absolute or relative to CWD)
      2. Repository root (PROJECT_ROOT)
      3. ROS 2 package share directory (when installed via colcon)
    """
    if not path_str:
        return path_str
    p = Path(path_str)
    if p.exists():
        return str(p.resolve())
    cand_root = PROJECT_ROOT / path_str
    if cand_root.exists():
        return str(cand_root.resolve())
    sdir = share_dir if share_dir is not None else _get_package_share_dir()
    if sdir is not None:
        cand_share = sdir / path_str
        if cand_share.exists():
            return str(cand_share.resolve())
    return path_str


def load_detection_config_resolved(
    config_path: str,
    model_path_override: str = "",
    share_dir: Optional[Path] = None,
) -> dict:
    """Load detection YAML and resolve model.path / fallback_path cleanly."""
    resolved_cfg_path = resolve_runtime_path(config_path, share_dir=share_dir)
    p = Path(resolved_cfg_path)
    if not p.exists():
        logger.warning("Detection config not found at %s — using defaults", resolved_cfg_path)
        return {}
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    model_block = dict(cfg.get("model", {}))
    if model_path_override:
        model_block["path"] = resolve_runtime_path(model_path_override, share_dir=share_dir)
    elif model_block.get("path"):
        model_block["path"] = resolve_runtime_path(model_block["path"], share_dir=share_dir)
    if model_block.get("fallback_path"):
        model_block["fallback_path"] = resolve_runtime_path(model_block["fallback_path"], share_dir=share_dir)
    cfg["model"] = model_block
    return cfg


def build_frame_messages(
    result: dict,
    robot_pose: Optional[dict],
    frame_seq: int,
    stamp_sec: Optional[float] = None,
) -> dict[str, Any]:
    """
    Build structured JSON payloads for every outbound hospital ROS 2 topic
    from a single WardPatrolPipeline.process_frame() result.
    """
    ts = stamp_sec if stamp_sec is not None else result.get("timestamp", time.time())
    header_meta = {
        "frame_seq": int(frame_seq),
        "timestamp": round(float(ts), 4),
        "robot_pose": robot_pose,
    }

    messages: dict[str, Any] = {
        TOPIC_VIEW_QUALITY: {
            **header_meta,
            "quality": result.get("quality"),
        },
        TOPIC_DETECTIONS: {
            **header_meta,
            "detections": result.get("detections", []),
            "alerts": result.get("alerts", []),
        },
    }

    if result.get("doorway") is not None:
        messages[TOPIC_DOORWAY_OBS] = {
            **header_meta,
            **result["doorway"],
        }

    bed_occ = result.get("bed_occupancy", [])
    if bed_occ:
        messages[TOPIC_BED_OCCUPANCY] = {
            **header_meta,
            "beds": bed_occ,
        }

    hazards = result.get("hazards", [])
    if hazards:
        messages[TOPIC_HAZARD_OBS] = {
            **header_meta,
            "hazards": hazards,
        }

    return messages


# ==========================================================================
# Live ROS 2 Node (lazy rclpy import so Windows standalone mode stays intact)
# ==========================================================================

try:
    import rclpy
    from rclpy.node import Node as _RclpyNode
    from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CompressedImage, Image
    from std_msgs.msg import String
    _HAS_RCLPY = True
except ImportError:
    rclpy = None  # type: ignore[assignment]
    _RclpyNode = object  # type: ignore[assignment,misc]
    _HAS_RCLPY = False


class ROS2PerceptionNode(_RclpyNode):
    """
    Live ROS 2 Jazzy node wrapping WardPatrolPipeline.

    Design highlights:
      - Supports both uncompressed `sensor_msgs/msg/Image` (final bags)
        and `sensor_msgs/msg/CompressedImage` (Lite bags) via parameters.
      - Uses BEST_EFFORT + KEEP_LAST(1) latest-frame buffering so CPU-bound
        ONNX inference never falls behind real time or accumulates lag.
      - Decodes images with pure NumPy/OpenCV (no cv_bridge dependency).
      - Publishes structured JSON on `/perception/*` + optional JPEG overlay.
    """

    def __init__(self, node_name: str = "hospital_ward_perception"):
        if not _HAS_RCLPY:
            raise ImportError(
                "rclpy is not available in this Python environment. "
                "Run inside ROS 2 Jazzy (WSL2/Linux) or use scripts/hospital/ward_patrol.py standalone."
            )
        super().__init__(node_name)

        # Declare parameters
        self.declare_parameter("image_topic", TOPIC_CAMERA_RAW)
        self.declare_parameter("image_type", "raw")  # "raw" | "compressed"
        self.declare_parameter("odom_topic", TOPIC_ODOM)
        self.declare_parameter("ground_truth_topic", TOPIC_GROUND_TRUTH)
        self.declare_parameter("use_depth", False)
        self.declare_parameter("depth_topic", TOPIC_DEPTH_IMAGE)
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("publish_annotated", True)
        self.declare_parameter("always_publish_annotated", False)
        self.declare_parameter("jpeg_quality", 75)
        self.declare_parameter("active_doorway_id", "AUTO_DOORWAY")
        self.declare_parameter("scan_signs", False)
        self.declare_parameter("ward_config", "config/hospital/ward_defaults.yaml")
        self.declare_parameter("detection_config", "config/hospital/detection_config.yaml")
        self.declare_parameter("doorway_config", "config/hospital/doorway_config.yaml")
        self.declare_parameter("model_path", "")

        image_topic = str(self.get_parameter("image_topic").value)
        self.image_type = str(self.get_parameter("image_type").value).strip().lower()
        odom_topic = str(self.get_parameter("odom_topic").value)
        gt_topic = str(self.get_parameter("ground_truth_topic").value)
        self.use_depth = bool(self.get_parameter("use_depth").value)
        depth_topic = str(self.get_parameter("depth_topic").value)
        rate_hz = max(0.5, float(self.get_parameter("publish_rate_hz").value))
        self.publish_annotated = bool(self.get_parameter("publish_annotated").value)
        self.always_publish_annotated = bool(self.get_parameter("always_publish_annotated").value)
        self.jpeg_quality = int(self.get_parameter("jpeg_quality").value)
        self.active_doorway_id = str(self.get_parameter("active_doorway_id").value)
        self.scan_signs = bool(self.get_parameter("scan_signs").value)

        share_dir = _get_package_share_dir()
        ward_cfg_path = resolve_runtime_path(str(self.get_parameter("ward_config").value), share_dir=share_dir)
        dw_cfg_path = resolve_runtime_path(str(self.get_parameter("doorway_config").value), share_dir=share_dir)
        det_cfg = load_detection_config_resolved(
            str(self.get_parameter("detection_config").value),
            model_path_override=str(self.get_parameter("model_path").value),
            share_dir=share_dir,
        )

        # Import pipeline lazily so standalone src.ros2_node imports stay fast
        from scripts.hospital.ward_patrol import WardPatrolPipeline, annotate_frame
        self._annotate_frame = annotate_frame

        self.get_logger().info(f"Loading WardPatrolPipeline | model={det_cfg.get('model', {}).get('path', 'default')}")
        self.pipeline = WardPatrolPipeline(
            ward_cfg_path=ward_cfg_path,
            detection_cfg_path=det_cfg,
            doorway_cfg_path=dw_cfg_path,
        )

        # Runtime state (latest-frame buffer — never accumulates backlog)
        self._latest_image_msg: Any = None
        self._latest_image_seq: int = 0
        self._processed_image_seq: int = 0
        self._latest_depth_msg: Any = None
        self._gt_pose: Optional[dict] = None
        self._odom_pose: Optional[dict] = None
        self._gt_stamp: float = 0.0
        self._frames_processed: int = 0

        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribers
        if self.image_type == "compressed":
            self.create_subscription(CompressedImage, image_topic, self._on_image, sensor_qos)
        elif self.image_type == "raw":
            self.create_subscription(Image, image_topic, self._on_image, sensor_qos)
        else:
            raise ValueError(f"Unsupported image_type='{self.image_type}'. Use 'raw' or 'compressed'.")

        if odom_topic:
            self.create_subscription(Odometry, odom_topic, self._on_odom, sensor_qos)
        if gt_topic:
            self.create_subscription(Odometry, gt_topic, self._on_ground_truth, sensor_qos)
        if self.use_depth and depth_topic:
            self.create_subscription(Image, depth_topic, self._on_depth, sensor_qos)

        # Publishers (RELIABLE depth=10 for downstream nav/dashboard consumers)
        self.pub_doorway = self.create_publisher(String, TOPIC_DOORWAY_OBS, 10)
        self.pub_beds = self.create_publisher(String, TOPIC_BED_OCCUPANCY, 10)
        self.pub_quality = self.create_publisher(String, TOPIC_VIEW_QUALITY, 10)
        self.pub_detections = self.create_publisher(String, TOPIC_DETECTIONS, 10)
        self.pub_hazards = self.create_publisher(String, TOPIC_HAZARD_OBS, 10)
        self.pub_annotated = (
            self.create_publisher(CompressedImage, TOPIC_ANNOTATED_COMPRESSED, 2)
            if self.publish_annotated
            else None
        )

        # Processing timer
        self.timer = self.create_timer(1.0 / rate_hz, self._process_latest_frame)

        self.get_logger().info(
            f"Ready | image_topic={image_topic} ({self.image_type}) | "
            f"rate={rate_hz:.1f} Hz | use_depth={self.use_depth} | "
            f"doorway={self.active_doorway_id} | scan_signs={self.scan_signs}"
        )

    def _on_image(self, msg: Any) -> None:
        self._latest_image_msg = msg
        self._latest_image_seq += 1

    def _on_depth(self, msg: Any) -> None:
        self._latest_depth_msg = msg

    def _on_odom(self, msg: Any) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._odom_pose = extract_pose_from_odometry(p.x, p.y, q.x, q.y, q.z, q.w, source="odom")

    def _on_ground_truth(self, msg: Any) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._gt_pose = extract_pose_from_odometry(p.x, p.y, q.x, q.y, q.z, q.w, source="ground_truth")
        self._gt_stamp = time.monotonic()

    def _current_pose(self) -> Optional[dict]:
        """Prefer /warehouse/ground_truth when received within last 2.0 s, else /odom."""
        if self._gt_pose is not None and (time.monotonic() - self._gt_stamp) < 2.0:
            return self._gt_pose
        return self._odom_pose

    @staticmethod
    def _stamp_to_float(msg: Any) -> float:
        hdr = getattr(msg, "header", None)
        stamp = getattr(hdr, "stamp", None)
        if stamp is None:
            return time.time()
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _publish_json(self, publisher: Any, payload: Any) -> None:
        out = String()
        out.data = to_json(payload)
        publisher.publish(out)

    def _process_latest_frame(self) -> None:
        msg = self._latest_image_msg
        seq = self._latest_image_seq
        if msg is None or seq == self._processed_image_seq:
            return
        self._processed_image_seq = seq

        if self.image_type == "compressed":
            frame = decode_compressed_image(msg.data)
        else:
            frame = decode_raw_image(msg.data, msg.height, msg.width, msg.encoding, msg.step)

        if frame is None:
            return

        depth_frame = None
        if self.use_depth and self._latest_depth_msg is not None:
            dmsg = self._latest_depth_msg
            depth_frame = decode_raw_depth(dmsg.data, dmsg.height, dmsg.width, dmsg.encoding, dmsg.step)

        t0 = time.monotonic()
        result = self.pipeline.process_frame(
            bgr_frame=frame,
            depth_frame=depth_frame,
            active_doorway_id=self.active_doorway_id,
            scan_signs=self.scan_signs,
        )
        infer_ms = (time.monotonic() - t0) * 1000.0
        self._frames_processed += 1

        pose = self._current_pose()
        stamp_sec = self._stamp_to_float(msg)
        messages = build_frame_messages(result, pose, frame_seq=seq, stamp_sec=stamp_sec)

        self._publish_json(self.pub_quality, messages[TOPIC_VIEW_QUALITY])
        self._publish_json(self.pub_detections, messages[TOPIC_DETECTIONS])
        if TOPIC_DOORWAY_OBS in messages:
            self._publish_json(self.pub_doorway, messages[TOPIC_DOORWAY_OBS])
        if TOPIC_BED_OCCUPANCY in messages:
            self._publish_json(self.pub_beds, messages[TOPIC_BED_OCCUPANCY])
        if TOPIC_HAZARD_OBS in messages:
            self._publish_json(self.pub_hazards, messages[TOPIC_HAZARD_OBS])

        if self.pub_annotated is not None and (
            self.always_publish_annotated or self.pub_annotated.get_subscription_count() > 0
        ):
            pose_tuple = (pose["x"], pose["y"], pose["yaw_deg"]) if pose else None
            vis = self._annotate_frame(frame, result, frame_idx=seq, robot_pose=pose_tuple)
            jpeg = encode_jpeg(vis, quality=self.jpeg_quality)
            if jpeg is not None:
                cmsg = CompressedImage()
                cmsg.header = msg.header
                cmsg.format = "jpeg"
                cmsg.data = jpeg
                self.pub_annotated.publish(cmsg)

        # Periodic concise status log
        if self._frames_processed == 1 or self._frames_processed % 15 == 0:
            dw_state = result["doorway"]["passage_state"] if result.get("doorway") else "-"
            beds = [f"{b['bed_id']}:{b['occupancy_state']}" for b in result.get("bed_occupancy", [])]
            det_count = len(result.get("detections", []))
            self.get_logger().info(
                f"frame #{seq} ({infer_ms:.0f} ms) | dets={det_count} | "
                f"doorway={dw_state} | beds={beds or '-'} | "
                f"pose={(pose['x'], pose['y']) if pose else 'none'}"
            )


def run_ros2_node(args: Optional[list[str]] = None) -> None:
    """Spin the hospital ROS 2 perception node until interrupted."""
    if not _HAS_RCLPY:
        raise ImportError(
            "rclpy is not installed. Run inside ROS 2 Jazzy (WSL2/Linux) or use ward_patrol.py standalone."
        )
    rclpy.init(args=args)
    node = ROS2PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def run_standalone() -> None:
    """Convenience entry point that delegates to Hospital Ward Patrol standalone mode."""
    print("[ros2_node] Running standalone Ward Patrol (no ROS 2 required).")
    print("[ros2_node] Tip: use `python scripts/hospital/ward_patrol.py --video <path> --mcap <path>`")
    import runpy
    runpy.run_path(str(PROJECT_ROOT / "scripts" / "hospital" / "ward_patrol.py"), run_name="__main__")


if __name__ == "__main__":
    if _HAS_RCLPY:
        run_ros2_node()
    else:
        run_standalone()
