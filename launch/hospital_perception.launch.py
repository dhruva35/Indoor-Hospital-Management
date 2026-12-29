"""Launch file for the Hospital Ward Monitor ROS 2 Jazzy perception node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument(
            "image_topic",
            default_value="/warehouse/sensors/panoramic/front/image_raw",
            description="Input camera topic (raw final bags: /warehouse/sensors/panoramic/front/image_raw; Lite bags: /benchmark/camera/image/compressed)",
        ),
        DeclareLaunchArgument(
            "image_type",
            default_value="raw",
            description="Input image message type: 'raw' (sensor_msgs/Image) or 'compressed' (sensor_msgs/CompressedImage)",
        ),
        DeclareLaunchArgument(
            "odom_topic",
            default_value="/odom",
            description="Odometry topic (nav_msgs/Odometry)",
        ),
        DeclareLaunchArgument(
            "ground_truth_topic",
            default_value="/warehouse/ground_truth",
            description="Optional ground truth pose topic (nav_msgs/Odometry, preferred over /odom when active)",
        ),
        DeclareLaunchArgument(
            "use_depth",
            default_value="false",
            description="Enable depth camera input (false for RGB-only sim bags using Option 5 free-space gate)",
        ),
        DeclareLaunchArgument(
            "depth_topic",
            default_value="/camera/depth/image_raw",
            description="Depth image topic (used only when use_depth=true)",
        ),
        DeclareLaunchArgument(
            "publish_rate_hz",
            default_value="10.0",
            description="Max processing/publish rate in Hz (latest-frame buffer prevents lag)",
        ),
        DeclareLaunchArgument(
            "publish_annotated",
            default_value="true",
            description="Advertise /perception/annotated/compressed JPEG debug topic",
        ),
        DeclareLaunchArgument(
            "always_publish_annotated",
            default_value="false",
            description="Encode debug JPEGs even when no subscriber is attached",
        ),
        DeclareLaunchArgument(
            "active_doorway_id",
            default_value="AUTO_DOORWAY",
            description="Doorway zone ID from doorway_config.yaml, or AUTO_DOORWAY for dynamic detection",
        ),
        DeclareLaunchArgument(
            "scan_signs",
            default_value="false",
            description="Enable restricted sign OCR (disabled by default)",
        ),
        DeclareLaunchArgument(
            "model_path",
            default_value="",
            description="Optional override path to yolo_hospital.onnx",
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="false",
            description="Use /clock simulation time (set true for ros2 bag play --clock)",
        ),
    ]

    perception_node = Node(
        package="hospital_ward_monitor",
        executable="ward_perception_node",
        name="hospital_ward_perception",
        output="screen",
        parameters=[
            {
                "image_topic": LaunchConfiguration("image_topic"),
                "image_type": LaunchConfiguration("image_type"),
                "odom_topic": LaunchConfiguration("odom_topic"),
                "ground_truth_topic": LaunchConfiguration("ground_truth_topic"),
                "use_depth": LaunchConfiguration("use_depth"),
                "depth_topic": LaunchConfiguration("depth_topic"),
                "publish_rate_hz": LaunchConfiguration("publish_rate_hz"),
                "publish_annotated": LaunchConfiguration("publish_annotated"),
                "always_publish_annotated": LaunchConfiguration("always_publish_annotated"),
                "active_doorway_id": LaunchConfiguration("active_doorway_id"),
                "scan_signs": LaunchConfiguration("scan_signs"),
                "model_path": LaunchConfiguration("model_path"),
                "use_sim_time": LaunchConfiguration("use_sim_time"),
            }
        ],
    )

    return LaunchDescription(args + [perception_node])
