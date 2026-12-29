#!/usr/bin/env python3
"""
scripts/hospital/ros2_ward_node.py
==================================
ROS 2 Jazzy console entry point for HOSPITAL_Ward_Monitor.

Installed as `ward_perception_node` via setup.py so it can be launched with:
  ros2 run hospital_ward_monitor ward_perception_node
  ros2 launch hospital_ward_monitor hospital_perception.launch.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ros2_node import run_ros2_node


def main(args=None) -> None:
    run_ros2_node(args=args)


if __name__ == "__main__":
    main()
