# Lightweight CPU-only ROS 2 Jazzy container for Hospital Ward Monitor
# Compatible with site-robotics-navigation-stack network conventions (ROS_DOMAIN_ID=190)
# Note: Place models/hospital/yolo_hospital.onnx into the build context or mount it at runtime.

FROM ros:jazzy-ros-base-noble

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    ROS_DOMAIN_ID=190 \
    ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-rosbag2-storage-mcap \
      python3-colcon-common-extensions \
      python3-pip \
      python3-numpy \
      python3-yaml \
      python3-opencv \
      libgl1 \
      libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch + ONNX Runtime + Ultralytics (keeps image lightweight)
RUN pip3 install --no-cache-dir --break-system-packages \
      --index-url https://download.pytorch.org/whl/cpu \
      torch torchvision "numpy<2" \
    && pip3 install --no-cache-dir --break-system-packages \
      onnxruntime \
      ultralytics \
      tqdm \
      colorama \
      "numpy<2"

WORKDIR /opt/hospital_ws
COPY . /opt/hospital_ws/src/hospital_ward_monitor

RUN . /opt/ros/jazzy/setup.sh \
    && colcon build --packages-select hospital_ward_monitor \
    && rm -rf /opt/hospital_ws/build /opt/hospital_ws/log

SHELL ["/bin/bash", "-c"]
ENTRYPOINT ["bash", "-c", "source /opt/ros/jazzy/setup.bash && source /opt/hospital_ws/install/setup.bash && exec \"$@\"", "--"]
CMD ["ros2", "launch", "hospital_ward_monitor", "hospital_perception.launch.py"]
