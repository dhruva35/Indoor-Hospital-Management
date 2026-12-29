# Hospital Ward Monitor

**Patient observation perception system** for hospital wards — built on the shared base engine from SITE_Assets_Monitor.

> This is a **separate project** for a new hospital customer.  
> Do **not** merge this repo back into `SITE_Assets_Monitor`.

---

## Architecture (3-Layer)

```
Layer 1  src/              Standard base engine — shared, never modified per client
Layer 2  config/hospital/  Hospital-specific configuration (YAML swap-outs)
Layer 3  scripts/hospital/ Hospital use-case scripts
```

## Active Use Cases (Phase 1)

| # | Use Case | Module | Status |
|---|---|---|---|
| 1 | Doorway & Passage Observer | `src/doorway_observer.py` | ✅ Ready |
| 2 | Restricted Sign Reader | `scripts/hospital/sign_reader.py` | ✅ Ready |
| 3 | Bed Occupancy Check | `scripts/hospital/bed_occupancy.py` | ✅ Ready |

Deferred: IV Drip Monitor, Vitals OCR, Urine Bag Reader, Cannula Inspector.

## ROS2 Topics Published

| Topic | Type | Description |
|---|---|---|
| `/perception/doorway_observation` | `std_msgs/String` (JSON) | Doorway passage state + Option 5 free-space ratio + `robot_pose` |
| `/perception/bed_occupancy` | `std_msgs/String` (JSON) | Per-bed occupancy state + `robot_pose` |
| `/perception/detections` | `std_msgs/String` (JSON) | Active detections + alerts + `robot_pose` |
| `/perception/view_quality` | `std_msgs/String` (JSON) | Image quality gate result per frame |
| `/perception/hazard_observations` | `std_msgs/String` (JSON) | Restricted signs found (only when `scan_signs:=true`) |
| `/perception/annotated/compressed` | `sensor_msgs/CompressedImage` | Optional JPEG debug overlay (encoded only when subscribed) |

## ROS 2 Jazzy Integration (WSL2 / Ubuntu 24.04 / Docker)

This repository is packaged directly as an `ament_python` ROS 2 Jazzy package (`hospital_ward_monitor`). It uses the same network convention as the navigation stack (`ROS_DOMAIN_ID=190`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`).

> **Important:** `models/hospital/yolo_hospital.onnx` is gitignored. Place the trained ONNX model at `models/hospital/yolo_hospital.onnx` before building, or pass `model_path:=/abs/path/to/yolo_hospital.onnx` at launch time.

### Option A: Build & Run in WSL2 Ubuntu 24.04

```bash
# 1. Source ROS 2 Jazzy + your CPU Python venv (created with --system-site-packages)
source /opt/ros/jazzy/setup.bash
source ~/hospital_venv/bin/activate
export PYTHONPATH="$(python3 -c 'import site; print(site.getsitepackages()[0])'):${PYTHONPATH:-}"
export ROS_DOMAIN_ID=190
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

# 2. Link this repo into a colcon workspace and build
mkdir -p ~/hospital_ws/src
ln -s /path/to/HOSPITAL_Ward_Monitor ~/hospital_ws/src/hospital_ward_monitor
cd ~/hospital_ws
colcon build --packages-select hospital_ward_monitor
source ~/hospital_ws/install/setup.bash

# 3. Launch (default: uncompressed raw camera topic from hospital_aiml_final bags)
ros2 launch hospital_ward_monitor hospital_perception.launch.py

# 4. Launch for compressed camera bags (Hospital_AIML_Dataset_Lite bags)
ros2 launch hospital_ward_monitor hospital_perception.launch.py \
  image_topic:=/benchmark/camera/image/compressed \
  image_type:=compressed
```

### Test with `.mcap` Bag Replay

In a second terminal (with `ROS_DOMAIN_ID=190` and `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`):

```bash
ros2 bag play /path/to/01_doorway_clear
ros2 topic echo /perception/doorway_observation
```

### Option B: Lightweight CPU-only Docker Container

```bash
docker build -t hospital_ward_monitor:jazzy .
docker run --rm --network host hospital_ward_monitor:jazzy
```

## Quick Start (Standalone — no ROS2 needed)

```bash
# 1. Install dependencies
pip install -r requirements.txt
pip install easyocr   # for sign reader

# 2. Run ward patrol from webcam
python scripts/hospital/ward_patrol.py --camera 0

# 3. Run tests
python -m pytest tests/ -q
```

## HITL Zone Registration

The hospital HITL tool replaces asset enrollment (container project) with **zone registration**:

- Operator draws zones on live frame: `Mattress`, `Monitor Screen`, `Doorway Frame`
- Coordinates saved to `config/hospital/patient_overrides/bed_XX.yaml`
- Same Web UI canvas reused — labels changed from container asset types

## Regulatory Notes

> [!CAUTION]
> Any feature that reads or infers patient vitals is likely a **medical device** under India's Medical Devices Rules 2017 / CDSCO 2026 guidance.  
> All clinical thresholds in `ward_defaults.yaml` are **PLACEHOLDERS** pending hospital clinical team sign-off.  
> Patient images are subject to **DPDP Act 2023** — consent notices required.

## Project Info

- **Client:** Biraj B (pilot: AIIMS New Delhi)
- **Base engine from:** `SITE_Assets_Monitor` (container depot project)
- **Container project:** separate repo — do not touch

## Folder Structure

```
HOSPITAL_Ward_Monitor/
├── src/                        Layer 1 — Base engine (shared)
│   ├── detector.py
│   ├── image_quality.py
│   ├── evidence_generator.py
│   ├── doorway_observer.py     NEW — hospital
│   ├── bed_state_registry.py   NEW — hospital
│   ├── alert_engine.py         NEW — hospital
│   └── ros2_node.py            Extended for hospital topics
├── config/
│   └── hospital/               Layer 2 — Hospital config
│       ├── detection_config.yaml
│       ├── ward_defaults.yaml
│       ├── doorway_config.yaml
│       └── patient_overrides/
│           └── bed_template.yaml
├── scripts/
│   └── hospital/               Layer 3 — Use case scripts
│       ├── bed_occupancy.py
│       ├── sign_reader.py
│       └── ward_patrol.py      Orchestrator
├── models/hospital/            Hospital YOLO models (add at deployment)
├── tests/
│   ├── test_doorway_observer.py
│   ├── test_bed_state_registry.py
│   └── test_alert_engine.py
└── evidence/                   Captured frames + JSON (gitignored)
```
