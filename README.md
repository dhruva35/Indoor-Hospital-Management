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

| Topic | Rate | Description |
|---|---|---|
| `/perception/doorway_observation` | 5–10 Hz | Doorway state + passage clearance |
| `/perception/hazard_observations` | On detect | Restricted signs found |
| `/perception/bed_occupancy` | Per patrol cycle | Per-bed occupancy state |
| `/perception/view_quality` | Per frame | Image quality gate result |
| `/perception/tracks` | 5 Hz | Approaching person/trolley |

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
