"""
HOSPITAL Ward Monitor — Web HITL Studio Server
===============================================
Browser-based Human-in-the-Loop Data Collection & Zone Registration.

Supports two workflows in one UI:
  1. YOLO Dataset Collection (multi-box labeling across all 8 sim videos)
     -> Exports Kaggle-ready YOLOv8 zip with train/val split + data.yaml
  2. HITL Zone Registration (draw Bed / Doorway zones directly to Layer 2 YAMLs)

Run:
    python -m uvicorn web_ui.server:app --reload --port 8001 --app-dir .
    # Then open http://localhost:8001
"""

import os
import sys
import json
import random
import shutil
import zipfile
import threading
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.image_quality import ImageQualityChecker

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
DATASET_DIR     = PROJECT_ROOT / "data" / "datasets" / "hospital"
YOLO_IMAGES_DIR = DATASET_DIR / "images"
YOLO_LABELS_DIR = DATASET_DIR / "labels"
LOG_FILE        = DATASET_DIR / "annotations_log.json"

DETECTION_CFG_PATH = PROJECT_ROOT / "config" / "hospital" / "detection_config.yaml"
DOORWAY_CFG_PATH   = PROJECT_ROOT / "config" / "hospital" / "doorway_config.yaml"
OVERRIDES_DIR      = PROJECT_ROOT / "config" / "hospital" / "patient_overrides"
BED_TEMPLATE_PATH  = OVERRIDES_DIR / "bed_template.yaml"

DEFAULT_SIM_VIDEOS_DIR = Path(
    r"C:\Users\GANGARI DHRUVAVEER\Downloads\Hospital_AIML_Dataset_Lite-20261204T044934Z-1-001\Hospital_AIML_Dataset_Lite\RGB_Videos"
)
FINAL_SIM_VIDEOS_DIR = Path(
    r"C:\Users\GANGARI DHRUVAVEER\Downloads\hospital_aiml_final-20261216T053540Z-1-001\hospital_aiml_final"
)

for _d in [YOLO_IMAGES_DIR, YOLO_LABELS_DIR, OVERRIDES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


def load_hospital_classes() -> list[dict]:
    if DETECTION_CFG_PATH.exists():
        with open(DETECTION_CFG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        classes = cfg.get("classes", [])
        if classes:
            return classes
    return [
        {"id": 0, "name": "person"},
        {"id": 1, "name": "bed"},
        {"id": 2, "name": "stretcher"},
        {"id": 3, "name": "wheelchair"},
        {"id": 4, "name": "iv_stand"},
        {"id": 5, "name": "monitor_screen"},
        {"id": 6, "name": "urine_bag"},
        {"id": 7, "name": "doorway"},
        {"id": 8, "name": "sign"},
        {"id": 9, "name": "obstacle"},
        {"id": 10, "name": "wet_floor_sign"},
    ]


HOSPITAL_CLASSES = load_hospital_classes()
CLASS_NAME_TO_ID = {c["name"]: int(c["id"]) for c in HOSPITAL_CLASSES}
CLASS_ID_TO_NAME = {int(c["id"]): c["name"] for c in HOSPITAL_CLASSES}


def discover_videos() -> list[dict]:
    videos = []
    search_sources = [
        ("final", FINAL_SIM_VIDEOS_DIR),
        ("lite",  DEFAULT_SIM_VIDEOS_DIR),
        ("raw",   PROJECT_ROOT / "data" / "raw"),
    ]
    seen = set()
    for tag, d in search_sources:
        if d.exists():
            for p in sorted(d.rglob("*.mp4")):
                rp = str(p.resolve())
                if rp not in seen:
                    seen.add(rp)
                    videos.append({"name": f"[{tag}] {p.name}", "path": rp})
    return videos


# ---------------------------------------------------------------------------
# App State
# ---------------------------------------------------------------------------
class AppState:
    def __init__(self):
        self.lock         = threading.Lock()
        self.cap          = None
        self.video_path   = None
        self.total_frames = 0
        self.fps          = 15.0
        self.width        = 0
        self.height       = 0
        self.quality_checker = ImageQualityChecker()
        self.session_labels  = 0

    def load_video(self, path: str):
        with self.lock:
            if self.cap:
                self.cap.release()
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {path}")
            self.cap          = cap
            self.video_path   = Path(path)
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps          = cap.get(cv2.CAP_PROP_FPS) or 15.0
            self.width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[HospitalWebUI] Loaded: {self.video_path.name} ({self.width}x{self.height}, {self.total_frames} frames)")

    def read_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        with self.lock:
            if self.cap is None:
                return None
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
            return frame if ret else None

    @staticmethod
    def frame_to_jpeg(frame: np.ndarray, quality: int = 82) -> bytes:
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()

    def sample_stem(self, frame_idx: int) -> str:
        if not self.video_path:
            return f"frame_f{frame_idx:06d}"
        vp_str = str(self.video_path).lower()
        prefix = "final_" if "hospital_aiml_final" in vp_str else ("lite_" if "dataset_lite" in vp_str else "")
        return f"{prefix}{self.video_path.stem}_f{frame_idx:06d}"


STATE = AppState()

_video_env = os.environ.get("HITL_VIDEO_PATH", "")
if _video_env and Path(_video_env).exists():
    STATE.load_video(_video_env)
else:
    _found = discover_videos()
    if _found:
        STATE.load_video(_found[0]["path"])

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(title="Hospital Ward Monitor — HITL Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (_STATIC_DIR / "index.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Classes & Dataset Stats
# ---------------------------------------------------------------------------
def get_dataset_stats() -> dict:
    imgs = list(YOLO_IMAGES_DIR.glob("*.jpg"))
    lbls = list(YOLO_LABELS_DIR.glob("*.txt"))
    class_counts = {c["name"]: 0 for c in HOSPITAL_CLASSES}
    total_boxes = 0
    for lf in lbls:
        for line in lf.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cid = int(parts[0])
                cname = CLASS_ID_TO_NAME.get(cid, f"class_{cid}")
                class_counts[cname] = class_counts.get(cname, 0) + 1
                total_boxes += 1
    return {
        "total_images": len(imgs),
        "total_labels": len(lbls),
        "total_boxes":  total_boxes,
        "class_counts": class_counts,
        "session_labels": STATE.session_labels,
    }


@app.get("/api/classes")
async def get_classes():
    return {"classes": HOSPITAL_CLASSES}


@app.get("/api/dataset/stats")
async def dataset_stats():
    return get_dataset_stats()


# ---------------------------------------------------------------------------
# Video Discovery & Loading
# ---------------------------------------------------------------------------
@app.get("/api/videos")
async def list_videos():
    return {
        "videos": discover_videos(),
        "current": STATE.video_path.name if STATE.video_path else None,
        "current_path": str(STATE.video_path.resolve()) if STATE.video_path else None,
    }


@app.get("/api/video/info")
async def video_info():
    if STATE.cap is None:
        return {"loaded": False}
    return {
        "loaded":       True,
        "name":         STATE.video_path.name if STATE.video_path else "unknown",
        "total_frames": STATE.total_frames,
        "fps":          STATE.fps,
        "width":        STATE.width,
        "height":       STATE.height,
        "duration_s":   round(STATE.total_frames / max(1.0, STATE.fps), 2),
    }


class LoadVideoRequest(BaseModel):
    path: str


@app.post("/api/video/load")
async def load_video(req: LoadVideoRequest):
    raw = req.path.strip().strip('"').strip("'")
    target = Path(raw)
    if not target.exists():
        for cand in [DEFAULT_SIM_VIDEOS_DIR / raw, PROJECT_ROOT / raw, Path.home() / "Downloads" / raw]:
            if cand.exists():
                target = cand
                break
    if not target.exists():
        raise HTTPException(400, f"Video not found: {raw}")
    try:
        STATE.load_video(str(target))
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "message": f"Loaded {target.name}"}


# ---------------------------------------------------------------------------
# Frame & Quality Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/frame/{frame_idx}")
async def get_frame(frame_idx: int):
    frame = STATE.read_frame(frame_idx)
    if frame is None:
        raise HTTPException(404, f"Frame {frame_idx} not found")
    jpeg = STATE.frame_to_jpeg(frame)
    return StreamingResponse(BytesIO(jpeg), media_type="image/jpeg")


class QualityRequest(BaseModel):
    frame_idx: int
    bbox: List[int]


@app.post("/api/quality")
async def check_quality(req: QualityRequest):
    frame = STATE.read_frame(req.frame_idx)
    if frame is None:
        raise HTTPException(404, f"Frame {req.frame_idx} not found")
    x1, y1, x2, y2 = req.bbox
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        raise HTTPException(400, "Empty crop")
    return STATE.quality_checker.check(crop)


# ---------------------------------------------------------------------------
# YOLO Multi-Box Labeling Endpoints
# ---------------------------------------------------------------------------
class LabelRequest(BaseModel):
    frame_idx: int
    bbox: List[int]  # [x1, y1, x2, y2]
    class_name: str


def read_frame_labels(frame_idx: int) -> list[dict]:
    if STATE.cap is None:
        return []
    stem = STATE.sample_stem(frame_idx)
    lbl_path = YOLO_LABELS_DIR / f"{stem}.txt"
    if not lbl_path.exists():
        return []
    w, h = STATE.width or 1920, STATE.height or 1080
    boxes = []
    for i, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines()):
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = int(round((xc - bw / 2) * w))
        y1 = int(round((yc - bh / 2) * h))
        x2 = int(round((xc + bw / 2) * w))
        y2 = int(round((yc + bh / 2) * h))
        boxes.append({
            "idx":        i,
            "class_id":   cid,
            "class_name": CLASS_ID_TO_NAME.get(cid, str(cid)),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    return boxes


@app.get("/api/labels/{frame_idx}")
async def get_labels(frame_idx: int):
    return {"frame_idx": frame_idx, "boxes": read_frame_labels(frame_idx)}


@app.post("/api/label")
async def save_label(req: LabelRequest):
    if STATE.cap is None:
        raise HTTPException(400, "No video loaded")
    if req.class_name not in CLASS_NAME_TO_ID:
        raise HTTPException(400, f"Unknown class: {req.class_name}")

    frame = STATE.read_frame(req.frame_idx)
    if frame is None:
        raise HTTPException(404, f"Frame {req.frame_idx} not found")

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = req.bbox
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    if (x2 - x1) < 10 or (y2 - y1) < 10:
        raise HTTPException(400, "Bounding box too small (min 10x10 px)")

    stem = STATE.sample_stem(req.frame_idx)
    img_path = YOLO_IMAGES_DIR / f"{stem}.jpg"
    if not img_path.exists():
        cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

    cid = CLASS_NAME_TO_ID[req.class_name]
    xc = ((x1 + x2) / 2.0) / w
    yc = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h

    lbl_path = YOLO_LABELS_DIR / f"{stem}.txt"
    with open(lbl_path, "a", encoding="utf-8") as lf:
        lf.write(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    STATE.session_labels += 1
    boxes = read_frame_labels(req.frame_idx)
    stats = get_dataset_stats()

    return {
        "ok": True,
        "sample": stem,
        "boxes": boxes,
        "stats": stats,
        "message": f"Saved [{req.class_name}] to {stem} ({len(boxes)} boxes on frame)",
    }


@app.delete("/api/labels/{frame_idx}/last")
async def undo_last_label(frame_idx: int):
    if STATE.cap is None:
        raise HTTPException(400, "No video loaded")
    stem = STATE.sample_stem(frame_idx)
    lbl_path = YOLO_LABELS_DIR / f"{stem}.txt"
    if not lbl_path.exists():
        return {"ok": True, "boxes": [], "stats": get_dataset_stats()}

    lines = [ln for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if lines:
        lines.pop()
    if lines:
        lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        lbl_path.unlink(missing_ok=True)
        (YOLO_IMAGES_DIR / f"{stem}.jpg").unlink(missing_ok=True)

    return {
        "ok": True,
        "boxes": read_frame_labels(frame_idx),
        "stats": get_dataset_stats(),
        "message": "Removed last box from frame",
    }


@app.delete("/api/labels/{frame_idx}")
async def clear_frame_labels(frame_idx: int):
    if STATE.cap is None:
        raise HTTPException(400, "No video loaded")
    stem = STATE.sample_stem(frame_idx)
    (YOLO_LABELS_DIR / f"{stem}.txt").unlink(missing_ok=True)
    (YOLO_IMAGES_DIR / f"{stem}.jpg").unlink(missing_ok=True)
    return {
        "ok": True,
        "boxes": [],
        "stats": get_dataset_stats(),
        "message": f"Cleared all labels on {stem}",
    }


# ---------------------------------------------------------------------------
# HITL Zone Registration (Saves directly to Layer 2 YAMLs)
# ---------------------------------------------------------------------------
class ZoneRequest(BaseModel):
    zone_type: str      # doorway | mattress | monitor_screen | iv_stand
    target_id: str      # e.g. DW_WARD_ENTRANCE or BED_01
    label: str = ""
    bbox: List[int]     # [x1, y1, x2, y2]


@app.get("/api/zones")
async def list_zones():
    doorways = []
    if DOORWAY_CFG_PATH.exists():
        dcfg = yaml.safe_load(DOORWAY_CFG_PATH.read_text(encoding="utf-8")) or {}
        doorways = dcfg.get("doorways", [])

    beds = []
    for p in sorted(OVERRIDES_DIR.glob("bed_*.yaml")):
        if p.name == "bed_template.yaml":
            continue
        bcfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        beds.append(bcfg)

    return {"doorways": doorways, "beds": beds}


@app.post("/api/zone")
async def save_zone(req: ZoneRequest):
    x1, y1, x2, y2 = req.bbox
    if (x2 - x1) < 10 or (y2 - y1) < 10:
        raise HTTPException(400, "Zone box too small")

    polygon = [[int(x1), int(y1)], [int(x2), int(y1)], [int(x2), int(y2)], [int(x1), int(y2)]]
    tid = req.target_id.strip().upper().replace(" ", "_")

    if req.zone_type == "doorway":
        dcfg = {}
        if DOORWAY_CFG_PATH.exists():
            dcfg = yaml.safe_load(DOORWAY_CFG_PATH.read_text(encoding="utf-8")) or {}
        doorways = dcfg.get("doorways", [])
        found = False
        for dw in doorways:
            if dw.get("id") == tid:
                dw["zone_polygon"] = polygon
                if req.label:
                    dw["label"] = req.label
                dw["notes"] = f"Registered via HITL UI ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
                found = True
                break
        if not found:
            doorways.append({
                "id": tid,
                "label": req.label or tid,
                "nominal_width_m": 1.20,
                "min_clear_width_m": 0.90,
                "zone_polygon": polygon,
                "linked_signs": [],
                "priority": "P1",
                "notes": "Registered via HITL UI",
            })
        dcfg["doorways"] = doorways
        DOORWAY_CFG_PATH.write_text(yaml.safe_dump(dcfg, sort_keys=False), encoding="utf-8")
        return {"ok": True, "message": f"Saved doorway zone '{tid}' to doorway_config.yaml"}

    # Bed zone registration -> patient_overrides/<tid>.yaml
    fname = f"{tid.lower()}.yaml"
    bed_path = OVERRIDES_DIR / fname
    if bed_path.exists():
        bcfg = yaml.safe_load(bed_path.read_text(encoding="utf-8")) or {}
    elif BED_TEMPLATE_PATH.exists():
        bcfg = yaml.safe_load(BED_TEMPLATE_PATH.read_text(encoding="utf-8")) or {}
    else:
        bcfg = {"bed_id": tid, "label": req.label or tid, "active": True, "zones": {}}

    bcfg["bed_id"] = tid
    if req.label:
        bcfg["label"] = req.label
    bcfg.setdefault("zones", {})
    bcfg["zones"].setdefault(req.zone_type, {})
    bcfg["zones"][req.zone_type]["polygon"] = polygon
    bed_path.write_text(yaml.safe_dump(bcfg, sort_keys=False), encoding="utf-8")

    return {"ok": True, "message": f"Saved '{req.zone_type}' zone for '{tid}' -> {fname}"}


# ---------------------------------------------------------------------------
# Export Kaggle-Ready YOLOv8 Training Zip
# ---------------------------------------------------------------------------
@app.post("/api/export")
async def export_training_zip():
    all_imgs = sorted(YOLO_IMAGES_DIR.glob("*.jpg"))
    if not all_imgs:
        raise HTTPException(400, "No labeled frames yet. Label at least 1 frame before exporting.")

    # Build train/val split inside DATASET_DIR
    for sub in ["train/images", "train/labels", "val/images", "val/labels"]:
        sub_p = DATASET_DIR / sub
        if sub_p.exists():
            shutil.rmtree(sub_p)
        sub_p.mkdir(parents=True, exist_ok=True)

    indices = list(range(len(all_imgs)))
    random.seed(42)
    random.shuffle(indices)

    if len(all_imgs) == 1:
        train_set, val_set = {0}, {0}
    else:
        split = max(1, int(0.85 * len(indices)))
        train_set = set(indices[:split])
        val_set = set(indices[split:]) or {indices[-1]}

    for idx, img_p in enumerate(all_imgs):
        lbl_p = YOLO_LABELS_DIR / f"{img_p.stem}.txt"
        if idx in train_set:
            shutil.copy(img_p, DATASET_DIR / "train" / "images" / img_p.name)
            if lbl_p.exists():
                shutil.copy(lbl_p, DATASET_DIR / "train" / "labels" / lbl_p.name)
        if idx in val_set:
            shutil.copy(img_p, DATASET_DIR / "val" / "images" / img_p.name)
            if lbl_p.exists():
                shutil.copy(lbl_p, DATASET_DIR / "val" / "labels" / lbl_p.name)

    # Write data.yaml for Kaggle YOLOv8
    data_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "val/images",
        "nc": len(HOSPITAL_CLASSES),
        "names": {int(c["id"]): c["name"] for c in HOSPITAL_CLASSES},
    }
    (DATASET_DIR / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )

    stats = get_dataset_stats()
    info = {
        "created":      datetime.now(timezone.utc).isoformat(),
        "project":      "HOSPITAL_Ward_Monitor",
        "format":       "YOLOv8",
        "train_images": len(train_set),
        "val_images":   len(val_set),
        **stats,
    }
    (DATASET_DIR / "dataset_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = PROJECT_ROOT / "data" / f"hospital_training_export_{ts}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in DATASET_DIR.rglob("*"):
            if fp.is_file():
                zf.write(fp, fp.relative_to(DATASET_DIR))

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    return {
        "ok":       True,
        "zip_name": zip_path.name,
        "zip_path": str(zip_path),
        "size_mb":  round(size_mb, 2),
        "n_images": stats["total_images"],
        "n_boxes":  stats["total_boxes"],
        "message":  f"Exported Kaggle YOLOv8 zip: {zip_path.name} ({size_mb:.2f} MB, {stats['total_images']} imgs, {stats['total_boxes']} boxes)",
    }


@app.get("/api/export/download/{zip_name}")
async def download_export(zip_name: str):
    zp = (PROJECT_ROOT / "data" / zip_name).resolve()
    if zp.parent != (PROJECT_ROOT / "data").resolve() or not zp.exists():
        raise HTTPException(404, "Export zip not found")
    return FileResponse(str(zp), filename=zp.name, media_type="application/zip")


# ---------------------------------------------------------------------------
# WebSocket — stream frames for Play mode
# ---------------------------------------------------------------------------
@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket):
    import asyncio
    await ws.accept()
    try:
        frame_idx = 0
        playing = False
        speed = 1.0
        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=0.01)
                msg = json.loads(raw)
                act = msg.get("action", "")
                if act == "play":
                    playing = True
                    speed = float(msg.get("speed", 1.0))
                    frame_idx = int(msg.get("frame_idx", frame_idx))
                elif act == "pause":
                    playing = False
                elif act == "seek":
                    frame_idx = int(msg.get("frame_idx", frame_idx))
                    playing = False
            except asyncio.TimeoutError:
                pass
            except Exception:
                break

            if playing and STATE.cap is not None:
                if frame_idx >= STATE.total_frames:
                    playing = False
                    await ws.send_json({"event": "ended", "frame_idx": STATE.total_frames - 1})
                    continue
                frame = STATE.read_frame(frame_idx)
                if frame is not None:
                    import base64
                    jpeg = STATE.frame_to_jpeg(frame, quality=72)
                    await ws.send_json({
                        "frame_idx": frame_idx,
                        "jpeg_b64":  base64.b64encode(jpeg).decode("ascii"),
                    })
                frame_idx += 1
                await asyncio.sleep(max(0.01, 1.0 / (STATE.fps * max(0.1, speed))))
            else:
                await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        pass
