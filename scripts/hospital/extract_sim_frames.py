"""
scripts/hospital/extract_sim_frames.py
=========================================
Helper CLI to extract evenly-spaced frames from the 3D sim MP4 videos into
`data/datasets/hospital/raw_frames/` (optional bulk extraction before labeling
or external annotation, e.g., Roboflow / CVAT / Kaggle).

Usage:
    python scripts/hospital/extract_sim_frames.py
    python scripts/hospital/extract_sim_frames.py --step 30 --max-per-video 60
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_quality import ImageQualityChecker

DEFAULT_VIDEO_DIR = Path(
    r"C:\Users\GANGARI DHRUVAVEER\Downloads\Hospital_AIML_Dataset_Lite-20261204T044934Z-1-001\Hospital_AIML_Dataset_Lite\RGB_Videos"
)


def extract_frames(
    input_dir: Path,
    output_dir: Path,
    step: int = 30,
    max_per_video: int = 50,
    check_quality: bool = True,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(input_dir.glob("*.mp4"))
    if not videos:
        print(f"No .mp4 files found in {input_dir}")
        return 0

    qc = ImageQualityChecker() if check_quality else None
    total_saved = 0

    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print(f"[SKIP] Cannot open {vp.name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        saved_here = 0
        idx = 0
        while idx < total_frames and saved_here < max_per_video:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break

            if qc is not None:
                q = qc.check(frame)
                if q.get("quality") == "UNUSABLE":
                    idx += step
                    continue

            out_name = f"{vp.stem}_f{idx:06d}.jpg"
            cv2.imwrite(str(output_dir / out_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_here += 1
            total_saved += 1
            idx += step

        cap.release()
        print(f"  {vp.name}: extracted {saved_here} frames")

    print(f"\nTotal saved: {total_saved} frames -> {output_dir}")
    return total_saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from Hospital sim videos")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "datasets" / "hospital" / "raw_frames",
    )
    parser.add_argument("--step", type=int, default=30, help="Extract every Nth frame")
    parser.add_argument("--max-per-video", type=int, default=50, help="Max frames per video")
    parser.add_argument("--no-quality-gate", action="store_true")
    args = parser.parse_args()

    extract_frames(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        step=args.step,
        max_per_video=args.max_per_video,
        check_quality=not args.no_quality_gate,
    )
