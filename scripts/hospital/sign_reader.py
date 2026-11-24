"""
scripts/hospital/sign_reader.py
================================
Layer 3 — Use Case Script (Hospital Ward Monitor)
Use Case: Restricted Sign Reader

What it does
------------
Scans camera frames for restricted area signage using OCR and YOLO.
Outputs a hazard observation when restricted keywords are found.

Dependencies
------------
  pip install easyocr        (preferred — CPU-friendly, no tesseract install)
  OR
  pip install paddlepaddle paddleocr   (alternative)

The class degrades gracefully if EasyOCR is not installed — it logs a warning
and returns an empty list rather than crashing.

Output per detection (dict)
---------------------------
{
    "hazard_type": "restricted_sign",
    "subtype": "MRI" | "RADIATION" | "STAFF_ONLY" | ...,
    "text_read": "MRI ROOM",
    "linked_doorway_id": "DW_MRI_SUITE" | null,
    "confidence": 0.0–1.0,
    "bbox": [x1, y1, x2, y2],
    "timestamp": <epoch>
}
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Try importing EasyOCR — graceful degradation if not installed
# ---------------------------------------------------------------------------

try:
    import easyocr
    _EASYOCR_AVAILABLE = True
except ImportError:
    _EASYOCR_AVAILABLE = False
    logger.warning(
        "EasyOCR not installed. SignReader will return empty results. "
        "Install with: pip install easyocr"
    )


# ---------------------------------------------------------------------------
# Default restricted keywords (must also exist in ward_defaults.yaml)
# ---------------------------------------------------------------------------

DEFAULT_RESTRICTED_KEYWORDS = [
    "MRI", "X-RAY", "RADIATION", "OPERATING THEATRE", "OT",
    "STAFF ONLY", "NO ENTRY", "ISOLATION", "STERILE AREA",
]


# ---------------------------------------------------------------------------
# SignReader class
# ---------------------------------------------------------------------------

class SignReader:
    """
    Scans frames for restricted area signs.

    Parameters
    ----------
    cfg             : ward config dict (from ward_defaults.yaml)
    doorway_map     : dict mapping sign keywords to doorway IDs
                      e.g. {"MRI": "DW_MRI_SUITE"}
                      Built from doorway_config.yaml at startup.
    """

    def __init__(self, cfg: dict, doorway_map: Optional[dict] = None):
        self._cfg         = cfg
        self._doorway_map = doorway_map or {}
        sign_cfg          = cfg.get("sign_reader", {})

        self._keywords: list[str] = [
            kw.upper() for kw in sign_cfg.get("restricted_keywords", DEFAULT_RESTRICTED_KEYWORDS)
        ]
        self._conf_threshold: float = sign_cfg.get("ocr_confidence_threshold", 0.60)
        self._min_text_height: int  = sign_cfg.get("min_text_height_px", 12)
        self._languages: list[str]  = sign_cfg.get("language_hints", ["en"])

        self._reader = None
        if _EASYOCR_AVAILABLE:
            try:
                self._reader = easyocr.Reader(self._languages, gpu=False, verbose=False)
                logger.info("EasyOCR reader initialised (CPU mode).")
            except Exception as exc:
                logger.error("EasyOCR init failed: %s", exc)
                self._reader = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan_frame(
        self,
        frame: np.ndarray,
        sign_bboxes: Optional[list[dict]] = None,
        linked_doorway_id: Optional[str] = None,
    ) -> list[dict]:
        """
        Scan a frame (or sign-ROI crops) for restricted text.

        Parameters
        ----------
        frame             : full RGB frame (H, W, 3) uint8
        sign_bboxes       : optional pre-detected sign boxes from YOLO
                            [{x1,y1,x2,y2,confidence,class_name}, ...]
                            If None, scans the full frame.
        linked_doorway_id : doorway to associate findings with (or None)

        Returns
        -------
        List of hazard observation dicts (empty if nothing found).
        """
        if self._reader is None:
            if not _EASYOCR_AVAILABLE:
                logger.warning("EasyOCR unavailable — skipping sign scan.")
            return []

        results = []

        if sign_bboxes:
            # Scan each sign crop separately — faster and more accurate
            for box in sign_bboxes:
                crop = self._crop_frame(frame, box)
                if crop is None:
                    continue
                detections = self._run_ocr(crop, box)
                results.extend(detections)
        else:
            # Full-frame scan (slower — use when no YOLO sign detections)
            detections = self._run_ocr(frame, bbox=None)
            results.extend(detections)

        # Attach doorway linkage
        for obs in results:
            if obs.get("linked_doorway_id") is None:
                obs["linked_doorway_id"] = linked_doorway_id

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_ocr(
        self,
        image: np.ndarray,
        bbox: Optional[dict],
    ) -> list[dict]:
        """Run EasyOCR on an image and return matched hazard observations."""
        try:
            ocr_results = self._reader.readtext(image, detail=1, paragraph=False)
        except Exception as exc:
            logger.error("OCR failed: %s", exc)
            return []

        observations = []
        for (coords, text, conf) in ocr_results:
            if conf < self._conf_threshold:
                continue
            if not text or len(text.strip()) < 2:
                continue

            text_upper = text.upper().strip()

            # Height check using OCR coords
            ys = [pt[1] for pt in coords]
            text_height = max(ys) - min(ys)
            if text_height < self._min_text_height:
                continue

            matched_keyword = self._match_keyword(text_upper)
            if matched_keyword is None:
                continue

            # Build output bbox in frame coordinates
            if bbox:
                # Offset OCR coords by crop origin
                xs = [pt[0] + bbox["x1"] for pt in coords]
                ys_abs = [pt[1] + bbox["y1"] for pt in coords]
            else:
                xs = [pt[0] for pt in coords]
                ys_abs = [pt[1] for pt in coords]

            obs_bbox = [
                int(min(xs)), int(min(ys_abs)),
                int(max(xs)), int(max(ys_abs)),
            ]

            observations.append({
                "hazard_type":       "restricted_sign",
                "subtype":           matched_keyword,
                "text_read":         text,
                "linked_doorway_id": self._doorway_map.get(matched_keyword),
                "confidence":        round(conf, 3),
                "bbox":              obs_bbox,
                "timestamp":         time.time(),
            })

        return observations

    def _match_keyword(self, text: str) -> Optional[str]:
        """Return the first matching restricted keyword, or None."""
        for kw in self._keywords:
            if kw in text:
                return kw
        return None

    @staticmethod
    def _crop_frame(frame: np.ndarray, box: dict) -> Optional[np.ndarray]:
        """Crop frame to bbox, with bounds check."""
        h, w = frame.shape[:2]
        x1 = max(int(box.get("x1", 0)), 0)
        y1 = max(int(box.get("y1", 0)), 0)
        x2 = min(int(box.get("x2", w)), w)
        y2 = min(int(box.get("y2", h)), h)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]
