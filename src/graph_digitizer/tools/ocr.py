"""Thin OCR wrapper around rapidocr-onnxruntime (hint provider, not authority)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from ..cv.overlay import load_gray
from ..cv.panels import crop as crop_np
from ..models import BBox


@lru_cache(maxsize=1)
def _engine() -> Any:
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_region(image_path: Path, box: BBox) -> list[dict[str, Any]]:
    """OCR one region; returns text snippets with full-image pixel boxes."""
    image = load_gray(image_path)
    h, w = image.shape[:2]
    box = box.clamp(w, h)
    region = crop_np(image, box)
    result, _ = _engine()(region)
    out: list[dict[str, Any]] = []
    for quad, text, conf in result or []:
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        out.append(
            {
                "text": text,
                "conf": float(conf),
                "x0": int(min(xs)) + box.x0,
                "y0": int(min(ys)) + box.y0,
                "x1": int(max(xs)) + box.x0,
                "y1": int(max(ys)) + box.y0,
            }
        )
    return out
