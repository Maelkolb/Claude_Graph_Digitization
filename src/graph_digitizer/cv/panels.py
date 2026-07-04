"""Panel candidate detection and cropping.

The page-analyst agent is the authority on what the panels *are*; this module
provides (a) a CV cross-check that finds large rectangular content regions and
(b) the crop helper used to cut agreed panel bboxes out of the working image.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..models import BBox


def detect_panel_candidates(
    gray: np.ndarray, min_area_frac: float = 0.08, max_candidates: int = 8
) -> list[BBox]:
    """Large high-contrast rectangular regions that could be chart panels.

    Used to sanity-check the page-analyst's panel proposals — an agent bbox
    that overlaps no CV candidate gets flagged in the run notes, not rejected.
    """
    h, w = gray.shape[:2]
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10
    )
    # Bridge grid/frame gaps so a panel becomes one connected component.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[BBox] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[: max_candidates * 2]:
        x, y, cw, ch = cv2.boundingRect(contour)
        if cw * ch >= min_area_frac * w * h and cw > 40 and ch > 40:
            boxes.append(BBox(x0=x, y0=y, x1=x + cw, y1=y + ch))
    return boxes[:max_candidates]


def iou(a: BBox, b: BBox) -> float:
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union


def crop(image: np.ndarray, bbox: BBox, pad: int = 0) -> np.ndarray:
    h, w = image.shape[:2]
    box = BBox(
        x0=bbox.x0 - pad, y0=bbox.y0 - pad, x1=bbox.x1 + pad, y1=bbox.y1 + pad
    ).clamp(w, h)
    return image[box.y0 : box.y1, box.x0 : box.x1]
