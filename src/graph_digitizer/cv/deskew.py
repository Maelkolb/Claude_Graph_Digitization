"""Deskew: estimate global rotation from dominant near-horizontal/vertical lines.

Historical charts almost always contain long straight structures (axes, grid
rules, plot frames); their median deviation from 0°/90° is a robust skew
estimate even on stained, folded paper where text-based methods fail.
"""

from __future__ import annotations

import cv2
import numpy as np


def estimate_skew_deg(gray: np.ndarray, max_deg: float = 10.0) -> float:
    """Median angular deviation of long Hough lines from the nearest axis."""
    edges = cv2.Canny(gray, 50, 150)
    min_len = max(gray.shape) // 8
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360, threshold=120, minLineLength=min_len, maxLineGap=8
    )
    if lines is None:
        return 0.0

    deviations = []
    for (x0, y0, x1, y1) in np.asarray(lines).reshape(-1, 4):
        angle = np.degrees(np.arctan2(y1 - y0, x1 - x0))
        # Fold into deviation from the nearest multiple of 90°.
        dev = (angle + 45.0) % 90.0 - 45.0
        if abs(dev) <= max_deg:
            deviations.append(dev)
    if not deviations:
        return 0.0
    return float(np.median(deviations))


def rotate(gray: np.ndarray, angle_deg: float, border_value: int = 255) -> np.ndarray:
    """Rotate around the center, keeping the full canvas."""
    if abs(angle_deg) < 0.05:
        return gray
    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
