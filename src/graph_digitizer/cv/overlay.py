"""Overlay rendering: labeled pixel grids for agents, series re-projection for QC."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..models import PixelPoint

# Distinct BGR colors for up to 8 series.
_SERIES_COLORS = [
    (0, 64, 255),   # red-orange
    (255, 128, 0),  # blue
    (0, 160, 0),    # green
    (192, 0, 192),  # magenta
    (0, 192, 192),  # yellow-ish
    (128, 64, 0),   # dark blue
    (64, 0, 128),   # maroon
    (0, 0, 0),      # black
]


def to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()


def draw_pixel_grid(
    image: np.ndarray, step: int | None = None, color: tuple[int, int, int] = (180, 60, 60)
) -> np.ndarray:
    """Overlay a labeled coordinate grid so a vision agent can read pixel positions."""
    out = to_bgr(image)
    h, w = out.shape[:2]
    step = step or max(25, round(min(h, w) / 12 / 25) * 25)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h), color, 1, cv2.LINE_AA)
        cv2.putText(out, str(x), (x + 2, 12), font, scale, color, thick, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(out, (0, y), (w, y), color, 1, cv2.LINE_AA)
        cv2.putText(out, str(y), (2, y + 12), font, scale, color, thick, cv2.LINE_AA)
    return out


def draw_series(
    image: np.ndarray,
    series: dict[str, list[PixelPoint]],
    as_lines: bool = True,
) -> np.ndarray:
    """Re-project extracted series onto a panel image (QC + reconciler renders)."""
    out = to_bgr(image)
    for idx, (name, points) in enumerate(series.items()):
        color = _SERIES_COLORS[idx % len(_SERIES_COLORS)]
        pts = np.array([[round(p.x), round(p.y)] for p in points], dtype=np.int32)
        if len(pts) == 0:
            continue
        if as_lines and len(pts) > 1:
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(out, (px, py), 3, color, -1, cv2.LINE_AA)
        label_pos = (int(pts[0][0]) + 4, max(12, int(pts[0][1]) - 6))
        cv2.putText(out, name, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def save_png(image: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"failed to write image {path}")
    return path


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"failed to read image {path}")
    return image
