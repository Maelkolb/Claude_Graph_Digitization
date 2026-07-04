"""Binarization variants, saved side by side.

No single threshold works across a 200-year corpus: Otsu handles clean prints,
adaptive Gaussian survives uneven lighting, Sauvola is the standard for
degraded document scans. All three are produced so downstream tools (and the
vision agents, via crops) can pick whichever separates ink from paper best.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola


def otsu(gray: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary


def adaptive(gray: np.ndarray, block_size: int = 51, c: int = 10) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c
    )


def sauvola(gray: np.ndarray, window_size: int = 41) -> np.ndarray:
    thresh = threshold_sauvola(gray, window_size=window_size)
    return ((gray > thresh) * 255).astype(np.uint8)


def all_variants(gray: np.ndarray) -> dict[str, np.ndarray]:
    return {"otsu": otsu(gray), "adaptive": adaptive(gray), "sauvola": sauvola(gray)}
