"""Photographic-negative detection and inversion.

Two corpus cases motivate the heuristic:
- TestGraph3: a positive chart photographed onto film — bright chart floating in
  a black surround (border dark, interior bright... but inverted line work).
- TestGraph1: an engraving printed white-on-black — dark everywhere with light
  strokes.

Downstream stages want dark ink on light paper, so both should be inverted when
the evidence says the majority of the *content* is light-on-dark.
"""

from __future__ import annotations

import numpy as np


def border_median(gray: np.ndarray, frac: float = 0.05) -> float:
    """Median luminance of a border frame covering ``frac`` of each dimension."""
    h, w = gray.shape[:2]
    bh, bw = max(1, int(h * frac)), max(1, int(w * frac))
    strips = [gray[:bh, :], gray[-bh:, :], gray[:, :bw], gray[:, -bw:]]
    return float(np.median(np.concatenate([s.ravel() for s in strips])))


def looks_negative(gray: np.ndarray) -> tuple[bool, dict[str, float]]:
    """Decide whether the scan is light-on-dark and should be inverted.

    Returns the decision plus the evidence values (logged and, in ambiguous
    cases, offered to the page-analyst agent for confirmation).
    """
    border = border_median(gray)
    global_median = float(np.median(gray))
    dark_fraction = float((gray < 96).mean())

    evidence = {
        "border_median": border,
        "global_median": global_median,
        "dark_fraction": dark_fraction,
    }
    # Dark border AND dark overall: film negative or white-on-black print.
    is_negative = (border < 80 and global_median < 128) or dark_fraction > 0.6
    return is_negative, evidence


def invert(gray: np.ndarray) -> np.ndarray:
    return 255 - gray


def find_content_bbox(
    gray: np.ndarray,
    dark_thresh: int = 64,
    min_bright_frac: float = 0.2,
    min_crop_frac: float = 0.02,
) -> tuple[int, int, int, int] | None:
    """Locate the bright content region inside a dark scan/film border.

    Film photographs (TestGraph3) and letterboxed scans (TestGraph4/5/6) embed a
    positive, light-paper chart in a black frame. That frame must be cropped —
    NOT inverted: the dark border makes the page *look* like a negative while
    the content itself is already dark-ink-on-light.

    Returns (x0, y0, x1, y1) or None when there is no meaningful border to
    remove (all-bright page, or an all-dark true negative like TestGraph1).
    """
    h, w = gray.shape[:2]
    bright = gray > dark_thresh
    if bright.mean() < 0.05:  # essentially no bright content: a true negative
        return None

    col_frac = bright.mean(axis=0)
    row_frac = bright.mean(axis=1)

    def _span(fracs: np.ndarray) -> tuple[int, int] | None:
        idx = np.where(fracs > min_bright_frac)[0]
        if len(idx) == 0:
            return None
        return int(idx[0]), int(idx[-1]) + 1

    x_span, y_span = _span(col_frac), _span(row_frac)
    if x_span is None or y_span is None:
        return None
    x0, x1 = x_span
    y0, y1 = y_span
    # A narrow portrait page in a wide letterbox is fine (TestGraph4/5 use ~28%
    # of the width), but reject implausibly small regions.
    if (x1 - x0) < 0.15 * w or (y1 - y0) < 0.15 * h:
        return None
    removed = max(x0, w - x1) / w + max(y0, h - y1) / h
    if removed < min_crop_frac:  # nothing worth cropping
        return None
    # The region must be a bright page/card, not sparse light strokes on dark
    # ground (a true white-on-black engraving must be inverted, not cropped).
    if bright[y0:y1, x0:x1].mean() < 0.5:
        return None
    # Small margin so content touching the frame edge is not clipped.
    pad = max(2, int(0.005 * max(w, h)))
    return (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
