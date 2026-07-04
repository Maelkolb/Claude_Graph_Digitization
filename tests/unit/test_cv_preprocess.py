"""CV preprocessing against synthetic ground truth: negatives, borders, deskew."""

from itertools import pairwise

import cv2
import numpy as np
import pytest

from graph_digitizer.cv.deskew import estimate_skew_deg, rotate
from graph_digitizer.cv.negative import find_content_bbox, invert, looks_negative


def synthetic_chart(w: int = 800, h: int = 600) -> np.ndarray:
    """A light page with a dark plot frame, grid, and one curve."""
    img = np.full((h, w), 235, np.uint8)
    cv2.rectangle(img, (80, 60), (w - 60, h - 80), 20, 2)
    for x in range(80, w - 60, 60):
        cv2.line(img, (x, 60), (x, h - 80), 190, 1)
    for y in range(60, h - 80, 55):
        cv2.line(img, (80, y), (w - 60, y), 190, 1)
    pts = [(80 + i * 20, int(h / 2 + 100 * np.sin(i / 5))) for i in range(33)]
    for a, b in pairwise(pts):
        cv2.line(img, a, b, 10, 2)
    return img


class TestNegative:
    def test_positive_page_not_negative(self):
        is_neg, _ = looks_negative(synthetic_chart())
        assert not is_neg

    def test_white_on_black_engraving_is_negative(self):
        # TestGraph1-style: light strokes on dark ground everywhere.
        img = invert(synthetic_chart())
        is_neg, evidence = looks_negative(img)
        assert is_neg
        assert evidence["dark_fraction"] > 0.6

    def test_invert_roundtrip(self):
        img = synthetic_chart()
        assert np.array_equal(invert(invert(img)), img)


class TestContentBBox:
    def test_letterboxed_page_cropped(self):
        # TestGraph3/4/5-style: positive page inside a black film border.
        chart = synthetic_chart(w=500, h=600)
        canvas = np.zeros((660, 1900), np.uint8)
        canvas[30:630, 700:1200] = chart
        bbox = find_content_bbox(canvas)
        assert bbox is not None
        x0, y0, x1, y1 = bbox
        assert abs(x0 - 700) < 25 and abs(x1 - 1200) < 25
        assert abs(y0 - 30) < 25 and abs(y1 - 630) < 25
        # And the cropped content must NOT be treated as a negative.
        is_neg, _ = looks_negative(canvas[y0:y1, x0:x1])
        assert not is_neg

    def test_true_negative_not_cropped(self):
        # Sparse light strokes on dark ground must be inverted, never cropped.
        img = invert(synthetic_chart())
        assert find_content_bbox(img) is None

    def test_borderless_page_not_cropped(self):
        assert find_content_bbox(synthetic_chart()) is None


class TestDeskew:
    @pytest.mark.parametrize("angle", [-4.0, -1.5, 2.0, 5.0])
    def test_rotation_recovered_within_half_degree(self, angle: float):
        img = synthetic_chart()
        skewed = rotate(img, angle, border_value=235)
        estimated = estimate_skew_deg(skewed)
        # rotate() applied +angle; the estimator measures the resulting skew,
        # and rotate(estimated) must undo it.
        recovered = rotate(skewed, estimated, border_value=235)
        residual = estimate_skew_deg(recovered)
        assert abs(residual) < 0.5

    def test_straight_image_zero_skew(self):
        assert abs(estimate_skew_deg(synthetic_chart())) < 0.3
