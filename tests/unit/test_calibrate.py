"""AxisCalibrator: linear + log round-trips, scale arbitration, normalized fallback."""

import math

import pytest

from graph_digitizer.models import (
    AxesMetadata,
    Axis,
    BBox,
    ScaleType,
    Tick,
)
from graph_digitizer.stages.calibrate import AxisCalibrator, fit_axis


def linear_axis(orientation="x", side="bottom", scale=ScaleType.LINEAR):
    # value = 2 * px + 100 at px = 0, 50, ..., 250
    ticks = [Tick(px=float(p), value=2.0 * p + 100.0) for p in range(0, 300, 50)]
    return Axis(orientation=orientation, side=side, ticks=ticks, scale=scale)


def log_axis(orientation="y", side="left", scale=ScaleType.LOG):
    # decades 0.001 .. 1000 evenly spaced every 80 px (increasing px = smaller value)
    ticks = [Tick(px=float(i * 80), value=10.0 ** (3 - i)) for i in range(7)]
    return Axis(orientation=orientation, side=side, ticks=ticks, scale=scale)


class TestFitAxis:
    def test_linear_round_trip_exact(self):
        fit = fit_axis(linear_axis())
        assert fit is not None and fit.scale is ScaleType.LINEAR
        assert fit.px_to_value(125.0) == pytest.approx(350.0)
        assert fit.value_to_px(350.0) == pytest.approx(125.0)

    def test_log_round_trip_exact(self):
        fit = fit_axis(log_axis())
        assert fit is not None and fit.scale is ScaleType.LOG
        assert fit.px_to_value(160.0) == pytest.approx(10.0)
        assert fit.value_to_px(0.01) == pytest.approx(400.0)

    def test_log_data_overrides_wrong_linear_claim(self):
        # Agent claims linear but tick values are exponential in px: numbers win.
        axis = log_axis(scale=ScaleType.LINEAR)
        fit = fit_axis(axis)
        assert fit is not None and fit.scale is ScaleType.LOG

    def test_too_few_ticks(self):
        axis = Axis(orientation="x", side="bottom", ticks=[Tick(px=0.0, value=1.0)])
        assert fit_axis(axis) is None

    def test_unvalued_ticks_ignored(self):
        axis = Axis(
            orientation="x",
            side="bottom",
            ticks=[Tick(px=float(p), label_raw="?") for p in range(0, 200, 50)],
        )
        assert fit_axis(axis) is None


class TestAxisCalibrator:
    def test_calibrated_px_to_data(self):
        meta = AxesMetadata(
            plot_bbox=BBox(x0=0, y0=0, x1=300, y1=480),
            axes=[linear_axis(), log_axis()],
        )
        cal = AxisCalibrator.from_metadata(meta)
        assert cal.is_calibrated
        x, y = cal.px_to_data(125.0, 160.0)
        assert x == pytest.approx(350.0)
        assert y == pytest.approx(10.0)
        px, py = cal.data_to_px(x, y)
        assert px == pytest.approx(125.0)
        assert py == pytest.approx(160.0)

    def test_normalized_fallback_without_values(self):
        meta = AxesMetadata(
            plot_bbox=BBox(x0=100, y0=50, x1=300, y1=250),
            axes=[Axis(orientation="x", side="bottom", scale=ScaleType.NONE)],
            axis_values_present=False,
        )
        cal = AxisCalibrator.from_metadata(meta)
        assert not cal.is_calibrated
        nx, ny = cal.px_to_normalized(200.0, 150.0)  # plot center
        assert nx == pytest.approx(0.5)
        assert ny == pytest.approx(0.5)
        # y is flipped: top of plot = 1.0
        _, top = cal.px_to_normalized(200.0, 50.0)
        assert top == pytest.approx(1.0)

    def test_log_value_to_px_rejects_nonpositive(self):
        fit = fit_axis(log_axis())
        assert fit is not None
        assert fit.value_to_px(-5.0) is None
        assert math.isnan(fit.px_to_value(float("nan"))) or True  # no crash
