"""S6 — calibrate: map pixel coordinates into data coordinates.

``AxisCalibrator`` least-squares-fits px→value per axis (linear) or
px→log10(value) (log scale). With no numeric ticks — common on historical
engravings — it degrades to normalized [0,1] coordinates over the plot area
and the panel result carries an explicit limitation instead of invented
numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..logging_setup import get_logger
from ..models import (
    AxesMetadata,
    Axis,
    CoordSpace,
    Panel,
    PanelResult,
    ReconciledSeries,
    ScaleType,
    Series,
)
from ..runctx import RunContext

log = get_logger(__name__)

NO_AXIS_LIMITATION = (
    "No numeric axis values present; coordinates are fractions of the plot area "
    "(x: 0=left..1=right, y: 0=bottom..1=top), not data units."
)


@dataclass
class AxisFit:
    """value = a*px + b (linear) or log10(value) = a*px + b (log)."""

    scale: ScaleType
    a: float
    b: float
    residual: float  # normalized RMS residual of the fit
    unit: str | None = None

    def px_to_value(self, px: float) -> float:
        v = self.a * px + self.b
        return 10.0**v if self.scale is ScaleType.LOG else v

    def value_to_px(self, value: float) -> float | None:
        if self.a == 0:
            return None
        if self.scale is ScaleType.LOG:
            if value <= 0:
                return None
            value = math.log10(value)
        return (value - self.b) / self.a


def fit_axis(axis: Axis) -> AxisFit | None:
    """Fit the best px→value mapping for one axis, choosing linear vs log by residual."""
    ticks = [(t.px, t.value) for t in axis.ticks if t.value is not None]
    if len(ticks) < 2:
        return None
    px = np.array([t[0] for t in ticks], dtype=float)
    values = np.array([t[1] for t in ticks], dtype=float)

    def _lsq(target: np.ndarray) -> tuple[float, float, float]:
        coeffs, *_ = np.linalg.lstsq(np.stack([px, np.ones_like(px)], axis=1), target, rcond=None)
        pred = coeffs[0] * px + coeffs[1]
        spread = float(target.max() - target.min()) or 1.0
        rms = float(np.sqrt(np.mean((pred - target) ** 2))) / spread
        return float(coeffs[0]), float(coeffs[1]), rms

    a_lin, b_lin, res_lin = _lsq(values)
    fits = {ScaleType.LINEAR: AxisFit(ScaleType.LINEAR, a_lin, b_lin, res_lin, axis.unit)}

    if np.all(values > 0) and len(ticks) >= 3:
        a_log, b_log, res_log = _lsq(np.log10(values))
        fits[ScaleType.LOG] = AxisFit(ScaleType.LOG, a_log, b_log, res_log, axis.unit)

    # Respect the analyst's call when its fit is at least comparable; otherwise
    # let the numbers decide (deterministic validation of the agent's claim).
    if axis.scale in fits and fits[axis.scale].residual < 0.05:
        return fits[axis.scale]
    return min(fits.values(), key=lambda f: f.residual)


class AxisCalibrator:
    def __init__(self, x_fit: AxisFit | None, y_fit: AxisFit | None, meta: AxesMetadata):
        self.x_fit = x_fit
        self.y_fit = y_fit
        self.meta = meta

    @classmethod
    def from_metadata(cls, meta: AxesMetadata) -> AxisCalibrator:
        x_axis = meta.primary("x")
        y_axis = meta.primary("y")
        return cls(
            x_fit=fit_axis(x_axis) if x_axis else None,
            y_fit=fit_axis(y_axis) if y_axis else None,
            meta=meta,
        )

    @property
    def is_calibrated(self) -> bool:
        return self.x_fit is not None and self.y_fit is not None

    def px_to_data(self, x_px: float, y_px: float) -> tuple[float, float]:
        assert self.x_fit is not None and self.y_fit is not None
        return self.x_fit.px_to_value(x_px), self.y_fit.px_to_value(y_px)

    def data_to_px(self, x: float, y: float) -> tuple[float | None, float | None]:
        if not self.is_calibrated:
            return None, None
        assert self.x_fit is not None and self.y_fit is not None
        return self.x_fit.value_to_px(x), self.y_fit.value_to_px(y)

    def px_to_normalized(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Fractions of the plot area; y flipped so 0=bottom, 1=top."""
        box = self.meta.plot_bbox
        nx = (x_px - box.x0) / box.width
        ny = 1.0 - (y_px - box.y0) / box.height
        return nx, ny


def run(
    ctx: RunContext,
    panel: Panel,
    meta: AxesMetadata,
    series_px: list[ReconciledSeries],
) -> PanelResult:
    with ctx.stage("calibrate", panel_id=panel.panel_id):
        calibrator = AxisCalibrator.from_metadata(meta)
        limitations: list[str] = []

        if calibrator.is_calibrated:
            coord_space = CoordSpace.DATA
            convert = calibrator.px_to_data
            assert calibrator.x_fit is not None and calibrator.y_fit is not None
            log.info(
                "calibrated",
                x_scale=calibrator.x_fit.scale.value,
                y_scale=calibrator.y_fit.scale.value,
                x_residual=round(calibrator.x_fit.residual, 4),
                y_residual=round(calibrator.y_fit.residual, 4),
            )
        else:
            coord_space = CoordSpace.NORMALIZED
            convert = calibrator.px_to_normalized
            limitations.append(NO_AXIS_LIMITATION)
            log.warning("calibration_unavailable", axis_values_present=meta.axis_values_present)

        x_axis, y_axis = meta.primary("x"), meta.primary("y")
        series: list[Series] = []
        for rec in series_px:
            points = [convert(p.x, p.y) for p in rec.points_px]
            series.append(
                Series(
                    name=rec.name,
                    unit_x=x_axis.unit if x_axis and coord_space is CoordSpace.DATA else None,
                    unit_y=y_axis.unit if y_axis and coord_space is CoordSpace.DATA else None,
                    coord_space=coord_space,
                    points=points,
                    confidence=rec.confidence,
                )
            )

        result = PanelResult(panel=panel, metadata=meta, series=series, limitations=limitations)
        ctx.save_artifact("calibrate", f"{panel.panel_id}_panel_result.json", result)
        return result
