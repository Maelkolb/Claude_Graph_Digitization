"""S7 — postprocess: order, dedup, optionally smooth; attach provenance."""

from __future__ import annotations

from ..config import PostprocessConfig
from ..logging_setup import get_logger
from ..models import PanelResult
from ..runctx import RunContext

log = get_logger(__name__)


def _dedup_sorted(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort by x and collapse duplicate x values to their mean y."""
    if not points:
        return points
    ordered = sorted(points)
    out: list[tuple[float, float]] = []
    i = 0
    while i < len(ordered):
        j = i
        ys = []
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            ys.append(ordered[j][1])
            j += 1
        out.append((ordered[i][0], sum(ys) / len(ys)))
        i = j
    return out


def _smooth(points: list[tuple[float, float]], window: int) -> list[tuple[float, float]]:
    from scipy.signal import savgol_filter

    if len(points) < window:
        return points
    ys = savgol_filter([p[1] for p in points], window_length=window, polyorder=2)
    return [(p[0], float(y)) for p, y in zip(points, ys, strict=True)]


def run(ctx: RunContext, panel_result: PanelResult, cfg: PostprocessConfig) -> PanelResult:
    with ctx.stage("postprocess", panel_id=panel_result.panel.panel_id):
        for series in panel_result.series:
            n_before = len(series.points)
            series.points = _dedup_sorted(series.points)
            if cfg.smoothing:
                series.points = _smooth(series.points, cfg.smoothing_window)
                series.smoothing_applied = True
            log.info(
                "series_postprocessed",
                series=series.name,
                points=len(series.points),
                deduped=n_before - len(series.points),
                smoothed=series.smoothing_applied,
            )
        return panel_result
