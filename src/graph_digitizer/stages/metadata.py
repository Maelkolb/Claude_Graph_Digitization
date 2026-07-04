"""S3 — metadata: the axis-analyst agent reads axes/ticks/scale/units/legend."""

from __future__ import annotations

from pathlib import Path

from ..logging_setup import get_logger
from ..models import AxesMetadata, Panel, ScaleType
from ..runctx import RunContext
from .calibrate import fit_axis

log = get_logger(__name__)


def _validate_scales(meta: AxesMetadata) -> AxesMetadata:
    """Deterministically verify the agent's scale claims against the tick numbers.

    For every axis with >=3 valued ticks we fit value~px linearly and
    log-linearly; if the better fit contradicts the agent's claim, the numbers
    win and a note records the override (TestGraph6's log axis is the corpus
    case this guards).
    """
    for axis in meta.axes:
        valued = [t for t in axis.ticks if t.value is not None]
        if len(valued) < 3:
            continue
        fit = fit_axis(axis)
        if fit is not None and fit.scale is not axis.scale:
            meta.notes.append(
                f"{axis.orientation}-axis ({axis.side}): scale corrected "
                f"{axis.scale.value} -> {fit.scale.value} by residual check "
                f"(residual {fit.residual:.4f})"
            )
            log.info(
                "scale_overridden",
                axis=f"{axis.orientation}/{axis.side}",
                claimed=axis.scale.value,
                fitted=fit.scale.value,
            )
            axis.scale = fit.scale

    # axis_values_present must reflect the ticks actually delivered.
    has_values = any(a.has_values for a in meta.axes)
    if meta.axis_values_present and not has_values:
        meta.axis_values_present = False
        meta.notes.append("axis_values_present corrected to false: no tick carries a value")
    return meta


async def run(ctx: RunContext, panel: Panel, panel_png: Path) -> AxesMetadata:
    from ..agents.runner import run_agent

    with ctx.stage("metadata", panel_id=panel.panel_id):
        prompt = (
            f"Analyze the chart panel image at: {panel_png}\n"
            f"Chart type (from page analysis): {panel.chart_type}. "
            f"Caption: {panel.caption or 'none'}.\n\n"
            "Extract all axes (including secondary ones), tick pixel positions and "
            "values, scale type, units, titles, the plot area bbox, and the legend. "
            "All pixel coordinates refer to THIS panel image."
        )
        meta, _prov = await run_agent("axis-analyst", prompt, AxesMetadata, ctx, "metadata")
        meta = _validate_scales(meta)
        log.info(
            "metadata_extracted",
            axes=len(meta.axes),
            legend_entries=len(meta.legend),
            axis_values_present=meta.axis_values_present,
            scales=[f"{a.orientation}:{a.scale.value}" for a in meta.axes],
        )
        if any(a.scale is ScaleType.LOG for a in meta.axes):
            log.info("log_scale_detected", panel_id=panel.panel_id)
        ctx.save_artifact("metadata", f"{panel.panel_id}_axes_metadata.json", meta)
        return meta
