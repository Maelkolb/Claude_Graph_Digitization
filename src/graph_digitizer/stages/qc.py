"""S8 — QC: re-project extracted series over the original panel and judge fidelity."""

from __future__ import annotations

from pathlib import Path

from ..cv.overlay import draw_series, load_gray, save_png
from ..logging_setup import get_logger
from ..models import Panel, QCReport, ReconciledSeries
from ..runctx import RunContext

log = get_logger(__name__)


def render_overlay(
    ctx: RunContext, panel: Panel, panel_png: Path, series_px: list[ReconciledSeries]
) -> Path:
    gray = load_gray(panel_png)
    overlay = draw_series(gray, {s.name: s.points_px for s in series_px})
    return save_png(overlay, ctx.artifact_dir("qc") / f"{panel.panel_id}_overlay.png")


def format_hints(report: QCReport) -> str:
    lines = [
        f"- [{issue.severity}] {issue.series or 'general'}: {issue.description}"
        for issue in report.issues
    ]
    return "\n".join(lines) or report.verdict


async def run(
    ctx: RunContext,
    panel: Panel,
    panel_png: Path,
    series_px: list[ReconciledSeries],
) -> tuple[QCReport, Path]:
    """Judge the extraction; returns the report and the overlay path."""
    from ..agents.runner import run_agent

    with ctx.stage("qc", panel_id=panel.panel_id):
        overlay_path = render_overlay(ctx, panel, panel_png, series_px)
        if not series_px:
            report = QCReport(
                overall_score=0.0,
                verdict="No series were extracted for this panel.",
            )
            return report, overlay_path

        prompt = (
            f"Judge the digitization fidelity for panel {panel.panel_id}.\n\n"
            f"Original panel image: {panel_png}\n"
            f"Overlay (extracted series re-projected in color): {overlay_path}\n\n"
            f"Extracted series: {', '.join(s.name for s in series_px)}."
        )
        report, _prov = await run_agent("qc-judge", prompt, QCReport, ctx, "qc")
        log.info(
            "qc_judged",
            overall=round(report.overall_score, 2),
            issues=len(report.issues),
            per_series={k: round(v, 2) for k, v in report.per_series_scores.items()},
        )
        return report, overlay_path
