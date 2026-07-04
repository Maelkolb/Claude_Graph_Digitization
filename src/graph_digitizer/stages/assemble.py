"""S9 — assemble: write the final deliverables into the run's output directory."""

from __future__ import annotations

import re
import shutil

from ..logging_setup import get_logger
from ..models import DigitizationResult, ImageInfo, PanelResult
from ..runctx import RunContext

log = get_logger(__name__)

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe(name: str) -> str:
    return _SAFE_RE.sub("_", name).strip("_") or "series"


def _write_csv(ctx: RunContext, panel_result: PanelResult) -> list[str]:
    written = []
    for series in panel_result.series:
        path = (
            ctx.run_dir
            / "output"
            / f"{panel_result.panel.panel_id}_{_safe(series.name)}.csv"
        )
        header = [
            f"# series: {series.name}",
            f"# panel: {panel_result.panel.panel_id}",
            f"# coord_space: {series.coord_space.value}",
            f"# unit_x: {series.unit_x or ''}",
            f"# unit_y: {series.unit_y or ''}",
            f"# confidence: {series.confidence:.2f}",
            "x,y",
        ]
        rows = [f"{x:.6g},{y:.6g}" for x, y in series.points]
        path.write_text("\n".join(header + rows) + "\n")
        written.append(path.name)
    return written


def _write_report(ctx: RunContext, result: DigitizationResult) -> None:
    lines = [
        f"# Digitization report — {result.run_id}",
        "",
        f"Source: `{result.source_image.path}` "
        f"({result.source_image.width}x{result.source_image.height}, "
        f"sha256 `{result.source_image.sha256[:16]}…`)",
        f"Total Claude cost: ${result.total_cost_usd:.4f}",
        "",
    ]
    if result.limitations:
        lines += ["## Limitations", *[f"- {li}" for li in result.limitations], ""]
    for pr in result.panels:
        lines += [
            f"## Panel {pr.panel.panel_id} ({pr.panel.chart_type})",
            "",
            f"- bbox: ({pr.panel.bbox.x0},{pr.panel.bbox.y0})-({pr.panel.bbox.x1},{pr.panel.bbox.y1})",
            f"- axes: {len(pr.metadata.axes)}; axis values present: {pr.metadata.axis_values_present}",
        ]
        if pr.qc is not None:
            lines.append(f"- QC score: {pr.qc.overall_score:.2f} — {pr.qc.verdict}")
        if pr.limitations:
            lines += [f"- limitation: {li}" for li in pr.limitations]
        lines.append("")
        if pr.series:
            lines += [
                "| series | points | space | confidence | sources |",
                "|---|---|---|---|---|",
            ]
            for s in pr.series:
                lines.append(
                    f"| {s.name} | {len(s.points)} | {s.coord_space.value} "
                    f"| {s.confidence:.2f} | {', '.join(p.tool for p in s.provenance) or '-'} |"
                )
            lines.append("")
        else:
            lines += ["_No series extracted._", ""]
    (ctx.run_dir / "output" / "report.md").write_text("\n".join(lines))


def run(
    ctx: RunContext, image_info: ImageInfo, panel_results: list[PanelResult]
) -> DigitizationResult:
    with ctx.stage("assemble"):
        limitations = sorted({li for pr in panel_results for li in pr.limitations})
        result = DigitizationResult(
            run_id=ctx.run_id,
            source_image=image_info,
            panels=panel_results,
            total_cost_usd=ctx.meter.totals.cost_usd,
            limitations=limitations,
        )
        (ctx.run_dir / "output" / "result.json").write_text(result.model_dump_json(indent=2))

        csvs = []
        for pr in panel_results:
            csvs.extend(_write_csv(ctx, pr))
            qc_overlay = ctx.run_dir / "artifacts" / "qc" / f"{pr.panel.panel_id}_overlay.png"
            if qc_overlay.exists():
                shutil.copy(qc_overlay, ctx.run_dir / "output" / f"overlay_{pr.panel.panel_id}.png")

        _write_report(ctx, result)
        ctx.save_manifest()
        log.info("outputs_written", csvs=csvs, output_dir=str(ctx.run_dir / "output"))
        return result
