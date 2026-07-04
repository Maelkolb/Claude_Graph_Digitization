"""Pipeline: the deterministic sequencer that owns all run state.

Claude subagents, CV code, and external models are all invoked from here in a
fixed stage order; every stage's inputs and outputs are pydantic artifacts
persisted to the run directory. See docs/PLAN_BRIEF.md for the design.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import AppConfig
from .extractors.base import CurveExtractor
from .extractors.registry import all_extractors, get_extractors
from .logging_setup import get_logger, setup_logging
from .models import AxesMetadata, DigitizationResult, ImageInfo, PanelResult, Provenance
from .runctx import RunContext

log = get_logger(__name__)

# Stage names accepted by --stop-after, in execution order.
STAGE_ORDER = [
    "ingest",
    "preprocess",
    "detect",
    "metadata",
    "extract",
    "reconcile",
    "calibrate",
    "postprocess",
    "qc",
    "assemble",
]


def _before(stop_after: str | None, stage: str) -> bool:
    """True when the pipeline should stop before running ``stage``."""
    if stop_after is None:
        return False
    return STAGE_ORDER.index(stop_after) < STAGE_ORDER.index(stage)


class Pipeline:
    """Runs the digitization stages S0..S9 for one image at a time."""

    def __init__(self, cfg: AppConfig, extractor_names: list[str] | None = None):
        self.cfg = cfg
        self.extractor_names = extractor_names

    async def run(
        self, image_path: Path, stop_after: str | None = None
    ) -> DigitizationResult | None:
        ctx = RunContext(self.cfg, image_path)
        setup_logging(self.cfg.log_level, ctx.run_dir / "logs" / "run.jsonl")
        log.info("run_started", image=str(image_path), run_dir=str(ctx.run_dir))

        for ext in all_extractors(self.cfg):
            ctx.manifest.extractors_available[ext.name] = ext.available()

        from .stages import assemble, detect, ingest, preprocess

        image_info = ingest.run(ctx)
        if _before(stop_after, "preprocess"):
            return self._finish(ctx)

        pre = preprocess.run(ctx)
        if _before(stop_after, "detect"):
            return self._finish(ctx)

        page = await detect.run(ctx, pre)
        if _before(stop_after, "metadata"):
            return self._finish(ctx)

        extractors = get_extractors(self.cfg, self.extractor_names)
        log.info("extractors_selected", names=[e.name for e in extractors])

        panel_results: list[PanelResult] = []
        for panel_obj, panel_png in detect.panel_images(ctx, pre, page):
            try:
                panel_result = await self._run_panel(
                    ctx, panel_obj, panel_png, extractors, stop_after
                )
            except Exception as exc:
                # One broken panel must not sink the others on the same page.
                log.error(
                    "panel_failed", panel_id=panel_obj.panel_id, error=str(exc), exc_info=True
                )
                ctx.manifest.notes.append(f"panel {panel_obj.panel_id} failed: {exc}")
                panel_result = PanelResult(
                    panel=panel_obj,
                    metadata=AxesMetadata(plot_bbox=panel_obj.bbox, axis_values_present=False),
                    limitations=[f"Panel processing failed: {exc}"],
                )
            if panel_result is not None:
                panel_results.append(panel_result)

        if _before(stop_after, "assemble"):
            return self._finish(ctx)

        result = assemble.run(ctx, image_info, panel_results)
        log.info(
            "run_completed",
            panels=len(result.panels),
            series=sum(len(p.series) for p in result.panels),
            cost_usd=round(result.total_cost_usd, 4),
        )
        return result

    async def _run_panel(
        self,
        ctx: RunContext,
        panel: Any,
        panel_png: Path,
        extractors: list[CurveExtractor],
        stop_after: str | None,
    ) -> PanelResult | None:
        """S3..S8 for one panel, with a bounded QC-driven re-extraction loop."""
        from .stages import calibrate, extract, metadata, qc, reconcile
        from .stages import postprocess as postprocess_stage

        meta = await metadata.run(ctx, panel, panel_png)
        if _before(stop_after, "extract"):
            return None

        hints: str | None = None
        panel_result: PanelResult | None = None
        attempts = self.cfg.qc.max_retries + 1

        for attempt in range(1, attempts + 1):
            candidates = await extract.run(ctx, panel, panel_png, meta, extractors, hints)
            if _before(stop_after, "reconcile"):
                return None

            series_px = await reconcile.run(ctx, panel, panel_png, meta, candidates)
            if _before(stop_after, "calibrate"):
                return None

            panel_result = calibrate.run(ctx, panel, meta, series_px)
            for series in panel_result.series:
                series.provenance.append(
                    Provenance(stage="extract", tool="+".join(sorted({
                        c.extractor for c in candidates
                    })) or "none")
                )
            if _before(stop_after, "postprocess"):
                return panel_result

            panel_result = postprocess_stage.run(ctx, panel_result, self.cfg.postprocess)
            if _before(stop_after, "qc"):
                return panel_result

            report, _overlay = await qc.run(ctx, panel, panel_png, series_px)
            report.retried = attempt > 1
            panel_result.qc = report

            if report.overall_score >= self.cfg.qc.score_threshold or not series_px:
                break
            if attempt < attempts:
                hints = qc.format_hints(report)
                log.warning(
                    "qc_retry",
                    panel_id=panel.panel_id,
                    score=round(report.overall_score, 2),
                    threshold=self.cfg.qc.score_threshold,
                    attempt=attempt,
                )
            else:
                panel_result.limitations.append(
                    f"QC score {report.overall_score:.2f} below threshold "
                    f"{self.cfg.qc.score_threshold} after {attempts} attempt(s); "
                    "series retained with low confidence."
                )
        return panel_result

    def _finish(self, ctx: RunContext) -> DigitizationResult | None:
        """Persist the manifest when stopping early (no assembled result)."""
        ctx.save_manifest()
        log.info("run_stopped_early", stages=len(ctx.manifest.stages))
        return None


async def run_batch(pipeline: Pipeline, images: list[Path]) -> list[dict[str, Any]]:
    """Digitize images sequentially; never let one failure kill the batch."""
    rows: list[dict[str, Any]] = []
    for image in images:
        try:
            result = await pipeline.run(image)
            assert result is not None
            qc_scores = [p.qc.overall_score for p in result.panels if p.qc is not None]
            rows.append(
                {
                    "image": image.name,
                    "panels": len(result.panels),
                    "series": sum(len(p.series) for p in result.panels),
                    "qc": f"{sum(qc_scores) / len(qc_scores):.2f}" if qc_scores else "-",
                    "cost": f"{result.total_cost_usd:.4f}",
                    "status": "ok",
                }
            )
        except Exception as exc:
            log.error("batch_item_failed", image=str(image), error=str(exc), exc_info=True)
            rows.append(
                {
                    "image": image.name,
                    "panels": 0,
                    "series": 0,
                    "qc": "-",
                    "cost": "-",
                    "status": f"FAILED: {type(exc).__name__}",
                }
            )
    return rows


__all__ = ["ImageInfo", "Pipeline", "run_batch"]
