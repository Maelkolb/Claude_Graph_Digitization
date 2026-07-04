"""S4 — extract: run every available extractor; collect all series candidates."""

from __future__ import annotations

from pathlib import Path

from ..extractors.base import CurveExtractor, ExtractorFailure
from ..logging_setup import get_logger
from ..models import AxesMetadata, Panel, SeriesCandidate
from ..runctx import RunContext

log = get_logger(__name__)


async def run(
    ctx: RunContext,
    panel: Panel,
    panel_png: Path,
    meta: AxesMetadata,
    extractors: list[CurveExtractor],
    hints: str | None = None,
) -> list[SeriesCandidate]:
    with ctx.stage("extract", panel_id=panel.panel_id):
        candidates: list[SeriesCandidate] = []
        for ext in extractors:
            try:
                found = await ext.extract(panel_png, meta, ctx, hints=hints)
                log.info("extractor_done", extractor=ext.name, n_series=len(found))
                candidates.extend(found)
            except ExtractorFailure as exc:
                log.warning("extractor_failed", extractor=ext.name, error=str(exc))
                ctx.manifest.notes.append(
                    f"extractor {ext.name} failed on {panel.panel_id}: {exc}"
                )
        ctx.save_artifact(
            "extract",
            f"{panel.panel_id}_candidates.json",
            [c.model_dump() for c in candidates],
        )
        if not candidates:
            log.warning("no_candidates", panel_id=panel.panel_id)
        return candidates
