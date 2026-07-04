"""S2 — detect: page analysis by the page-analyst agent, cross-checked by CV."""

from __future__ import annotations

from pathlib import Path

from ..cv.overlay import load_gray, save_png
from ..cv.panels import crop, detect_panel_candidates, iou
from ..logging_setup import get_logger
from ..models import BBox, PageAnalysis, Panel
from ..runctx import RunContext
from .preprocess import PreprocessResult

log = get_logger(__name__)


async def run(ctx: RunContext, pre: PreprocessResult) -> PageAnalysis:
    from ..agents.runner import run_agent

    with ctx.stage("detect"):
        gray = load_gray(pre.working_image)
        h, w = gray.shape[:2]
        cv_boxes = detect_panel_candidates(gray)
        ctx.save_artifact("detect", "cv_candidates.json", [b.model_dump() for b in cv_boxes])

        cv_hint = (
            "\n".join(f"- ({b.x0},{b.y0})-({b.x1},{b.y1})" for b in cv_boxes)
            or "- none found"
        )
        prompt = (
            f"Analyze the scanned page image at: {pre.working_image}\n"
            f"Image size: {w}x{h} px.\n\n"
            f"Preprocessing already applied: negative_inverted={pre.is_negative} "
            f"(evidence: {pre.negative_evidence}), rotation_corrected="
            f"{pre.rotation_applied_deg:.2f} deg. Report is_negative for the ORIGINAL scan "
            "(confirm or overrule the heuristic) and any REMAINING rotation you see.\n\n"
            f"A contour heuristic suggests these candidate content regions (may be wrong "
            f"or incomplete):\n{cv_hint}\n\n"
            "Identify every chart panel, its bounding box, chart type, and any caption; "
            "summarize surrounding body text."
        )
        page, _prov = await run_agent("page-analyst", prompt, PageAnalysis, ctx, "detect")

        # Cross-check agent panels against CV candidates; disagreement is a
        # note for the manifest, not a veto — the agent sees more than contours.
        for panel in page.panels:
            best = max((iou(panel.bbox, b) for b in cv_boxes), default=0.0)
            if best < 0.2:
                note = f"panel {panel.panel_id}: no CV candidate overlaps agent bbox (max IoU {best:.2f})"
                ctx.manifest.notes.append(note)
                log.warning("panel_cv_mismatch", panel_id=panel.panel_id, max_iou=round(best, 2))

        if not page.panels:
            log.warning("no_panels_detected_fallback_whole_page")
            page.panels.append(
                Panel(
                    panel_id="p0",
                    bbox=BBox(x0=0, y0=0, x1=w, y1=h),
                    chart_type="unknown",
                    caption=None,
                )
            )
            ctx.manifest.notes.append("page-analyst found no panels; using whole page as p0")

        ctx.save_artifact("detect", "page_analysis.json", page)
        return page


def panel_images(
    ctx: RunContext, pre: PreprocessResult, page: PageAnalysis
) -> list[tuple[Panel, Path]]:
    """Crop each detected panel out of the working image; panels get local pixel space."""
    gray = load_gray(pre.working_image)
    out: list[tuple[Panel, Path]] = []
    for panel in page.panels:
        region = crop(gray, panel.bbox, pad=10)
        path = save_png(region, ctx.artifact_dir("detect") / f"{panel.panel_id}.png")
        log.info(
            "panel_cropped",
            panel_id=panel.panel_id,
            bbox=panel.bbox.model_dump(),
            chart_type=panel.chart_type,
        )
        out.append((panel, path))
    return out
