"""S5 — reconcile: cross-check series candidates from independent extractors.

A deterministic pre-pass resamples every candidate onto a common pixel x-grid
and computes a pairwise agreement matrix (mean |Δy| normalized by plot
height). The reconciler agent then sees per-extractor overlay renders plus the
matrix and decides which candidates describe the same drawn series. With only
one extractor contributing, candidates pass through unjudged (agreement 0.0 =
"no corroboration possible").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..cv.overlay import draw_series, load_gray, save_png
from ..logging_setup import get_logger
from ..models import (
    AxesMetadata,
    Panel,
    PixelPoint,
    ReconciledSeries,
    SeriesCandidate,
)
from ..runctx import RunContext

log = get_logger(__name__)


def resample_to_grid(
    points: list[PixelPoint], grid: np.ndarray
) -> np.ndarray:
    """Linear interpolation of a candidate's y(x) onto a common x grid (NaN outside)."""
    if len(points) < 2:
        return np.full_like(grid, np.nan, dtype=float)
    pts = sorted(points, key=lambda p: p.x)
    xs = np.array([p.x for p in pts], dtype=float)
    ys = np.array([p.y for p in pts], dtype=float)
    # Collapse duplicate x (vertical segments) to their mean.
    ux, inverse = np.unique(xs, return_inverse=True)
    if len(ux) < 2:
        return np.full_like(grid, np.nan, dtype=float)
    uy = np.zeros_like(ux)
    for i in range(len(ux)):
        uy[i] = ys[inverse == i].mean()
    out = np.interp(grid, ux, uy, left=np.nan, right=np.nan)
    out[(grid < ux[0]) | (grid > ux[-1])] = np.nan
    return out


def agreement_matrix(
    candidates: list[SeriesCandidate], plot_height: float, n_grid: int = 200
) -> np.ndarray:
    """Pairwise mean |Δy| / plot_height on the overlapping x range (NaN = no overlap)."""
    n = len(candidates)
    matrix = np.full((n, n), np.nan)
    if n == 0:
        return matrix
    all_x = [p.x for c in candidates for p in c.points_px]
    grid = np.linspace(min(all_x), max(all_x), n_grid)
    curves = [resample_to_grid(c.points_px, grid) for c in candidates]
    for i in range(n):
        matrix[i, i] = 0.0
        for j in range(i + 1, n):
            both = ~np.isnan(curves[i]) & ~np.isnan(curves[j])
            if both.sum() < n_grid // 10:
                continue
            diff = float(np.mean(np.abs(curves[i][both] - curves[j][both]))) / max(
                plot_height, 1.0
            )
            matrix[i, j] = matrix[j, i] = diff
    return matrix


def _passthrough(candidates: list[SeriesCandidate]) -> list[ReconciledSeries]:
    return [
        ReconciledSeries(
            name=c.label_hint or f"series_{i + 1}",
            points_px=c.points_px,
            sources=[c.extractor],
            agreement_score=0.0,
            confidence=c.confidence,
        )
        for i, c in enumerate(candidates)
    ]


async def run(
    ctx: RunContext,
    panel: Panel,
    panel_png: Path,
    meta: AxesMetadata,
    candidates: list[SeriesCandidate],
) -> list[ReconciledSeries]:
    from ..agents.definitions import ReconcileResult
    from ..agents.runner import run_agent

    with ctx.stage("reconcile", panel_id=panel.panel_id):
        if not candidates:
            return []

        extractor_names = sorted({c.extractor for c in candidates})
        if len(extractor_names) == 1:
            log.info("reconcile_passthrough", extractor=extractor_names[0])
            ctx.manifest.notes.append(
                f"{panel.panel_id}: single extractor ({extractor_names[0]}), no cross-check"
            )
            result = _passthrough(candidates)
            ctx.save_artifact(
                "reconcile",
                f"{panel.panel_id}_reconciled.json",
                [r.model_dump() for r in result],
            )
            return result

        # Per-extractor overlay renders + composite for the reconciler to judge.
        gray = load_gray(panel_png)
        render_paths: dict[str, Path] = {}
        for ext_name in extractor_names:
            ext_series = {
                (c.label_hint or f"{ext_name}_{i}"): c.points_px
                for i, c in enumerate(candidates)
                if c.extractor == ext_name
            }
            render_paths[ext_name] = save_png(
                draw_series(gray, ext_series),
                ctx.artifact_dir("reconcile") / f"{panel.panel_id}_{ext_name}.png",
            )

        matrix = agreement_matrix(candidates, plot_height=float(meta.plot_bbox.height))
        matrix_lines = []
        for i, c in enumerate(candidates):
            row = " ".join(
                "  -  " if np.isnan(v) else f"{v:.3f}" for v in matrix[i]
            )
            matrix_lines.append(
                f"  [{i}] {c.extractor}/{c.label_hint or '?'} ({len(c.points_px)} pts): {row}"
            )

        renders_block = "\n".join(f"- {name}: {path}" for name, path in render_paths.items())
        prompt = (
            f"Reconcile the series candidates for panel {panel.panel_id}.\n\n"
            f"Original panel image: {panel_png}\n"
            f"Per-extractor overlay renders:\n{renders_block}\n\n"
            f"Candidates and pairwise disagreement matrix (mean |dy| / plot height; "
            f"lower = agree, '-' = no x-overlap):\n" + "\n".join(matrix_lines) + "\n\n"
            f"Legend/axis metadata (JSON):\n{meta.model_dump_json(indent=2)}\n\n"
            "Candidate point data is available in the artifact file "
            f"{ctx.artifact_dir('extract') / (panel.panel_id + '_candidates.json')} — "
            "reference candidates by their [index] above; copy the winning candidate's "
            "points_px into each reconciled series."
        )
        reconciled, _prov = await run_agent(
            "reconciler", prompt, ReconcileResult, ctx, "reconcile"
        )
        result = reconciled.series
        log.info(
            "reconciled",
            n_in=len(candidates),
            n_out=len(result),
            extractors=extractor_names,
        )
        ctx.save_artifact(
            "reconcile",
            f"{panel.panel_id}_reconciled.json",
            [r.model_dump() for r in result],
        )
        return result
