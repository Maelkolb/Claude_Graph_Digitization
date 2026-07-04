"""Reconciliation math: common-grid resampling, agreement matrix, passthrough."""

from pathlib import Path

import numpy as np
import pytest

from graph_digitizer.config import AppConfig
from graph_digitizer.models import (
    AxesMetadata,
    BBox,
    Panel,
    PixelPoint,
    SeriesCandidate,
)
from graph_digitizer.runctx import RunContext
from graph_digitizer.stages.reconcile import agreement_matrix, resample_to_grid, run


def cand(extractor: str, pts: list[tuple[float, float]], label=None) -> SeriesCandidate:
    return SeriesCandidate(
        extractor=extractor,
        label_hint=label,
        points_px=[PixelPoint(x=x, y=y) for x, y in pts],
    )


class TestResample:
    def test_linear_interpolation(self):
        grid = np.array([0.0, 5.0, 10.0])
        ys = resample_to_grid([PixelPoint(x=0, y=0), PixelPoint(x=10, y=10)], grid)
        assert ys.tolist() == [0.0, 5.0, 10.0]

    def test_nan_outside_range(self):
        grid = np.array([0.0, 5.0, 10.0, 20.0])
        ys = resample_to_grid([PixelPoint(x=5, y=1), PixelPoint(x=10, y=1)], grid)
        assert np.isnan(ys[0]) and np.isnan(ys[3])
        assert ys[1] == 1.0

    def test_single_point_all_nan(self):
        grid = np.array([0.0, 1.0])
        assert np.isnan(resample_to_grid([PixelPoint(x=0, y=0)], grid)).all()


class TestAgreementMatrix:
    def test_identical_curves_agree(self):
        pts = [(float(x), 100.0 + x) for x in range(0, 200, 10)]
        m = agreement_matrix([cand("a", pts), cand("b", pts)], plot_height=200.0)
        assert m[0, 1] == pytest.approx(0.0, abs=1e-9)

    def test_offset_curves_measured(self):
        pts_a = [(float(x), 100.0) for x in range(0, 200, 10)]
        pts_b = [(float(x), 150.0) for x in range(0, 200, 10)]
        m = agreement_matrix([cand("a", pts_a), cand("b", pts_b)], plot_height=200.0)
        assert m[0, 1] == pytest.approx(0.25, rel=0.05)  # 50px / 200px

    def test_no_overlap_is_nan(self):
        pts_a = [(0.0, 1.0), (10.0, 1.0)]
        pts_b = [(500.0, 1.0), (600.0, 1.0)]
        m = agreement_matrix([cand("a", pts_a), cand("b", pts_b)], plot_height=100.0)
        assert np.isnan(m[0, 1])


class TestPassthrough:
    async def test_single_extractor_skips_agent(self, tmp_path: Path, monkeypatch):
        """With one extractor there is nothing to cross-check: no Claude call."""
        import graph_digitizer.agents.runner as runner_mod

        async def explode(*a, **kw):
            raise AssertionError("reconciler agent must not be called")

        monkeypatch.setattr(runner_mod, "run_agent", explode)

        ctx = RunContext(AppConfig(runs_dir=tmp_path / "runs"), Path("samples/TestGraph3.png"))
        panel = Panel(panel_id="p1", bbox=BBox(x0=0, y0=0, x1=100, y1=100))
        meta = AxesMetadata(plot_bbox=BBox(x0=0, y0=0, x1=100, y1=100))
        candidates = [
            cand("claude_vision", [(0.0, 1.0), (10.0, 2.0)], label="alpha"),
            cand("claude_vision", [(0.0, 5.0), (10.0, 6.0)]),
        ]
        result = await run(ctx, panel, tmp_path / "panel.png", meta, candidates)
        assert [r.name for r in result] == ["alpha", "series_2"]
        assert result[0].sources == ["claude_vision"]
        assert result[0].agreement_score == 0.0  # no corroboration possible
        assert ctx.meter.totals.claude_calls == 0

    async def test_empty_candidates(self, tmp_path: Path):
        ctx = RunContext(AppConfig(runs_dir=tmp_path / "runs"), Path("samples/TestGraph3.png"))
        panel = Panel(panel_id="p1", bbox=BBox(x0=0, y0=0, x1=100, y1=100))
        meta = AxesMetadata(plot_bbox=BBox(x0=0, y0=0, x1=100, y1=100))
        assert await run(ctx, panel, tmp_path / "panel.png", meta, []) == []
