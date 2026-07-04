"""Orchestrator QC loop: a failing judgment triggers exactly one re-extraction."""

from pathlib import Path

import pytest

from graph_digitizer.config import AppConfig
from graph_digitizer.models import (
    AxesMetadata,
    BBox,
    Panel,
    PanelResult,
    PixelPoint,
    QCIssue,
    QCReport,
    ReconciledSeries,
    SeriesCandidate,
)
from graph_digitizer.orchestrator import Pipeline
from graph_digitizer.runctx import RunContext


@pytest.fixture
def harness(tmp_path: Path, monkeypatch):
    """Patch all per-panel stages; record call counts and the hints passed."""
    from graph_digitizer.stages import calibrate, extract, metadata, qc, reconcile
    from graph_digitizer.stages import postprocess as postprocess_stage

    panel = Panel(panel_id="p1", bbox=BBox(x0=0, y0=0, x1=100, y1=100))
    meta = AxesMetadata(plot_bbox=BBox(x0=0, y0=0, x1=100, y1=100))
    calls = {"extract": 0, "qc": 0, "hints": [], "qc_scores": []}

    async def fake_metadata(ctx, p, png):
        return meta

    async def fake_extract(ctx, p, png, m, extractors, hints=None):
        calls["extract"] += 1
        calls["hints"].append(hints)
        return [SeriesCandidate(extractor="claude_vision", points_px=[PixelPoint(x=1, y=1)])]

    async def fake_reconcile(ctx, p, png, m, candidates):
        return [ReconciledSeries(name="s", points_px=[PixelPoint(x=1, y=1)])]

    def fake_calibrate(ctx, p, m, series_px):
        return PanelResult(panel=p, metadata=m, series=[])

    def fake_postprocess(ctx, pr, cfg):
        return pr

    async def fake_qc(ctx, p, png, series_px):
        calls["qc"] += 1
        score = calls["qc_scores"][min(calls["qc"] - 1, len(calls["qc_scores"]) - 1)]
        return (
            QCReport(
                overall_score=score,
                issues=[QCIssue(series="s", description="diverges right of x=50")],
                verdict="checked",
            ),
            png,
        )

    monkeypatch.setattr(metadata, "run", fake_metadata)
    monkeypatch.setattr(extract, "run", fake_extract)
    monkeypatch.setattr(reconcile, "run", fake_reconcile)
    monkeypatch.setattr(calibrate, "run", fake_calibrate)
    monkeypatch.setattr(postprocess_stage, "run", fake_postprocess)
    monkeypatch.setattr(qc, "run", fake_qc)

    cfg = AppConfig(runs_dir=tmp_path / "runs")
    ctx = RunContext(cfg, Path("samples/TestGraph3.png"))
    pipeline = Pipeline(cfg)
    return pipeline, ctx, panel, calls


async def test_low_qc_triggers_exactly_one_retry_with_hints(harness, tmp_path):
    pipeline, ctx, panel, calls = harness
    calls["qc_scores"] = [0.3, 0.9]  # bad first, good after retry
    result = await pipeline._run_panel(ctx, panel, tmp_path / "p.png", [], None)
    assert calls["extract"] == 2
    assert calls["qc"] == 2
    assert calls["hints"][0] is None
    assert "diverges right of x=50" in calls["hints"][1]
    assert result is not None and result.qc is not None
    assert result.qc.retried is True
    assert result.qc.overall_score == 0.9


async def test_good_qc_no_retry(harness, tmp_path):
    pipeline, ctx, panel, calls = harness
    calls["qc_scores"] = [0.9]
    result = await pipeline._run_panel(ctx, panel, tmp_path / "p.png", [], None)
    assert calls["extract"] == 1 and calls["qc"] == 1
    assert result.qc.retried is False


async def test_still_bad_after_retry_records_limitation(harness, tmp_path):
    pipeline, ctx, panel, calls = harness
    calls["qc_scores"] = [0.3, 0.3]  # never improves; max_retries=1 -> stop at 2
    result = await pipeline._run_panel(ctx, panel, tmp_path / "p.png", [], None)
    assert calls["extract"] == 2  # exactly one retry, no runaway loop
    assert any("below threshold" in li for li in result.limitations)
