"""RunContext: run directory layout, stage lifecycle, artifact + cost tracking."""

import json
from pathlib import Path

import pytest

from graph_digitizer.config import AppConfig
from graph_digitizer.models import Provenance
from graph_digitizer.runctx import RunContext


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    cfg = AppConfig(runs_dir=tmp_path / "runs")
    return RunContext(cfg, Path("samples/TestGraph3.png"))


def test_run_dir_layout(ctx: RunContext):
    assert (ctx.run_dir / "artifacts").is_dir()
    assert (ctx.run_dir / "output").is_dir()
    assert (ctx.run_dir / "logs").is_dir()
    assert "testgraph3" in ctx.run_id


def test_stage_lifecycle_success(ctx: RunContext):
    with ctx.stage("ingest") as record:
        assert record.status == "running"
    assert ctx.manifest.stages[-1].status == "completed"
    assert ctx.manifest.stages[-1].duration_s >= 0
    manifest = json.loads((ctx.run_dir / "manifest.json").read_text())
    assert manifest["stages"][0]["stage"] == "ingest"


def test_stage_lifecycle_failure_recorded(ctx: RunContext):
    with pytest.raises(ValueError), ctx.stage("preprocess"):
        raise ValueError("boom")
    record = ctx.manifest.stages[-1]
    assert record.status == "failed"
    assert record.error is not None and "boom" in record.error


def test_artifact_saved_and_attached_to_stage(ctx: RunContext):
    with ctx.stage("preprocess"):
        path = ctx.save_artifact("preprocess", "gray.txt", "fake-image")
    assert path.read_text() == "fake-image"
    assert "artifacts/preprocess/gray.txt" in ctx.manifest.stages[-1].artifacts


def test_cost_meter_accumulates(ctx: RunContext):
    ctx.record_claude_call(
        Provenance(stage="detect", tool="page-analyst", input_tokens=100,
                   output_tokens=50, cost_usd=0.01, duration_s=1.0)
    )
    ctx.record_claude_call(
        Provenance(stage="metadata", tool="axis-analyst", input_tokens=200,
                   output_tokens=100, cost_usd=0.02, duration_s=2.0)
    )
    totals = ctx.meter.totals
    assert totals.claude_calls == 2
    assert totals.input_tokens == 300
    assert totals.cost_usd == pytest.approx(0.03)
