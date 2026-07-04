"""End-to-end property tests on the repository's sample scans.

These call the Claude API (several opus-class calls per image) — they are
excluded by default (`addopts = -m 'not integration'`) and need credentials:

    python3 -m pytest -m integration tests/integration -q
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from graph_digitizer.config import load_config
from graph_digitizer.models import CoordSpace, ScaleType
from graph_digitizer.orchestrator import Pipeline

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not any(
            os.environ.get(v)
            for v in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDECODE")
        ),
        reason="no Claude credentials",
    ),
]

SAMPLES = Path("samples")


async def digitize(image: Path, tmp_path: Path):
    cfg = load_config(Path("configs/default.yaml"))
    cfg.runs_dir = tmp_path / "runs"
    result = await Pipeline(cfg, extractor_names=["claude_vision"]).run(image)
    assert result is not None
    return result


async def test_testgraph3_negative_years_and_two_series(tmp_path):
    result = await digitize(SAMPLES / "TestGraph3.png", tmp_path)
    panel = result.panels[0]
    x_axis = panel.metadata.primary("x")
    years = {t.value for t in x_axis.ticks if t.value is not None}
    assert {1913.0, 1921.0} <= years
    assert len(panel.series) == 2
    assert all(s.coord_space is CoordSpace.DATA for s in panel.series)


async def test_testgraph6_log_scale_three_series(tmp_path):
    result = await digitize(SAMPLES / "TestGraph6.png", tmp_path)
    panel = result.panels[0]
    y_axis = panel.metadata.primary("y")
    assert y_axis is not None and y_axis.scale is ScaleType.LOG
    assert len(panel.series) == 3


async def test_testgraph1_no_axis_values_normalized_output(tmp_path):
    result = await digitize(SAMPLES / "TestGraph1.png", tmp_path)
    panel = result.panels[0]
    assert panel.metadata.axis_values_present is False
    assert all(s.coord_space is not CoordSpace.DATA for s in panel.series)
    assert result.limitations, "missing-axis limitation must be surfaced"


async def test_forestry_two_panels(tmp_path):
    result = await digitize(SAMPLES / "forestry_A381_II_067.jpeg", tmp_path)
    assert len(result.panels) == 2


async def test_result_structure(tmp_path, snapshot):
    """Pin the result.json structure (keys, not values) with syrupy."""
    result = await digitize(SAMPLES / "TestGraph2.png", tmp_path)
    payload = result.model_dump()

    def keys_only(obj):
        if isinstance(obj, dict):
            return {k: keys_only(v) for k, v in sorted(obj.items())}
        if isinstance(obj, list):
            return [keys_only(obj[0])] if obj else []
        return type(obj).__name__

    assert keys_only(payload) == snapshot
