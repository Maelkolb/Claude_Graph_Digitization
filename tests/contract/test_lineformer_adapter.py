"""LineFormer adapter contract: subprocess JSON protocol and failure paths.

A fake runner script stands in for the real model so these tests need no
torch/mmcv. The contract: the adapter passes --image/--config/--weights,
parses ``{"series": [{"label", "score", "points"}]}`` from stdout, and turns
every failure mode (bad exit, garbage stdout, timeout) into ExtractorFailure.
"""

import stat
import sys
from pathlib import Path

import pytest

from graph_digitizer.config import AppConfig, LineFormerConfig
from graph_digitizer.extractors.base import ExtractorFailure
from graph_digitizer.extractors.lineformer import LineFormerExtractor
from graph_digitizer.runctx import RunContext


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    cfg = AppConfig(runs_dir=tmp_path / "runs")
    return RunContext(cfg, Path("samples/TestGraph3.png"))


def make_cfg(tmp_path: Path, runner_body: str) -> LineFormerConfig:
    """A LineFormerConfig whose 'interpreter' is the current python and whose
    runner is a scripted stand-in."""
    runner = tmp_path / "fake_runner.py"
    runner.write_text(runner_body)
    runner.chmod(runner.stat().st_mode | stat.S_IEXEC)
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"fake")
    config_file = tmp_path / "config.py"
    config_file.write_text("# fake mmdet config")
    return LineFormerConfig(
        python=Path(sys.executable),
        runner=runner,
        weights=weights,
        config_file=config_file,
        timeout_s=10,
    )


GOOD_RUNNER = """
import json, sys
json.dump({"series": [
    {"label": None, "score": 0.9, "points": [[10, 20], [30, 25], [50, 22]]},
    {"label": "B", "score": 0.7, "points": [[10, 80], [30, 78]]},
    {"label": None, "score": 0.5, "points": []},
]}, sys.stdout)
"""


class TestLineFormerAdapter:
    async def test_parses_series_candidates(self, ctx, tmp_path):
        ext = LineFormerExtractor(make_cfg(tmp_path, GOOD_RUNNER))
        assert ext.available()
        cands = await ext.extract(tmp_path / "panel.png", None, ctx)
        assert len(cands) == 2  # the empty-points line is dropped
        assert cands[0].extractor == "lineformer"
        assert cands[0].confidence == pytest.approx(0.9)
        assert (cands[0].points_px[1].x, cands[0].points_px[1].y) == (30.0, 25.0)
        assert cands[1].label_hint == "B"

    async def test_nonzero_exit_raises(self, ctx, tmp_path):
        ext = LineFormerExtractor(
            make_cfg(tmp_path, "import sys; sys.stderr.write('cuda oom'); sys.exit(4)")
        )
        with pytest.raises(ExtractorFailure, match="exited 4"):
            await ext.extract(tmp_path / "panel.png", None, ctx)

    async def test_malformed_json_raises(self, ctx, tmp_path):
        ext = LineFormerExtractor(make_cfg(tmp_path, "print('this is not json')"))
        with pytest.raises(ExtractorFailure, match="unparseable"):
            await ext.extract(tmp_path / "panel.png", None, ctx)

    async def test_missing_series_key_raises(self, ctx, tmp_path):
        ext = LineFormerExtractor(make_cfg(tmp_path, "print('{}')"))
        with pytest.raises(ExtractorFailure, match="unparseable"):
            await ext.extract(tmp_path / "panel.png", None, ctx)

    async def test_timeout_raises(self, ctx, tmp_path):
        cfg = make_cfg(tmp_path, "import time; time.sleep(60)")
        cfg.timeout_s = 1
        ext = LineFormerExtractor(cfg)
        with pytest.raises(ExtractorFailure, match="timed out"):
            await ext.extract(tmp_path / "panel.png", None, ctx)

    def test_unavailable_when_interpreter_missing(self, tmp_path):
        cfg = LineFormerConfig(python=tmp_path / "nope/python")
        ext = LineFormerExtractor(cfg)
        assert not ext.available()
        assert "make lineformer-env" in ext.unavailable_reason()

    def test_unavailable_when_weights_missing(self, ctx, tmp_path):
        cfg = make_cfg(tmp_path, GOOD_RUNNER)
        cfg.weights.unlink()
        ext = LineFormerExtractor(cfg)
        assert not ext.available()
        assert "weights" in ext.unavailable_reason()

    def test_runner_json_contract_matches_real_runner(self, tmp_path):
        """The real runner script and the adapter agree on the JSON schema."""
        real_runner = Path("vendor/lineformer_runner/runner.py").read_text()
        assert '"series"' in real_runner
        # keys the adapter reads:
        for key in ("label", "score", "points"):
            assert f'"{key}"' in real_runner
