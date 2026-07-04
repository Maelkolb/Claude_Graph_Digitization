"""DePlot adapter contract: table parsing, pixel mapping, failure paths."""

from pathlib import Path

import pytest

from graph_digitizer.config import AppConfig, DeplotConfig
from graph_digitizer.extractors.base import ExtractorFailure
from graph_digitizer.extractors.deplot import DeplotExtractor, parse_deplot_table
from graph_digitizer.models import AxesMetadata, Axis, BBox, ScaleType, Tick
from graph_digitizer.runctx import RunContext


class TestParseDeplotTable:
    def test_two_series_table(self):
        text = (
            "TITLE | Prosecutions <0x0A> year | 14-18 | under 14 <0x0A> "
            "1913 | 275 | 80 <0x0A> 1914 | 270 | 60 <0x0A> 1918 | 600 | 110"
        )
        table = parse_deplot_table(text)
        assert set(table) == {"14-18", "under 14"}
        assert table["14-18"] == [(1913.0, 275.0), (1914.0, 270.0), (1918.0, 600.0)]

    def test_categorical_x_falls_back_to_index(self):
        text = "cat | value <0x0A> alpha | 3 <0x0A> beta | 5"
        table = parse_deplot_table(text)
        assert table["value"] == [(0.0, 3.0), (1.0, 5.0)]

    def test_thousands_separators(self):
        text = "x | y <0x0A> 1,000 | 2,500.5"
        assert parse_deplot_table(text)["y"] == [(1000.0, 2500.5)]

    def test_garbage_returns_empty(self):
        assert parse_deplot_table("no table here at all") == {}
        assert parse_deplot_table("only | header | row") == {}


def make_meta() -> AxesMetadata:
    return AxesMetadata(
        plot_bbox=BBox(x0=0, y0=0, x1=400, y1=300),
        axes=[
            Axis(
                orientation="x",
                side="bottom",
                scale=ScaleType.LINEAR,
                ticks=[Tick(px=0.0, value=1910.0), Tick(px=400.0, value=1920.0)],
            ),
            Axis(
                orientation="y",
                side="left",
                scale=ScaleType.LINEAR,
                ticks=[Tick(px=300.0, value=0.0), Tick(px=0.0, value=600.0)],
            ),
        ],
    )


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    cfg = AppConfig(runs_dir=tmp_path / "runs")
    return RunContext(cfg, Path("samples/TestGraph3.png"))


@pytest.fixture
def panel_png(tmp_path: Path) -> Path:
    import numpy as np

    from graph_digitizer.cv.overlay import save_png

    return save_png(np.full((300, 400), 220, np.uint8), tmp_path / "panel.png")


class TestDeplotExtractor:
    async def test_candidates_mapped_to_pixel_space(self, ctx, panel_png, monkeypatch):
        ext = DeplotExtractor(DeplotConfig())
        monkeypatch.setattr(
            ext, "_infer", lambda p: "year | cases <0x0A> 1910 | 0 <0x0A> 1920 | 600"
        )
        cands = await ext.extract(panel_png, make_meta(), ctx)
        assert len(cands) == 1
        cand = cands[0]
        assert cand.extractor == "deplot"
        assert cand.label_hint == "cases"
        # (1910, 0) -> px (0, 300); (1920, 600) -> px (400, 0)
        assert cand.points_px[0].x == pytest.approx(0.0, abs=1e-6)
        assert cand.points_px[0].y == pytest.approx(300.0, abs=1e-6)
        assert cand.points_px[1].x == pytest.approx(400.0, abs=1e-6)
        assert cand.points_px[1].y == pytest.approx(0.0, abs=1e-6)

    async def test_no_metadata_keeps_data_space(self, ctx, panel_png, monkeypatch):
        ext = DeplotExtractor(DeplotConfig())
        monkeypatch.setattr(ext, "_infer", lambda p: "x | y <0x0A> 1 | 5 <0x0A> 2 | 6")
        cands = await ext.extract(panel_png, None, ctx)
        assert cands[0].points_px[0].x == 1.0 and cands[0].points_px[0].y == 5.0

    async def test_unparseable_output_raises_extractor_failure(
        self, ctx, panel_png, monkeypatch
    ):
        ext = DeplotExtractor(DeplotConfig())
        monkeypatch.setattr(ext, "_infer", lambda p: "the chart shows things")
        with pytest.raises(ExtractorFailure):
            await ext.extract(panel_png, make_meta(), ctx)

    async def test_inference_crash_raises_extractor_failure(
        self, ctx, panel_png, monkeypatch
    ):
        ext = DeplotExtractor(DeplotConfig())

        def boom(p):
            raise RuntimeError("cuda exploded")

        monkeypatch.setattr(ext, "_infer", boom)
        with pytest.raises(ExtractorFailure):
            await ext.extract(panel_png, make_meta(), ctx)

    def test_unavailable_without_transformers(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def no_torch(name, *a, **kw):
            if name in ("torch", "transformers"):
                raise ImportError(name)
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", no_torch)
        ext = DeplotExtractor(DeplotConfig())
        assert ext.available() is False
        assert "graph-digitizer[deplot]" in ext.unavailable_reason()

    def test_disabled_in_config(self):
        ext = DeplotExtractor(DeplotConfig(enabled=False))
        assert ext.available() is False
        assert ext.unavailable_reason() == "disabled in config"
