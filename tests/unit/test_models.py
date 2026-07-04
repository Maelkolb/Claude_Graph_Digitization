"""Contract sanity: models validate, serialize, and round-trip."""

import pytest
from pydantic import ValidationError

from graph_digitizer.models import (
    AxesMetadata,
    Axis,
    BBox,
    CoordSpace,
    DigitizationResult,
    ImageInfo,
    PageAnalysis,
    Panel,
    PixelPoint,
    ScaleType,
    Series,
    SeriesCandidate,
    Tick,
)


def test_bbox_rejects_degenerate():
    with pytest.raises(ValidationError):
        BBox(x0=10, y0=10, x1=10, y1=20)


def test_bbox_dimensions_and_clamp():
    box = BBox(x0=-5, y0=0, x1=100, y1=50).clamp(80, 40)
    assert (box.x0, box.x1, box.y1) == (0, 80, 40)
    assert box.width == 80 and box.height == 40


def test_axis_has_values():
    no_vals = Axis(orientation="x", side="bottom", ticks=[Tick(px=10.0, label_raw="?")])
    with_vals = Axis(orientation="y", side="left", ticks=[Tick(px=5.0, value=100.0)])
    assert not no_vals.has_values
    assert with_vals.has_values


def test_axes_metadata_primary_prefers_bottom_and_left():
    meta = AxesMetadata(
        plot_bbox=BBox(x0=0, y0=0, x1=100, y1=100),
        axes=[
            Axis(orientation="y", side="right"),
            Axis(orientation="y", side="left"),
            Axis(orientation="x", side="bottom"),
        ],
    )
    x_axis = meta.primary("x")
    y_axis = meta.primary("y")
    assert x_axis is not None and x_axis.side == "bottom"
    assert y_axis is not None and y_axis.side == "left"
    assert meta.primary("x") != meta.primary("y")


def test_result_round_trip():
    result = DigitizationResult(
        run_id="r1",
        source_image=ImageInfo(path="a.png", sha256="ff", width=10, height=10),
        panels=[
            {
                "panel": Panel(panel_id="p0", bbox=BBox(x0=0, y0=0, x1=10, y1=10)),
                "metadata": AxesMetadata(
                    plot_bbox=BBox(x0=0, y0=0, x1=10, y1=10), axis_values_present=False
                ),
                "series": [
                    Series(
                        name="A",
                        coord_space=CoordSpace.NORMALIZED,
                        points=[(0.0, 0.5), (1.0, 0.7)],
                    )
                ],
                "limitations": ["No numeric ticks; coords are axis fractions."],
            }
        ],
    )
    restored = DigitizationResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.panels[0].series[0].coord_space is CoordSpace.NORMALIZED


def test_series_candidate_defaults():
    cand = SeriesCandidate(extractor="lineformer", points_px=[PixelPoint(x=1, y=2)])
    assert cand.confidence == 0.5 and cand.label_hint is None


def test_page_analysis_confidence_bounds():
    with pytest.raises(ValidationError):
        PageAnalysis(confidence=1.5)


def test_scale_type_serializes_as_string():
    axis = Axis(orientation="y", side="left", scale=ScaleType.LOG)
    assert '"log"' in axis.model_dump_json()
