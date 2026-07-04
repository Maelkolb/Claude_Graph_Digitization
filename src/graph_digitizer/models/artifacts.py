"""Intermediate artifacts passed between pipeline stages.

Every model here is emitted by exactly one stage and consumed by later ones;
all of them are JSON-serialized into the run directory when the producing
stage exits, so a run can be audited or resumed artifact-by-artifact.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from .geometry import BBox, PixelPoint


class ScaleType(str, Enum):
    LINEAR = "linear"
    LOG = "log"
    UNKNOWN = "unknown"
    NONE = "none"  # axis exists but carries no numeric values (e.g. unlabeled engraving)


class CoordSpace(str, Enum):
    DATA = "data"  # calibrated into axis units
    NORMALIZED = "normalized"  # fractions of axis length in [0, 1]
    PIXEL = "pixel"  # raw panel pixels; last resort


class Tick(BaseModel):
    """One tick mark on an axis: pixel position along the axis + parsed value."""

    px: float
    value: float | None = None
    label_raw: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class Axis(BaseModel):
    orientation: Literal["x", "y"]
    side: Literal["left", "right", "bottom", "top"]
    ticks: list[Tick] = Field(default_factory=list)
    scale: ScaleType = ScaleType.UNKNOWN
    unit: str | None = None
    title: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)

    @property
    def has_values(self) -> bool:
        return any(t.value is not None for t in self.ticks)


class LegendEntry(BaseModel):
    label: str
    line_style: str | None = None  # e.g. "solid", "dashed", "dotted"
    color: str | None = None
    marker: str | None = None


class AxesMetadata(BaseModel):
    """Everything S3 knows about a panel's coordinate system and series naming."""

    axes: list[Axis] = Field(default_factory=list)
    plot_bbox: BBox
    legend: list[LegendEntry] = Field(default_factory=list)
    axis_values_present: bool = True
    notes: list[str] = Field(default_factory=list)

    def primary(self, orientation: Literal["x", "y"]) -> Axis | None:
        """The primary axis for an orientation (bottom for x, left for y, else first)."""
        cands = [a for a in self.axes if a.orientation == orientation]
        preferred = "bottom" if orientation == "x" else "left"
        for a in cands:
            if a.side == preferred:
                return a
        return cands[0] if cands else None


class Panel(BaseModel):
    """One chart panel found on the page; all later stages run per panel."""

    panel_id: str
    bbox: BBox
    chart_type: str = "unknown"  # line | scatter | scatter+curve | bar | diagram | ...
    caption: str | None = None


class PageAnalysis(BaseModel):
    """S2 output: what is on the page and where."""

    is_negative: bool = False
    rotation_deg: float = 0.0
    panels: list[Panel] = Field(default_factory=list)
    surrounding_text_summary: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class SeriesCandidate(BaseModel):
    """One series as proposed by a single extractor, in panel pixel space."""

    extractor: str  # "lineformer" | "deplot" | "claude_vision"
    label_hint: str | None = None
    points_px: list[PixelPoint] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class ReconciledSeries(BaseModel):
    """S5 output: one agreed-upon series after cross-checking extractors."""

    name: str
    points_px: list[PixelPoint] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    agreement_score: float = Field(ge=0.0, le=1.0, default=0.0)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class QCIssue(BaseModel):
    series: str | None = None
    description: str
    severity: Literal["minor", "major"] = "minor"


class QCReport(BaseModel):
    """S8 output: the judge's verdict on re-projected data vs the original scan."""

    per_series_scores: dict[str, float] = Field(default_factory=dict)
    overall_score: float = Field(ge=0.0, le=1.0, default=0.0)
    issues: list[QCIssue] = Field(default_factory=list)
    retried: bool = False
    verdict: str = ""
