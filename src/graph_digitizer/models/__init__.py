"""Pydantic data contracts for every stage boundary in the pipeline."""

from .artifacts import (
    AxesMetadata,
    Axis,
    CoordSpace,
    LegendEntry,
    PageAnalysis,
    Panel,
    QCIssue,
    QCReport,
    ReconciledSeries,
    ScaleType,
    SeriesCandidate,
    Tick,
)
from .geometry import BBox, PixelPoint
from .manifest import CostTotals, RunManifest, StageRecord
from .results import DigitizationResult, ImageInfo, PanelResult, Provenance, Series

__all__ = [
    "AxesMetadata",
    "Axis",
    "BBox",
    "CoordSpace",
    "CostTotals",
    "DigitizationResult",
    "ImageInfo",
    "LegendEntry",
    "PageAnalysis",
    "Panel",
    "PanelResult",
    "PixelPoint",
    "Provenance",
    "QCIssue",
    "QCReport",
    "ReconciledSeries",
    "RunManifest",
    "ScaleType",
    "Series",
    "SeriesCandidate",
    "StageRecord",
    "Tick",
]
