"""Final output contracts: what a digitization run delivers to the user."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .artifacts import AxesMetadata, CoordSpace, Panel, QCReport


class Provenance(BaseModel):
    """Where a piece of extracted data came from, and what it cost to produce."""

    stage: str
    tool: str
    model_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    duration_s: float = 0.0


class ImageInfo(BaseModel):
    path: str
    sha256: str
    width: int
    height: int
    format: str = ""


class Series(BaseModel):
    """One digitized data series in its final coordinate space."""

    name: str
    unit_x: str | None = None
    unit_y: str | None = None
    coord_space: CoordSpace
    points: list[tuple[float, float]] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    smoothing_applied: bool = False
    provenance: list[Provenance] = Field(default_factory=list)


class PanelResult(BaseModel):
    panel: Panel
    metadata: AxesMetadata
    series: list[Series] = Field(default_factory=list)
    qc: QCReport | None = None
    limitations: list[str] = Field(default_factory=list)


class DigitizationResult(BaseModel):
    schema_version: str = "1.0"
    run_id: str
    source_image: ImageInfo
    panels: list[PanelResult] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    limitations: list[str] = Field(default_factory=list)
