"""Run manifest: the audit trail of a single pipeline invocation."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from .results import Provenance


class StageRecord(BaseModel):
    stage: str
    panel_id: str | None = None
    status: Literal["running", "completed", "failed", "skipped"] = "running"
    started_at: datetime
    duration_s: float = 0.0
    artifacts: list[str] = Field(default_factory=list)
    error: str | None = None


class CostTotals(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    claude_calls: int = 0


class RunManifest(BaseModel):
    run_id: str
    started_at: datetime
    input_path: str = ""
    input_sha256: str = ""
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    extractors_available: dict[str, bool] = Field(default_factory=dict)
    stages: list[StageRecord] = Field(default_factory=list)
    claude_calls: list[Provenance] = Field(default_factory=list)
    totals: CostTotals = Field(default_factory=CostTotals)
    notes: list[str] = Field(default_factory=list)
