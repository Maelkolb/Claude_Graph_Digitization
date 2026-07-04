"""Subagent definitions: system prompt, allowed tools, and output contract.

Each pipeline subagent is a bounded ``query()`` call with its own system
prompt (loaded from ``prompts/*.md``), a restricted tool list, and a pydantic
output model enforced through the ``mcp__gd__emit_result`` tool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from ..models import (
    AxesMetadata,
    PageAnalysis,
    QCReport,
    ReconciledSeries,
    SeriesCandidate,
)

_PROMPTS_DIR = Path(__file__).parent / "prompts"

# The emit tool must be callable by every agent; Read lets them view images.
_BASE_TOOLS = ["Read", "mcp__gd__emit_result"]


class CurveTraceResult(BaseModel):
    """Wrapper so the curve-tracer emits a single schema-checked object."""

    series: list[SeriesCandidate] = Field(default_factory=list)


class ReconcileResult(BaseModel):
    series: list[ReconciledSeries] = Field(default_factory=list)


@dataclass(frozen=True)
class SubagentSpec:
    name: str
    description: str
    prompt_file: str
    output_model: type[BaseModel]
    extra_tools: list[str] = field(default_factory=list)

    @property
    def tools(self) -> list[str]:
        return [*_BASE_TOOLS, *self.extra_tools]

    def system_prompt(self) -> str:
        return (_PROMPTS_DIR / self.prompt_file).read_text()


SUBAGENTS: dict[str, SubagentSpec] = {
    spec.name: spec
    for spec in [
        SubagentSpec(
            name="page-analyst",
            description="Classifies page layout: negative, rotation, chart panels, body text",
            prompt_file="page_analyst.md",
            output_model=PageAnalysis,
            extra_tools=["mcp__gd__crop"],
        ),
        SubagentSpec(
            name="axis-analyst",
            description="Extracts axes, ticks, scale type, units, and legend from one panel",
            prompt_file="axis_analyst.md",
            output_model=AxesMetadata,
            extra_tools=["mcp__gd__crop", "mcp__gd__grid_overlay", "mcp__gd__ocr_region"],
        ),
        SubagentSpec(
            name="curve-tracer",
            description="Traces every data series of one panel into pixel coordinates",
            prompt_file="curve_tracer.md",
            output_model=CurveTraceResult,
            extra_tools=["mcp__gd__crop", "mcp__gd__grid_overlay"],
        ),
        SubagentSpec(
            name="reconciler",
            description="Merges series proposals from independent extractors",
            prompt_file="reconciler.md",
            output_model=ReconcileResult,
            extra_tools=["mcp__gd__crop"],
        ),
        SubagentSpec(
            name="qc-judge",
            description="Scores re-projected data against the original scan",
            prompt_file="qc_judge.md",
            output_model=QCReport,
            extra_tools=["mcp__gd__crop"],
        ),
    ]
}
