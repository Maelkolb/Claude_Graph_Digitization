"""Claude-vision extractor: the `curve-tracer` subagent traces series visually.

Always available (needs only the Agent SDK + API key), so the pipeline is never
left without an extractor. This is also the only extractor that can handle the
corpus' hardest cases — engravings without numeric axes, handwritten charts —
because it reasons about the figure instead of segmenting pixels.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import AppConfig
from ..logging_setup import get_logger
from ..models import AxesMetadata, SeriesCandidate
from .base import CurveExtractor

if TYPE_CHECKING:
    from ..runctx import RunContext

log = get_logger(__name__)


class ClaudeVisionExtractor(CurveExtractor):
    name = "claude_vision"

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    def available(self) -> bool:
        # Direct API key, OAuth token, or a host-managed Claude Code environment
        # (the Agent SDK spawns the claude CLI, which then carries the auth).
        return any(
            os.environ.get(var)
            for var in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDECODE")
        )

    def unavailable_reason(self) -> str:
        return "no Claude credentials (ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN)"

    async def extract(
        self,
        panel_png: Path,
        metadata: AxesMetadata | None,
        ctx: RunContext,
        hints: str | None = None,
    ) -> list[SeriesCandidate]:
        from ..agents.definitions import CurveTraceResult
        from ..agents.runner import run_agent

        meta_block = (
            metadata.model_dump_json(indent=2) if metadata is not None else "unavailable"
        )
        prompt = (
            f"Trace every data series in the chart panel image at: {panel_png}\n\n"
            f"Known axis/legend metadata for this panel (JSON):\n{meta_block}\n\n"
            "Read the image, use the grid_overlay and crop tools to work precisely, "
            "and emit one SeriesCandidate per distinct data series with extractor="
            '"claude_vision". Coordinates must be pixels of THIS panel image.'
        )
        if hints:
            prompt += (
                "\n\nA previous extraction attempt was judged unfaithful. "
                f"Address these specific problems:\n{hints}"
            )
        result, _prov = await run_agent(
            "curve-tracer", prompt, CurveTraceResult, ctx, stage="extract"
        )
        for cand in result.series:
            cand.extractor = self.name
        log.info("claude_vision_extracted", n_series=len(result.series))
        return result.series
