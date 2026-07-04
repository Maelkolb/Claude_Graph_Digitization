"""LineFormer adapter: subprocess into an isolated venv (heavy mmcv/torch stack).

LineFormer (ICDAR'23, https://github.com/TheJaeLal/LineFormer) pins Python 3.8 /
PyTorch 1.13 / mmcv-full, so it is never imported here. Instead we invoke a
small runner script with the dedicated interpreter built by
``make lineformer-env`` and parse its JSON output.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import LineFormerConfig
from ..logging_setup import get_logger
from ..models import AxesMetadata, PixelPoint, SeriesCandidate
from .base import CurveExtractor, ExtractorFailure

if TYPE_CHECKING:
    from ..runctx import RunContext

log = get_logger(__name__)


class LineFormerExtractor(CurveExtractor):
    name = "lineformer"

    def __init__(self, cfg: LineFormerConfig):
        self.cfg = cfg

    def available(self) -> bool:
        return (
            self.cfg.enabled
            and self.cfg.python.exists()
            and self.cfg.runner.exists()
            and self.cfg.weights.exists()
        )

    def unavailable_reason(self) -> str:
        if not self.cfg.enabled:
            return "disabled in config"
        if not self.cfg.python.exists():
            return f"interpreter {self.cfg.python} missing (run `make lineformer-env`)"
        if not self.cfg.runner.exists():
            return f"runner script {self.cfg.runner} missing"
        if not self.cfg.weights.exists():
            return f"weights {self.cfg.weights} missing (run `make lineformer-weights`)"
        return "unknown"

    async def extract(
        self,
        panel_png: Path,
        metadata: AxesMetadata | None,
        ctx: RunContext,
        hints: str | None = None,
    ) -> list[SeriesCandidate]:
        cmd = [
            str(self.cfg.python),
            str(self.cfg.runner),
            "--image", str(panel_png),
            "--config", str(self.cfg.config_file),
            "--weights", str(self.cfg.weights),
        ]
        log.debug("lineformer_invoking", cmd=cmd)
        try:
            proc = await asyncio.to_thread(
                subprocess.run, cmd, capture_output=True, text=True, timeout=self.cfg.timeout_s
            )
        except subprocess.TimeoutExpired as exc:
            raise ExtractorFailure(f"lineformer timed out after {self.cfg.timeout_s}s") from exc
        if proc.returncode != 0:
            raise ExtractorFailure(
                f"lineformer runner exited {proc.returncode}: {proc.stderr[-2000:]}"
            )
        try:
            payload = json.loads(proc.stdout)
            series = payload["series"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ExtractorFailure(f"lineformer produced unparseable output: {exc}") from exc

        candidates = []
        for line in series:
            points = [PixelPoint(x=float(p[0]), y=float(p[1])) for p in line.get("points", [])]
            if not points:
                continue
            candidates.append(
                SeriesCandidate(
                    extractor=self.name,
                    label_hint=line.get("label"),
                    points_px=points,
                    confidence=float(line.get("score", 0.5)),
                )
            )
        ctx.save_artifact(
            "extract", f"{panel_png.stem}_lineformer.json", {"series": len(candidates)}
        )
        log.info("lineformer_extracted", n_series=len(candidates))
        return candidates
