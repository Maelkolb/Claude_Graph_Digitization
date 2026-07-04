"""Extractor registry: what can run in this environment, and what the user asked for."""

from __future__ import annotations

from ..config import AppConfig
from ..logging_setup import get_logger
from .base import CurveExtractor

log = get_logger(__name__)


def all_extractors(cfg: AppConfig) -> list[CurveExtractor]:
    """Every known extractor, regardless of availability (for doctor/reporting)."""
    from .claude_vision import ClaudeVisionExtractor
    from .deplot import DeplotExtractor
    from .lineformer import LineFormerExtractor

    return [
        LineFormerExtractor(cfg.lineformer),
        DeplotExtractor(cfg.deplot),
        ClaudeVisionExtractor(cfg),
    ]


def get_extractors(
    cfg: AppConfig, names: list[str] | None = None
) -> list[CurveExtractor]:
    """Available extractors, optionally filtered to a user-requested subset.

    The pipeline can always proceed: Claude vision has no local dependencies,
    so at least one extractor is returned unless the user filters it away.
    """
    selected: list[CurveExtractor] = []
    for ext in all_extractors(cfg):
        if names is not None and ext.name not in names:
            continue
        if ext.available():
            selected.append(ext)
        else:
            log.warning(
                "extractor_unavailable", extractor=ext.name, reason=ext.unavailable_reason()
            )
    if not selected:
        raise RuntimeError(
            "no curve extractors available"
            + (f" after filtering to {names}" if names else "")
        )
    return selected
