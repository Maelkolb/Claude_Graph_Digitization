"""The common interface that makes all curve extractors comparable."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from ..models import AxesMetadata, SeriesCandidate

if TYPE_CHECKING:
    from ..runctx import RunContext


class ExtractorFailure(Exception):
    """An extractor ran but could not produce candidates (bad output, timeout...)."""


class CurveExtractor(ABC):
    """One way of turning a chart panel image into series candidates.

    Implementations must be side-effect free apart from artifact logging via
    ``ctx``; the pipeline treats them as interchangeable and cross-checks their
    outputs in the reconciliation stage.
    """

    name: str = "abstract"

    @abstractmethod
    def available(self) -> bool:
        """Cheap check whether this extractor can run in the current env."""

    def unavailable_reason(self) -> str:
        return "not installed"

    @abstractmethod
    async def extract(
        self,
        panel_png: Path,
        metadata: AxesMetadata | None,
        ctx: RunContext,
        hints: str | None = None,
    ) -> list[SeriesCandidate]:
        """Return series candidates in panel pixel space.

        ``hints`` carries QC-judge feedback on a retry; extractors that cannot
        use it (segmentation models) simply ignore it. Raise ExtractorFailure
        on unrecoverable problems; the pipeline logs it and continues with the
        remaining extractors.
        """
