"""DePlot adapter: Google's Pix2Struct chart-to-table transformer, in-process.

DePlot (https://huggingface.co/google/deplot) emits a linearized markdown-ish
data table for a chart image — a fundamentally different output modality than
LineFormer's pixel masks, which is exactly why the reconciler wants both.
Installed via the optional ``[deplot]`` extra; degrades to unavailable if the
transformers stack is missing.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import DeplotConfig
from ..logging_setup import get_logger
from ..models import AxesMetadata, PixelPoint, SeriesCandidate
from .base import CurveExtractor, ExtractorFailure

if TYPE_CHECKING:
    from ..runctx import RunContext

log = get_logger(__name__)

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def parse_deplot_table(text: str) -> dict[str, list[tuple[float, float]]]:
    """Parse DePlot's linearized table into ``{series_name: [(x, y), ...]}``.

    DePlot emits rows separated by ``<0x0A>`` (or newlines), cells separated by
    ``|``. The first row is typically a header: ``x_label | series1 | series2``.
    Non-numeric x cells (years, categories) are parsed as their numeric content
    when possible, else enumerated by row index.
    """
    text = text.replace("<0x0A>", "\n")
    rows = [
        [c.strip() for c in line.split("|")]
        for line in text.splitlines()
        if "|" in line
    ]
    # Drop title rows like "TITLE | Smallpox in London"
    rows = [r for r in rows if r and r[0].upper() != "TITLE"]
    if len(rows) < 2:
        return {}

    header, data_rows = rows[0], rows[1:]
    n_cols = len(header)
    series_names = [h or f"series_{i}" for i, h in enumerate(header[1:], start=1)]
    result: dict[str, list[tuple[float, float]]] = {name: [] for name in series_names}

    def to_float(cell: str) -> float | None:
        m = _NUM_RE.search(cell.replace(",", ""))
        return float(m.group()) if m else None

    for idx, row in enumerate(data_rows):
        if len(row) < 2:
            continue
        x = to_float(row[0])
        if x is None:
            x = float(idx)
        for name, cell in zip(series_names, row[1:n_cols], strict=False):
            y = to_float(cell)
            if y is not None:
                result[name].append((x, y))
    return {k: v for k, v in result.items() if v}


class DeplotExtractor(CurveExtractor):
    name = "deplot"

    def __init__(self, cfg: DeplotConfig):
        self.cfg = cfg
        self._model: Any = None
        self._processor: Any = None

    def available(self) -> bool:
        if not self.cfg.enabled:
            return False
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    def unavailable_reason(self) -> str:
        if not self.cfg.enabled:
            return "disabled in config"
        return 'transformers/torch not installed (pip install "graph-digitizer[deplot]")'

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor

        log.info("deplot_loading", model=self.cfg.model_name)
        self._processor = Pix2StructProcessor.from_pretrained(self.cfg.model_name)
        self._model = Pix2StructForConditionalGeneration.from_pretrained(self.cfg.model_name)

    def _infer(self, panel_png: Path) -> str:
        from PIL import Image

        self._load()
        image = Image.open(panel_png).convert("RGB")
        inputs = self._processor(
            images=image,
            text="Generate underlying data table of the figure below:",
            return_tensors="pt",
        )
        out = self._model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens)
        return self._processor.decode(out[0], skip_special_tokens=True)

    async def extract(
        self,
        panel_png: Path,
        metadata: AxesMetadata | None,
        ctx: RunContext,
        hints: str | None = None,
    ) -> list[SeriesCandidate]:
        try:
            table_text = await asyncio.to_thread(self._infer, panel_png)
        except Exception as exc:  # model/load/inference errors are all terminal here
            raise ExtractorFailure(f"deplot inference failed: {exc}") from exc

        ctx.save_artifact("extract", f"{panel_png.stem}_deplot_table.txt", table_text)
        table = parse_deplot_table(table_text)
        if not table:
            raise ExtractorFailure("deplot output contained no parseable data table")

        # DePlot answers in *data* coordinates. To make its candidates comparable
        # with pixel-space extractors we map them back to pixels using the axis
        # calibration (inverse transform) when tick metadata exists.
        from ..stages.calibrate import AxisCalibrator

        candidates: list[SeriesCandidate] = []
        calibrator = AxisCalibrator.from_metadata(metadata) if metadata else None
        for name, points in table.items():
            if calibrator is not None and calibrator.is_calibrated:
                points_px = [
                    PixelPoint(x=px, y=py)
                    for px, py in (calibrator.data_to_px(x, y) for x, y in points)
                    if px is not None and py is not None
                ]
            else:
                # No calibration available: keep data values as pseudo-pixels and
                # let the reconciler compare shapes in normalized space.
                points_px = [PixelPoint(x=x, y=y) for x, y in points]
            if points_px:
                candidates.append(
                    SeriesCandidate(
                        extractor=self.name,
                        label_hint=name,
                        points_px=points_px,
                        confidence=0.5,
                    )
                )
        log.info("deplot_extracted", n_series=len(candidates))
        return candidates
