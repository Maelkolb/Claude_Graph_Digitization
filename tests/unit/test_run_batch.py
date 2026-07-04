"""run_batch(): summary rows and failure isolation."""

from pathlib import Path

from graph_digitizer.models import (
    AxesMetadata,
    BBox,
    DigitizationResult,
    ImageInfo,
    Panel,
    PanelResult,
    QCReport,
)
from graph_digitizer.orchestrator import run_batch


class FakePipeline:
    async def run(self, image: Path, stop_after=None):
        if "bad" in image.name:
            raise RuntimeError("scanner on fire")
        return DigitizationResult(
            run_id="r",
            source_image=ImageInfo(path=str(image), sha256="0", width=1, height=1),
            panels=[
                PanelResult(
                    panel=Panel(panel_id="p1", bbox=BBox(x0=0, y0=0, x1=1, y1=1)),
                    metadata=AxesMetadata(plot_bbox=BBox(x0=0, y0=0, x1=1, y1=1)),
                    qc=QCReport(overall_score=0.8),
                )
            ],
            total_cost_usd=1.25,
        )


async def test_batch_rows_and_failure_isolation():
    rows = await run_batch(FakePipeline(), [Path("a.png"), Path("bad.png"), Path("c.png")])
    assert [r["status"] for r in rows] == ["ok", "FAILED: RuntimeError", "ok"]
    assert rows[0]["panels"] == 1
    assert rows[0]["qc"] == "0.80"
    assert rows[0]["cost"] == "1.2500"
    assert rows[1]["qc"] == "-"
