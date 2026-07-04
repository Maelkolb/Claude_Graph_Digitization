"""The in-process MCP server exposed to every subagent (tools ``mcp__gd__*``).

Each ``run_agent`` call builds a fresh server closing over the RunContext and
an output sink: ``emit_result`` validates the agent's payload against the
stage's pydantic model and stores it; validation errors are returned as tool
errors so the agent can correct itself within the same conversation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool
from pydantic import BaseModel, ValidationError

from ..cv.overlay import draw_pixel_grid, load_gray, save_png
from ..logging_setup import get_logger
from ..models import BBox
from ..runctx import RunContext

log = get_logger(__name__)


def _text(msg: str, is_error: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"content": [{"type": "text", "text": msg}]}
    if is_error:
        out["is_error"] = True
    return out


def make_emit_handler(
    output_model: type[BaseModel], sink: dict[str, Any]
) -> Any:
    """The emit_result handler, exposed for direct testing.

    Validates the agent's payload against the stage's output model; a
    validation error is returned as a tool error so the agent self-corrects
    within the same conversation.
    """

    async def emit_result_handler(args: dict[str, Any]) -> dict[str, Any]:
        try:
            sink["result"] = output_model.model_validate(args)
        except ValidationError as exc:
            log.warning("emit_validation_failed", errors=exc.error_count())
            return _text(
                "VALIDATION ERROR — the payload does not match the required schema. "
                f"Fix the fields below and call emit_result again:\n{exc}",
                is_error=True,
            )
        log.debug("emit_accepted", model=output_model.__name__)
        return _text("Result accepted. You are done; end your turn now.")

    return emit_result_handler


_REGION_SCHEMA = {
    "type": "object",
    "properties": {
        "image_path": {"type": "string", "description": "Path of the image to operate on"},
        "x0": {"type": "integer"},
        "y0": {"type": "integer"},
        "x1": {"type": "integer"},
        "y1": {"type": "integer"},
    },
    "required": ["image_path", "x0", "y0", "x1", "y1"],
}


def build_tool_server(
    ctx: RunContext,
    output_model: type[BaseModel],
    sink: dict[str, Any],
    stage: str,
) -> Any:
    """Create the ``gd`` MCP server for one subagent invocation."""
    tool_dir = ctx.artifact_dir(stage) / "tool_calls"
    tool_dir.mkdir(exist_ok=True)
    counter = {"n": 0}

    def _next_name(prefix: str) -> Path:
        counter["n"] += 1
        return tool_dir / f"{counter['n']:03d}_{prefix}.png"

    @tool(
        "crop",
        "Crop a rectangular region out of an image and save it as a new PNG. "
        "Returns the path of the crop; view it with the Read tool.",
        _REGION_SCHEMA,
    )
    async def crop_tool(args: dict[str, Any]) -> dict[str, Any]:
        try:
            image = load_gray(Path(args["image_path"]))
            h, w = image.shape[:2]
            box = BBox(
                x0=int(args["x0"]), y0=int(args["y0"]), x1=int(args["x1"]), y1=int(args["y1"])
            ).clamp(w, h)
            out = save_png(image[box.y0 : box.y1, box.x0 : box.x1], _next_name("crop"))
            log.debug("tool_crop", box=box.model_dump(), out=str(out))
            return _text(
                f"Cropped ({box.x0},{box.y0})-({box.x1},{box.y1}) of {w}x{h} image -> {out}"
            )
        except Exception as exc:
            return _text(f"crop failed: {exc}", is_error=True)

    @tool(
        "grid_overlay",
        "Render a copy of an image with a labeled pixel-coordinate grid drawn on top, "
        "so exact pixel positions can be read visually. Optionally restrict to a region "
        "(x0,y0,x1,y1). Returns the path of the overlay PNG; view it with Read.",
        {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "step": {"type": "integer", "description": "Grid spacing in px (default auto)"},
                "x0": {"type": "integer"},
                "y0": {"type": "integer"},
                "x1": {"type": "integer"},
                "y1": {"type": "integer"},
            },
            "required": ["image_path"],
        },
    )
    async def grid_overlay_tool(args: dict[str, Any]) -> dict[str, Any]:
        try:
            image = load_gray(Path(args["image_path"]))
            h, w = image.shape[:2]
            region_note = ""
            if all(k in args and args[k] is not None for k in ("x0", "y0", "x1", "y1")):
                box = BBox(
                    x0=int(args["x0"]), y0=int(args["y0"]), x1=int(args["x1"]), y1=int(args["y1"])
                ).clamp(w, h)
                image = image[box.y0 : box.y1, box.x0 : box.x1]
                region_note = (
                    f" Grid labels are LOCAL to the region; add offset ({box.x0},{box.y0}) "
                    "to convert back to full-image pixels."
                )
            overlay = draw_pixel_grid(image, step=args.get("step"))
            out = save_png(overlay, _next_name("grid"))
            log.debug("tool_grid_overlay", out=str(out))
            return _text(f"Grid overlay written -> {out}.{region_note}")
        except Exception as exc:
            return _text(f"grid_overlay failed: {exc}", is_error=True)

    @tool(
        "ocr_region",
        "Run machine OCR on a region of an image. Returns recognized text snippets with "
        "their pixel boxes and confidences. OCR is a HINT — it is weak on handwriting; "
        "trust your own reading of the image when they disagree.",
        _REGION_SCHEMA,
    )
    async def ocr_region_tool(args: dict[str, Any]) -> dict[str, Any]:
        try:
            from .ocr import ocr_region

            results = ocr_region(
                Path(args["image_path"]),
                BBox(
                    x0=int(args["x0"]), y0=int(args["y0"]), x1=int(args["x1"]), y1=int(args["y1"])
                ),
            )
            if not results:
                return _text("OCR found no text in the region.")
            lines = [
                f"  '{r['text']}' at ({r['x0']},{r['y0']})-({r['x1']},{r['y1']}) conf={r['conf']:.2f}"
                for r in results
            ]
            log.debug("tool_ocr_region", n=len(results))
            return _text("OCR results (full-image pixel coords):\n" + "\n".join(lines))
        except Exception as exc:
            return _text(f"ocr_region failed: {exc}", is_error=True)

    emit_handler = make_emit_handler(output_model, sink)

    @tool(
        "emit_result",
        "Emit your final structured result. Call this exactly once, when your analysis is "
        "complete. The payload is validated; on validation errors, fix the payload and call "
        "again.",
        output_model.model_json_schema(),
    )
    async def emit_result_tool(args: dict[str, Any]) -> dict[str, Any]:
        return await emit_handler(args)

    return create_sdk_mcp_server(
        name="gd",
        version="1.0.0",
        tools=[crop_tool, grid_overlay_tool, ocr_region_tool, emit_result_tool],
    )
