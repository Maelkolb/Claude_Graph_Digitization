"""S1 — preprocess: normalize the scan into a clean working image.

Order matters: negative inversion first (deskew and thresholds assume dark ink
on light paper), then deskew off the straightened grid, then denoising and
contrast for aged paper, and finally binarization variants for downstream
tools to choose from. Every intermediate is saved as an artifact.
"""

from __future__ import annotations

from pathlib import Path

import cv2
from pydantic import BaseModel

from ..cv import binarize, deskew, negative
from ..cv.overlay import load_gray, save_png
from ..logging_setup import get_logger
from ..runctx import RunContext

log = get_logger(__name__)


class PreprocessResult(BaseModel):
    """Paths (relative to run dir) + decisions made during preprocessing."""

    working_image: Path  # the cleaned grayscale image all later stages use
    original_gray: Path
    binarized: dict[str, Path]
    is_negative: bool
    negative_evidence: dict[str, float]
    rotation_applied_deg: float
    content_bbox: tuple[int, int, int, int] | None = None  # dark border removed


def run(ctx: RunContext) -> PreprocessResult:
    cfg = ctx.cfg.preprocess
    with ctx.stage("preprocess"):
        gray = load_gray(ctx.input_path)
        gray_path = save_png(gray, ctx.artifact_dir("preprocess") / "00_gray.png")

        # Dark scan/film borders first: they make positive pages look like
        # negatives. Crop the frame, THEN judge polarity on the content alone.
        content_bbox = negative.find_content_bbox(gray)
        if content_bbox is not None:
            x0, y0, x1, y1 = content_bbox
            gray = gray[y0:y1, x0:x1]
            save_png(gray, ctx.artifact_dir("preprocess") / "01_border_cropped.png")
            log.info("border_cropped", bbox=content_bbox)

        is_negative, evidence = negative.looks_negative(gray)
        log.info("negative_check", is_negative=is_negative, **{
            k: round(v, 1) for k, v in evidence.items()
        })
        if is_negative:
            gray = negative.invert(gray)
            save_png(gray, ctx.artifact_dir("preprocess") / "01_inverted.png")

        rotation = 0.0
        if cfg.deskew:
            rotation = deskew.estimate_skew_deg(gray, cfg.max_deskew_deg)
            if abs(rotation) >= 0.1:
                gray = deskew.rotate(gray, rotation)
                save_png(gray, ctx.artifact_dir("preprocess") / "02_deskewed.png")
            log.info("deskew", rotation_deg=round(rotation, 2))

        if cfg.denoise:
            gray = cv2.medianBlur(gray, 3)
            gray = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7)
            save_png(gray, ctx.artifact_dir("preprocess") / "03_denoised.png")

        if cfg.clahe:
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

        working_path = save_png(gray, ctx.artifact_dir("preprocess") / "04_working.png")

        binarized_paths: dict[str, Path] = {}
        for name, img in binarize.all_variants(gray).items():
            binarized_paths[name] = save_png(
                img, ctx.artifact_dir("preprocess") / f"05_binary_{name}.png"
            )

        result = PreprocessResult(
            working_image=working_path,
            original_gray=gray_path,
            binarized=binarized_paths,
            is_negative=is_negative,
            negative_evidence=evidence,
            rotation_applied_deg=rotation,
            content_bbox=content_bbox,
        )
        ctx.save_artifact("preprocess", "preprocess_result.json", result)
        return result
