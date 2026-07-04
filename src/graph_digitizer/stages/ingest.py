"""S0 — ingest: load the scan, fingerprint it, initialize the manifest."""

from __future__ import annotations

import hashlib

from PIL import Image

from ..logging_setup import get_logger
from ..models import ImageInfo
from ..runctx import RunContext

log = get_logger(__name__)


def run(ctx: RunContext) -> ImageInfo:
    with ctx.stage("ingest"):
        raw = ctx.input_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(ctx.input_path) as im:
            info = ImageInfo(
                path=str(ctx.input_path),
                sha256=sha,
                width=im.width,
                height=im.height,
                format=im.format or "",
            )
        ctx.manifest.input_sha256 = sha
        ctx.save_artifact("ingest", "image_info.json", info)
        log.info(
            "image_ingested",
            width=info.width,
            height=info.height,
            format=info.format,
            sha256=sha[:16],
        )
        return info
