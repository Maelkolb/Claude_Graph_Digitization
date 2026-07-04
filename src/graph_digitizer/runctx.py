"""RunContext: per-invocation state — run directory, manifest, logger, costs."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Any

import structlog

from .config import AppConfig
from .models import CostTotals, Provenance, RunManifest, StageRecord

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug(text: str) -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-")[:40] or "image"


class CostMeter:
    """Accumulates Claude token/cost usage across the run."""

    def __init__(self) -> None:
        self.totals = CostTotals()

    def add(self, prov: Provenance) -> None:
        self.totals.claude_calls += 1
        self.totals.input_tokens += prov.input_tokens or 0
        self.totals.output_tokens += prov.output_tokens or 0
        self.totals.cost_usd += prov.cost_usd or 0.0


class RunContext:
    """Everything a stage needs: directories, structured logger, manifest, meter.

    Layout of a run directory::

        runs/<UTCstamp>-<img-slug>/
          logs/run.jsonl
          artifacts/<stage>/<name>          # intermediate images + JSON
          output/                           # final deliverables (S9)
          manifest.json
    """

    def __init__(self, cfg: AppConfig, input_path: Path, run_dir: Path | None = None):
        self.cfg = cfg
        self.input_path = input_path
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}-{_slug(input_path.stem)}-{uuid.uuid4().hex[:6]}"
        self.run_dir = run_dir or (cfg.runs_dir / self.run_id)
        (self.run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "output").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "logs").mkdir(parents=True, exist_ok=True)

        self.log: structlog.stdlib.BoundLogger = structlog.get_logger("graph_digitizer")
        self.meter = CostMeter()
        self.manifest = RunManifest(
            run_id=self.run_id,
            started_at=datetime.now(timezone.utc),
            input_path=str(input_path),
            config_snapshot=json.loads(cfg.model_dump_json()),
        )
        structlog.contextvars.bind_contextvars(run_id=self.run_id)

    # -- manifest -----------------------------------------------------------

    def save_manifest(self) -> Path:
        self.manifest.totals = self.meter.totals
        path = self.run_dir / "manifest.json"
        path.write_text(self.manifest.model_dump_json(indent=2))
        return path

    def record_claude_call(self, prov: Provenance) -> None:
        self.manifest.claude_calls.append(prov)
        self.meter.add(prov)
        self.log.info(
            "claude_call_completed",
            agent=prov.tool,
            model=prov.model_id,
            input_tokens=prov.input_tokens,
            output_tokens=prov.output_tokens,
            cost_usd=prov.cost_usd,
            duration_s=round(prov.duration_s, 2),
        )

    # -- stage lifecycle ----------------------------------------------------

    @contextmanager
    def stage(self, name: str, panel_id: str | None = None) -> Iterator[StageRecord]:
        record = StageRecord(
            stage=name, panel_id=panel_id, started_at=datetime.now(timezone.utc)
        )
        self.manifest.stages.append(record)
        tokens = structlog.contextvars.bind_contextvars(stage=name, panel_id=panel_id)
        self.log.info("stage_started")
        t0 = monotonic()
        try:
            yield record
        except Exception as exc:
            record.status = "failed"
            record.duration_s = monotonic() - t0
            record.error = f"{type(exc).__name__}: {exc}"
            self.log.error("stage_failed", duration_s=round(record.duration_s, 2), exc_info=True)
            self.save_manifest()
            raise
        else:
            record.status = "completed"
            record.duration_s = monotonic() - t0
            self.log.info("stage_completed", duration_s=round(record.duration_s, 2))
            self.save_manifest()
        finally:
            structlog.contextvars.reset_contextvars(**tokens)

    # -- artifacts ----------------------------------------------------------

    def artifact_dir(self, stage: str) -> Path:
        d = self.run_dir / "artifacts" / stage
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_artifact(self, stage: str, name: str, data: bytes | str | Any) -> Path:
        """Persist an intermediate artifact (image bytes, text, or a pydantic model)."""
        path = self.artifact_dir(stage) / name
        if isinstance(data, bytes):
            path.write_bytes(data)
        elif isinstance(data, str):
            path.write_text(data)
        elif hasattr(data, "model_dump_json"):
            path.write_text(data.model_dump_json(indent=2))
        else:
            path.write_text(json.dumps(data, indent=2, default=str))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        for rec in reversed(self.manifest.stages):
            if rec.stage == stage and rec.status == "running":
                rec.artifacts.append(str(path.relative_to(self.run_dir)))
                break
        self.log.info("artifact_saved", path=str(path), sha256=digest, bytes=path.stat().st_size)
        return path
