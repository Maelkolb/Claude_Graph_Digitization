"""graphdig — command-line interface for the digitization pipeline."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import typer

from . import __version__
from .config import AppConfig, load_config
from .logging_setup import get_logger, setup_logging

app = typer.Typer(
    name="graphdig",
    help="Digitize scans of graphs, diagrams, and handwritten measurements.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

log = get_logger(__name__)

STAGES = [
    "ingest",
    "preprocess",
    "detect",
    "metadata",
    "extract",
    "reconcile",
    "calibrate",
    "postprocess",
    "qc",
    "assemble",
]


def _load(config_path: Path | None) -> AppConfig:
    return load_config(config_path)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def digitize(
    image: Path = typer.Argument(..., exists=True, dir_okay=False, help="Scan to digitize"),
    out: Path | None = typer.Option(None, "--out", help="Runs directory (default: runs/)"),
    config_path: Path | None = typer.Option(None, "--config", help="YAML config file"),
    extractors: str | None = typer.Option(
        None, "--extractors", help="Comma-separated subset: lineformer,deplot,claude_vision"
    ),
    stop_after: str | None = typer.Option(
        None, "--stop-after", help=f"Stop after a stage: {', '.join(STAGES)}"
    ),
) -> None:
    """Digitize a single scanned image into JSON + CSV series data."""
    if stop_after is not None and stop_after not in STAGES:
        raise typer.BadParameter(f"unknown stage {stop_after!r}; expected one of {STAGES}")
    cfg = _load(config_path)
    if out is not None:
        cfg.runs_dir = out

    from .orchestrator import Pipeline

    wanted = extractors.split(",") if extractors else None
    pipeline = Pipeline(cfg, extractor_names=wanted)
    result = asyncio.run(pipeline.run(image, stop_after=stop_after))
    if result is not None:
        typer.echo(
            f"run {result.run_id}: {len(result.panels)} panel(s), "
            f"{sum(len(p.series) for p in result.panels)} series, "
            f"${result.total_cost_usd:.4f}"
        )


@app.command()
def batch(
    directory: Path = typer.Argument(..., exists=True, file_okay=False),
    out: Path | None = typer.Option(None, "--out"),
    config_path: Path | None = typer.Option(None, "--config"),
    pattern: str = typer.Option("*.png,*.jpg,*.jpeg", "--pattern", help="Comma-separated globs"),
) -> None:
    """Digitize every scan in a directory; print a summary table."""
    cfg = _load(config_path)
    if out is not None:
        cfg.runs_dir = out

    from .orchestrator import Pipeline, run_batch

    images: list[Path] = []
    for glob in pattern.split(","):
        images.extend(sorted(directory.glob(glob.strip())))
    if not images:
        typer.echo("no images matched")
        raise typer.Exit(1)

    rows = asyncio.run(run_batch(Pipeline(cfg), images))
    header = f"{'image':<32} {'panels':>6} {'series':>6} {'QC':>5} {'cost $':>8}  status"
    typer.echo(header)
    typer.echo("-" * len(header))
    for row in rows:
        typer.echo(
            f"{row['image']:<32} {row['panels']:>6} {row['series']:>6} "
            f"{row['qc']:>5} {row['cost']:>8} {row['status']}"
        )


@app.command()
def inspect(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="A runs/<id> directory"),
) -> None:
    """Show stage timings and Claude cost breakdown for a finished run."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        typer.echo(f"no manifest.json in {run_dir}")
        raise typer.Exit(1)
    manifest = json.loads(manifest_path.read_text())

    typer.echo(f"run: {manifest['run_id']}")
    typer.echo(f"input: {manifest['input_path']}")
    typer.echo("\nstages:")
    for s in manifest["stages"]:
        panel = f" [{s['panel_id']}]" if s.get("panel_id") else ""
        typer.echo(f"  {s['stage']:<12}{panel:<10} {s['status']:<10} {s['duration_s']:.2f}s")
    typer.echo("\nclaude calls:")
    for c in manifest["claude_calls"]:
        typer.echo(
            f"  {c['stage']:<12} {c['tool']:<14} {c.get('model_id') or '-':<24}"
            f" in={c.get('input_tokens') or 0:<8} out={c.get('output_tokens') or 0:<8}"
            f" ${(c.get('cost_usd') or 0):.4f}"
        )
    t = manifest["totals"]
    typer.echo(
        f"\ntotals: {t['claude_calls']} calls, {t['input_tokens']} in / "
        f"{t['output_tokens']} out tokens, ${t['cost_usd']:.4f}"
    )


@app.command()
def doctor(
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Check the environment: API key, extractor availability, dependencies."""
    setup_logging("WARNING")
    cfg = _load(config_path)

    def status(ok: bool, label: str, detail: str = "") -> None:
        mark = "ok " if ok else "MISSING"
        typer.echo(f"  [{mark:^7}] {label}{': ' + detail if detail else ''}")

    typer.echo("environment:")
    status(bool(os.environ.get("ANTHROPIC_API_KEY")), "ANTHROPIC_API_KEY")
    try:
        import claude_agent_sdk  # noqa: F401

        status(True, "claude-agent-sdk")
    except ImportError:
        status(False, "claude-agent-sdk")
    try:
        import cv2

        status(True, "opencv", cv2.__version__)
    except ImportError:
        status(False, "opencv")

    typer.echo("extractors:")
    from .extractors.registry import all_extractors

    for ext in all_extractors(cfg):
        available = ext.available()
        status(available, ext.name, "" if available else ext.unavailable_reason())


if __name__ == "__main__":
    app()
