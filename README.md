# Claude Graph Digitization

Claude-native pipeline for digitizing scans of graphs, diagrams, and handwritten
measurements: chart detection, axis/scale metadata extraction, curve tracing
(LineFormer + DePlot + Claude vision), calibration, QC, and structured output —
built on the [Claude Agent SDK](https://pypi.org/project/claude-agent-sdk/) with
subagents and schema-enforced tool use.

Designed for **historical material**: photographic negatives, letterboxed film
scans, white-on-black engravings, handwritten charts, multi-panel pages,
secondary y-axes, logarithmic scales, and figures without numeric axis labels
(see `samples/`).

## Quick start

```bash
pip install -e ".[dev]"          # core pipeline (Claude vision extractor)
export ANTHROPIC_API_KEY=sk-...  # or run inside an authenticated Claude Code env

graphdig doctor                  # check credentials + extractor availability
graphdig digitize samples/TestGraph3.png
graphdig batch samples/          # all scans, with a summary table
graphdig inspect runs/<run-id>   # stage timings + Claude cost breakdown
```

Each run writes to `runs/<UTCstamp>-<image>-<id>/`:

```
output/result.json      # DigitizationResult: panels, axes, series, provenance
output/<panel>_<series>.csv
output/overlay_<panel>.png   # extracted data re-projected over the original
output/report.md
manifest.json           # stage records, artifacts, per-call token costs
logs/run.jsonl          # structured logs (structlog)
artifacts/<stage>/...   # every intermediate image and JSON, for audit
```

## How it works

```
S0 ingest → S1 preprocess → S2 page analysis / panel crop → per panel:
  S3 metadata (axes/ticks/scale/units/legend) → S4 extract ×N → S5 reconcile
  → S6 calibrate px→data → S7 postprocess → S8 QC judge (≤1 retry to S4)
→ S9 assemble outputs
```

A deterministic Python orchestrator (`orchestrator.py`) owns all state. Five
Claude subagents handle the visual/semantic steps — `page-analyst`,
`axis-analyst`, `curve-tracer`, `reconciler`, `qc-judge` — each a bounded
`query()` call with its own system prompt (`agents/prompts/`), a restricted
tool list, and a pydantic-schema-enforced `emit_result` MCP tool (invalid
payloads bounce back as tool errors until the agent corrects itself).

Preprocessing (S1) is pure OpenCV: dark scan-border cropping, negative
detection + inversion, Hough deskew, denoising, CLAHE, and three binarization
variants saved side by side. Scale claims from the axis-analyst are
re-validated deterministically (linear vs log residual fit). Charts without
numeric ticks are emitted in **normalized coordinates with an explicit
limitation** — never invented numbers.

### Curve extractors

Three model families behind one `CurveExtractor` interface
(`extractors/base.py`), cross-checked in S5:

| extractor | approach | availability |
|---|---|---|
| `claude_vision` | Claude subagent traces series via grid-overlay crops | always (needs API credentials) |
| `deplot` | Google DePlot (Pix2Struct chart→table, HF transformers) | `pip install "graph-digitizer[deplot]"`; weights auto-download from huggingface.co |
| `lineformer` | LineFormer instance segmentation (ICDAR'23, mmdetection) | `make lineformer-env && make lineformer-weights` |

Missing extractors are skipped with a logged warning and a manifest note; the
pipeline always proceeds with whatever is available. When several run, the
`reconciler` agent sees per-extractor overlay renders plus a numeric
agreement matrix and merges/picks per series (`sources`, `agreement_score`).

### LineFormer setup

LineFormer pins Python 3.8–3.10 / PyTorch 1.13 / mmcv-full 1.x, which conflict
with this project's stack — it lives in an isolated venv and is invoked as a
subprocess:

```bash
make lineformer-env       # git submodule + .venv-lineformer (uv) + mmcv/mmdet
make lineformer-weights   # iter_3000.pth from the authors' Google Drive
```

Requires network access to pypi.org, download.openmmlab.com, and Google Drive.

## Configuration

`configs/default.yaml`, overridable per key by `GD_*` environment variables
(`GD_LOG_LEVEL=DEBUG`, `GD_QC__SCORE_THRESHOLD=0.7`, ...). Per-agent model and
turn budgets live under `agents:`; the default is `claude-opus-4-8` everywhere
because degraded historical scans need the strongest vision.

## Development

```bash
make check                        # ruff + mypy + unit/contract tests (offline)
python3 -m pytest -m integration  # live end-to-end on samples/ (needs API key)
```

Tests: unit tests run CV code against synthetic ground-truth charts and the
agent runner against a mocked SDK; contract tests pin the LineFormer JSON
subprocess protocol and the DePlot table parser; integration tests assert
per-sample properties (TestGraph3 → 2 series with years 1913–1921, TestGraph6
→ log scale, forestry pages → 2 panels, TestGraph1/2 → normalized output with
limitations).

## TODO: evaluation module

Deliberately deferred. The seam is in place: an `eval/` package consuming
`DigitizationResult` plus a `GroundTruth` model (same `Series` shape), scoring
x-aligned point-wise RMSE, series recall/precision, and axis-value accuracy.
Run directories already persist every artifact needed to build it.

See `docs/PLAN_BRIEF.md` for the original brief.
