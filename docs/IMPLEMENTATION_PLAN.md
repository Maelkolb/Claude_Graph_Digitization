# Implementation Plan — Claude-Native Graph & Measurement Digitization Pipeline

Generated from `docs/PLAN_BRIEF.md`. Sample scans referenced below currently sit at the
repo root and are to be moved to `data/samples/`.

## 1. Grounding: what the sample corpus demands

Each sample was inspected; together they define the required capability envelope and become the first test fixtures:

| Sample | Content | Pipeline capability it exercises |
|---|---|---|
| `TestGraph3.png` | Handwritten line chart (Copenhagen prosecutions 1913–1921), 2 series (solid/dashed), handwritten y-ticks 100–600 | **Hero case for the walking skeleton**: triage → metadata → trace → tick calibration → 2-series output |
| `TestGraph6.png` | Printed pump-performance chart, **log-scale y-axis**, 3 crossing curves A/B/C | Log calibration; crossing-line disambiguation (`wrong_line_followed`) |
| `TestGraph4.png` | Book page with embedded "Chart XVIII" — **dual y-axes** (% and cell counts), dense grid, surrounding body text | Region detection within a page; dual-axis series→axis assignment |
| `TestGraph5.png` | 1902 smallpox chart, extremely dense weekly grid, 3 series, tiny type | Hard dense case; high-res vision, tiled crops, QC-flag-not-silently-wrong |
| `forestry_A381_II_067.jpeg` | Two stacked hand-drawn curves; x-axis ticks (Zoll 0–33) but **no y-axis — values handwritten along the curve**; center fold | Axis-less calibration mode (`annotated_points`); historical-material path |
| `forestry_A382_019.jpeg` | Two side-by-side panels on grid paper, rotated tick labels, values along curves | Panel cropping with profile-dependent margins; neighbor-panel curve-leak failure mode |
| `TestGraph1.png` | Lissajous figure, dark background, no axes, no values | **Refusal path**: classify `diagram`, verdict `infeasible` |
| `TestGraph2.png` | Area diagram with arrows a₁…a₁₁, no numeric values | Infeasible without hints → hint-file override path |

## 2. Core architecture decisions

**Language/runtime: Python 3.11+, src-layout package `graphdig`.** All candidate CV tools (LineFormer, OpenCV, scikit-image) are Python; the Claude Agent SDK has a first-class Python package.

**Two execution planes, deliberately separated:**

1. **Deterministic plane** — the pipeline DAG (preprocess → extract → calibrate → postprocess → stitch) implemented as plain Python stage functions with typed inputs/outputs. Every stage is a pure function of `(artifacts, config, seed)`. This is what golden tests reproduce bit-identically.
2. **Agentic plane (Claude Agent SDK)** — an orchestrator session that owns triage, metadata extraction, the model-native extraction fallback, the QC judge, and the *re-run planner* (deciding which stage to redo after a major QC verdict). Deterministic stage functions are exposed to it as tool definitions via the SDK's in-process MCP server (`create_sdk_mcp_server` + `@tool`); triage/metadata/QC are subagents (`AgentDefinition`) with narrow tool allowlists; domain knowledge ships as skills; hooks provide logging, cost accounting, and a write-guard confining file writes to the run directory. (Exact SDK symbol names to be verified against the current `claude-agent-sdk` release at implementation time.)

**Every model call is a single-shot structured call under the hood.** Vision extraction calls (triage, tick reading, point reading, QC verdict) go through one wrapper: `graphdig.model.structured.call(stage, images, prompt, schema)` which uses `client.messages.parse()` with a Pydantic schema (`output_config.format` on the wire). This gives: (a) strict schemas everywhere, (b) a single choke point for record/replay, cost accounting, retries, and refusal handling, (c) prompt-cache-friendly stable prefixes.

**Schema-converter edge cases (called out in the brief):** in model-facing schemas use **string enums only** — never integer-literal enums (`"enum": [1,2,3]`) — and no numeric constraints (`minimum`/`maximum`) or recursive schemas, since structured outputs don't support them; enforce ranges client-side in Pydantic validators. Add a schema sanitizer (`model/structured.py`) that asserts these rules at schema-build time so a violation fails in unit tests, not in production.

**Models:** default `claude-opus-4-8` for every stage (per-stage overridable in config). Rationale: it has high-resolution vision (2576 px long edge, pixel-accurate coordinates — essential for tick-position reading and dense charts like TestGraph5), adaptive thinking, and structured outputs. Use `thinking: {"type": "adaptive"}` on triage and QC; note a full-res image can cost up to ~4784 input tokens, which the cost accounting must reflect. The Batches API (50% price) is used for eval sweeps.

**Three-tier CV capability model** (zero-CV mode is a hard requirement):

| Tier | Deps | Provides |
|---|---|---|
| `none` (base install) | numpy, Pillow only | resize/rotate/crop, model-native everything else |
| `opencv` (`pip install graphdig[cv]`) | opencv-python, scikit-image | deskew, gridline detection, classical curve tracing, connected components |
| `lineformer` (subprocess env or remote bundle) | torch, mmdet | transformer line extraction |

`tools/cv_backend.py` detects capability at runtime and the extraction stage degrades down the ladder automatically; the run manifest records which tier ran.

## 3. Repository layout

```
Claude_Graph_digitization\
├── pyproject.toml                  # extras: [cv], [dev]; console script `graphdig`
├── src\graphdig\
│   ├── cli.py                      # typer app: triage|preprocess|extract|calibrate|post|qc|run|eval
│   ├── contracts\                  # Pydantic models = the data contracts (§5)
│   │   ├── __init__.py             # SCHEMA_VERSION
│   │   ├── triage.py  metadata.py  geometry.py  series.py
│   │   ├── calibration.py  qc.py  hints.py  manifest.py
│   ├── config\
│   │   ├── profiles.py             # Profile model + loader
│   │   └── profiles\default.yaml  forestry.yaml  epidemic.yaml  book_page.yaml
│   ├── model\
│   │   ├── client.py               # Anthropic client factory, retry, refusal handling
│   │   ├── structured.py           # parse() wrapper + schema sanitizer (string-enum guard)
│   │   └── transport.py            # live | record | replay transports (§9)
│   ├── agents\
│   │   ├── orchestrator.py         # Agent SDK session, tool registration, run loop
│   │   ├── definitions.py          # subagent AgentDefinitions + allowlists
│   │   ├── hooks.py                # PreToolUse write-guard, PostToolUse logging/cost hooks
│   │   └── prompts\                # versioned per-stage system prompts (plain .md, hashed into manifest)
│   ├── stages\
│   │   ├── triage.py  preprocess.py  metadata.py  extract.py
│   │   ├── calibrate.py  postprocess.py  stitch.py  qc.py
│   ├── tools\
│   │   ├── cv_backend.py           # tier detection: none|opencv|lineformer
│   │   ├── deskew.py  gridlines.py  panels.py  tracing.py   # classical CV
│   │   └── lineformer\             # subprocess runner + its own requirements.txt + remote bundle builder
│   ├── runs\rundir.py              # run-directory manager, manifest writer, artifact index
│   └── observability\
│       ├── logging.py              # JSONL structured logs
│       ├── timing.py               # stage timing context manager
│       └── costs.py                # token/cost ledger (price table in config)
├── skills\                         # Claude skills (SKILL.md folders)
│   ├── chart-triage\SKILL.md
│   ├── historical-charts\SKILL.md  # faded ink, handwritten numerals, fold artifacts, Kurrent digits
│   ├── calibration-modes\SKILL.md  # log axes, dual axes, annotated-points mode
│   └── qc-taxonomy\SKILL.md        # failure taxonomy definitions with visual examples
├── data\samples\                   # move the 8 sample scans here (keep repo root clean)
├── tests\
│   ├── unit\                       # geometry, calibration fitting, snapping, stitching, schema sanitizer
│   ├── recorded\                   # stage tests against replayed model responses
│   │   └── fixtures\model_responses\<stage>\<content-hash>.json
│   └── golden\
│       ├── cases\                  # input image + pinned config + pinned replay fixtures
│       └── expected\               # expected series.json / qc.json + tolerance spec
├── evals\
│   ├── ground_truth\<case>\points.csv + meta.yaml   # human-annotated references
│   ├── subsets\fixed_v1.yaml       # the frozen regression subset
│   ├── harness.py  metrics.py  report.py
│   └── history\                    # one JSON per eval run, tracked in git
└── docs\ARCHITECTURE.md  CONTRACTS.md  RUNBOOK.md
```

## 4. Pipeline stages and control flow

```
scan.png ──▶ [1 TRIAGE (agentic, 1 vision call)] ──▶ PageTriage
                 │  per feasible region, fan out:
                 ▼
        [2 PREPROCESS (det.)]  deskew → orientation vote → denoise → panel crop → resolution normalize
                 ▼
        [3 METADATA (agentic)] axes, ticks+values, units, scale type, legend, series inventory, dual-axis map
                 ▼
        [4 EXTRACT (ladder)]   LineFormer → classical tracer → model-native points; emits ranked candidates
                 ▼
        [5 CALIBRATE (det.)]   tick-anchor fit (linear/log, RANSAC) | annotated-points mode | hint overrides
                 ▼
        [6 POSTPROCESS (det.)] gridline snapping → per-series reconstruction → smoothing/resample → panel stitching
                 ▼
        [7 QC (agentic judge)] overlay render → verdict pass|minor|major + failure tags + suggested_fix
                 │ major ──▶ [RE-RUN PLANNER] bounded remediation (≤2 retries): next candidate /
                 ▼            recalibrate / recrop / switch backend / require hints
             results dir (series.json, overlays, qc.json, manifest, logs, costs)
```

Stage-specific design points required by the brief:

- **Triage-first (stage 1).** One vision call on the (downscaled ≤2576 px) full page returns: region bounding boxes, per-region chart type (`line | area_fill | scatter | bar | handwritten_table | diagram | other`), panel layout (rows×cols, e.g. 12 monthly panels), rotation quadrant estimate, metadata *candidates* (axis presence, scale-type guess, series count guess), and per-region `feasibility` (`feasible | needs_hints | infeasible`) with a reason enum. Downstream stages receive these candidates as priors, not truth.
- **Orientation (stage 2).** Single-view rotation estimates are nondeterministic — implement **multi-view composite voting**: render the page at 0/90/180/270 plus the triage estimate, ask one cheap structured call to rank readability of tick labels per view (and/or use OSD from classical CV when tier ≥ opencv), take majority; log all votes. Deskew (small-angle) via Hough/projection-profile at tier `opencv`, model-estimated angle at tier `none`.
- **Panel cropping (stage 2).** Margins come from the **profile** (e.g. `forestry.yaml: panel_margin_pct: 3.5`), not hardcoded; crops are written as artifacts with an overlay of crop boxes on the original so neighbor-curve leakage (the known failure mode, visible risk in `forestry_A382_019.jpeg`) is visually auditable and QC-checkable.
- **Metadata (stage 3).** Per panel: axis specs (orientation, pixel line, direction), tick anchors as `(pixel_xy, value_string, parsed_value, unit)`, scale type per axis (`linear | log10 | unknown`), legend entries with style descriptors (solid/dashed/color), dual-axis mapping (`series → axis_id`). Tick *positions* are requested as pixel coordinates (Opus 4.8 vision is pixel-accurate at native resolution); values are strings first, parsed client-side (handwritten "1,500" / "1.500" ambiguity handled per-profile locale).
- **Extraction ladder (stage 4).** Contract: every backend emits `SeriesTrace` candidates (pixel polylines + confidence + style descriptor), so backends are interchangeable. LineFormer runs in an **isolated subprocess with its own environment** (`tools/lineformer/`), communicating via JSON files — the main env never imports torch/mmdet (Windows-friendliness). A **remote execution bundle** builder zips `{crops, config}` into a job folder with a runner notebook/script for Colab or a GPU box; the pipeline consumes the returned `traces.json` offline. The **model-native fallback** asks Claude for data-point pixel coordinates at gridline intersections / visible inflections on the crop, chunked by x-window for dense charts; it always works at tier `none`.
- **Calibration (stage 5).** From tick anchors: least-squares affine fit per axis (after log10 transform for log axes — TestGraph6); with ≥4 anchors use RANSAC (seeded from config) to reject OCR outliers; record residuals and flag `calibration_residual_high`. Dual y-axes → two transforms; series mapped via metadata. **Axis-less mode** (`forestry_A381`): the handwritten values along the curve *are* the anchors — model reads `(annotation_value, annotated_pixel)` pairs; combined with x-ticks these define the series directly, curve trace interpolates between; charts in this mode are always QC-flagged (`calibration_mode: annotated_points`, never silently trusted). **Hint files** (`*.hints.yaml`, strict `contracts/hints.py` schema): manual anchors, axis overrides, series labels, crop overrides; any conflict between hints and detected metadata beyond tolerance raises a `hint_mismatch` flag into QC rather than silently preferring either.
- **Post-processing (stage 6).** Gridline snapping: detect *strong* gridlines via projection profiles / long-line detection, snap coordinates to the **nearest strong gridline** within tolerance — explicitly not "strongest line in a window" (brief's callout); snapping is per-profile toggleable. Per-series reconstruction: cluster trace fragments by style/continuity, assign to legend entries (one structured call when ambiguous). Smoothing/resampling (Savitzky-Golay, per-profile) onto a regular x grid. Stitching: order panels by layout, align shared edges, verify continuity (edge deltas feed the `edge/date error` metric), emit one continuous series plus per-panel provenance.
- **QC judge (stage 7).** Input: original crop, an **overlay image** (reconstructed series re-projected into pixel space and drawn over the scan), metadata summary, series statistics. Output schema: `verdict: pass|minor|major`, `failure_tags: [taxonomy]`, `confidence`, `notes`, `suggested_fix: reextract_next_candidate | recalibrate | recrop_panel | switch_backend | request_hints | none`. On `major`, the orchestrator's re-run planner applies the fix and re-runs only downstream-affected stages, at most 2 remediation rounds; a persisting `major` yields status `failed_qc` with all artifacts retained. Failure taxonomy (string enum in `contracts/qc.py`): `wrong_line_followed, axis_misread, tick_value_ocr_error, scale_type_wrong, calibration_offset, panel_bleed, series_swapped, missing_segment, hallucinated_points, orientation_wrong, hint_mismatch, infeasible`.

## 5. Data contracts between stages

All contracts are Pydantic models in `contracts/`, each with `schema_version`, serialized as JSON artifacts in the run dir. The same models generate the strict schemas for model calls (via the sanitizer). Key ones:

```
PageTriage      { page_id, image_sha256, regions: [RegionInfo], rotation_votes, model_call_ids }
RegionInfo      { region_id, bbox_px, chart_type, panel_layout {rows, cols}, feasibility, reason, metadata_candidates }
PanelMetadata   { panel_id, axes: [AxisSpec], ticks: [TickAnchor], legend: [LegendEntry],
                  series_axis_map, scale_flags, ocr_confidence }
AxisSpec        { axis_id, orientation, pixel_line: [[x,y],[x,y]], direction, scale: "linear"|"log10"|"unknown", unit, title }
TickAnchor      { axis_id, pixel_xy, raw_text, value: float|null, parse_confidence }
SeriesTrace     { trace_id, backend: "lineformer"|"classical"|"model_native", polyline_px, style, confidence, rank }
Calibration     { panel_id, mode: "tick_anchors"|"annotated_points"|"hints_only",
                  x_transform {kind, coeffs, residual_rms}, y_transforms {axis_id → …}, flags }
DataSeries      { series_id, label, axis_id, points: [[x,y]], units, provenance {trace_id, calibration_id, panel_ids} }
QCVerdict       { panel_id, verdict, failure_tags, confidence, suggested_fix, notes, judged_artifacts }
HintFile        { schema_version, anchors, axis_overrides, series_labels, crop_overrides }   # strict, extra="forbid"
RunManifest     { run_id, created_at, git_sha, package_versions, cv_tier, config_snapshot_sha,
                  seeds, inputs, stage_results: [{stage, status, duration_s, artifacts, model_calls}],
                  totals {tokens_in, tokens_out, cache_read, cache_write, usd} }
```

Contract rule: a stage may only read artifacts listed in its declared inputs; `rundir.py` enforces this by handing stages scoped artifact handles — this keeps the DAG honest and replay/golden tests trivial.

## 6. Agent, skill, and hook decomposition

| Component | Kind | Tools allowed | Notes |
|---|---|---|---|
| `orchestrator` | Agent SDK session (or scripted DAG in `--no-agent` mode) | all registered stage tools | Runs the DAG, owns the QC remediation loop |
| `triage` | subagent | image read + `structured_call` | 1 call, temperature-free structured output |
| `metadata-extractor` | subagent | crop tools + `structured_call` | May request re-crops (zoom into tick regions) |
| `point-reader` | subagent | crop/tile tools + `structured_call` | Model-native extraction fallback |
| `qc-judge` | subagent | overlay renderer + `structured_call` | Loads `qc-taxonomy` skill |
| Skills | `skills/*/SKILL.md` | — | Domain knowledge: historical-material reading guidance, calibration modes, taxonomy with examples |
| Hooks | PreToolUse / PostToolUse | — | PreToolUse: block writes outside the active run dir; PostToolUse: append to `events.jsonl`, update cost ledger from `usage` |

**Dual mode matters:** `graphdig run --agent` gives the adaptive behavior (re-crops, remediation, hint requests); `graphdig run --no-agent` executes the same stage functions as a fixed DAG with pinned parameters — this is the mode golden tests and CI use, because regression guards need determinism. Both modes share 100% of stage code.

**Prompt/caching discipline:** per-stage system prompts live as versioned files in `agents/prompts/` (hash recorded in the manifest); prompts are frozen strings with `cache_control` on the system block; volatile content (image, panel JSON) comes last. Minimum cacheable prefix on Opus 4.8 is 4096 tokens — pad-worthy only for the QC judge and metadata prompts, which are naturally long (taxonomy + guidance).

## 7. CLI surface

```
graphdig triage <image> [--profile P] [--out runs/...]
graphdig run <image|dir> [--profile P] [--agent/--no-agent] [--hints file.yaml] [--cv-tier auto|none|opencv|lineformer]
graphdig preprocess|metadata|extract|calibrate|post|qc <rundir> --panel N     # per-stage re-entry
graphdig eval run --subset fixed_v1 [--live|--replay] ; graphdig eval report
graphdig bundle lineformer <rundir>       # build remote execution job
```

Every invocation creates (or resumes) a self-contained results directory:

```
runs\2026-07-04T10-12-03_testgraph3\
├── manifest.json  config_snapshot.yaml  costs.json
├── inputs\scan.png (+sha256)
├── stages\01_triage\triage.json  …\04_extract\traces.json + candidates\…
├── overlays\panel0_crop.png  panel0_series_overlay.png  panel0_gridlines.png
├── series.json  qc.json
└── logs\events.jsonl
```

## 8. Observability design

- **Structured logs**: one JSONL event stream per run (`events.jsonl`): `stage_start/stage_end` (with durations), `tool_call`, `model_call` (model, request-id via `response._request_id`, tokens incl. `cache_read_input_tokens`/`cache_creation_input_tokens`, latency, stop_reason), `qc_verdict`, `remediation`.
- **Cost accounting**: `observability/costs.py` maintains a per-run ledger from `response.usage`, priced from a config table (Opus 4.8: $5/$25 per MTok; cache read ~0.1×, write ~1.25×); totals per stage and per run land in `costs.json` and the manifest.
- **Reproducibility**: manifest records git SHA, package versions, cv tier, RNG seeds (RANSAC etc.), config snapshot hash, prompt hashes; the config snapshot itself is copied into the run dir.
- **Refusal/robustness**: the model wrapper checks `stop_reason` before reading content (`refusal`, `max_tokens` → typed errors), retries per SDK defaults, and logs request IDs for every failure.

## 9. Testing strategy (offline-first)

- **Unit tests** (no images, no network): calibration fitting incl. log/RANSAC/degenerate anchors, snapping (incl. the nearest-vs-strongest distinction as an explicit test), stitching continuity, hint-mismatch detection, schema sanitizer (asserts rejection of integer enums / numeric constraints), cost ledger math, run-dir scoping.
- **Recorded-response tests**: `model/transport.py` has three modes — `live`, `record` (writes `{request_hash → response.json}` fixtures), `replay` (raises on any un-fixtured call). Test suite runs entirely in `replay`; an env guard (`GRAPHDIG_TRANSPORT=replay`) makes network access in tests a hard failure. Fixtures are keyed by `(stage, prompt_hash, image_sha256)` so a prompt change deliberately invalidates its fixtures.
- **Golden end-to-end runs**: `tests/golden/cases/*` pin an input image + config + replay fixtures; expected outputs compared with a two-tier comparator — **bit-identical** for JSON metadata/manifest-stable fields, **within-tolerance** (`np.allclose`, per-case atol in `expected/tolerance.yaml`) for float series. Any pipeline change that shifts goldens must either pass or update goldens in the same PR with justification.
- **CI**: GitHub Actions matrix `windows-latest` + `ubuntu-latest`, base install (tier `none`) for the full suite; an optional job installs `[cv]` and runs the classical-CV tests. LineFormer is never a CI dependency.

## 10. Evaluation framework & regression guards

- **Ground truth**: `evals/ground_truth/<case>/points.csv` (human-annotated `(x, y, series)` samples) + `meta.yaml` (axes truth, expected series count). Seed set: TestGraph3, TestGraph6, TestGraph4, forestry_A382 (annotate ~20–40 points/series).
- **Metrics** (`evals/metrics.py`): per-series **r²** against GT (interpolated to GT x-positions), **peak score** (peak location/amplitude match), **edge/date errors** (endpoints and panel-boundary deltas), MAE in data units, series-count accuracy, calibration residual. Aggregates per case, per profile, per corpus.
- **Fixed-subset discipline**: `evals/subsets/fixed_v1.yaml` freezes the regression set. Rule (documented in RUNBOOK and enforced as a PR checklist item): any pipeline change → `graphdig eval run --subset fixed_v1 --replay` in CI (free, deterministic) and `--live` before release/merge of extraction- or prompt-affecting changes (uses the Batches API at 50% cost). Results append to `evals/history/` (git-tracked JSON) so metric trends and failure-taxonomy counts are diffable over time.
- **QC–quality correlation**: `eval report` cross-tabulates QC verdicts vs measured r² per case; the acceptance bar is that `major` verdicts concentrate in the bottom quality quartile — if not, the judge prompt/taxonomy needs iteration. This closes the brief's "QC verdicts must correlate with measured quality" loop.

## 11. Milestones with acceptance criteria

**M0 — Scaffolding (small, merged with M1 if desired).**
Package skeleton, `contracts/`, config profiles, `rundir.py`, logging/costs, transport with record/replay, CI green on Windows+Linux.
*Accept:* `graphdig --help` works from a clean `pip install -e .` on Windows; unit tests + schema sanitizer pass; a dummy run writes a valid manifest.

**M1 — Walking skeleton (model-native everything).**
Triage → metadata → model-native point reading → naive 2-anchor calibration → `series.json` + overlay, end-to-end on `TestGraph3.png` at cv-tier `none`; recorded fixtures checked in; first golden case.
*Accept:* `graphdig run data/samples/TestGraph3.png` produces 2 series with visually plausible overlay; both series r² ≥ 0.90 vs a quick GT annotation; TestGraph1 correctly yields `infeasible`; golden test reproduces in replay mode bit-identically; costs.json populated.

**M2 — Calibration & preprocessing.**
Robust tick-anchor fit (RANSAC, residuals), log-scale support, dual-axis transforms, deskew + multi-view orientation voting, profile-driven panel cropping, hint files with mismatch flags.
*Accept:* TestGraph6 log-axis series within tolerance at anchor points; TestGraph4 dual-axis series mapped to correct axes; forestry_A382 panels cropped with zero neighbor-curve leak (visual overlay audit + a leak unit test on synthetic panels); a deliberately wrong hint raises `hint_mismatch`; rotated inputs (90/180) auto-corrected in ≥ 9/10 trials.

**M3 — Extraction ladder.**
LineFormer subprocess integration + JSON contract, classical OpenCV tracer, ranked multi-candidate output, automatic ladder degradation, remote-bundle builder.
*Accept:* identical `SeriesTrace` schema from all three backends; pipeline runs with torch absent (ladder degrades, manifest records tier); LineFormer bundle round-trip works (job dir out → traces.json in); on TestGraph3/6, best-candidate traces beat model-native on point density; crossing-lines case (TestGraph6) yields correct per-series assignment in ≥ 8/10 replays or is QC-flagged.

**M4 — Post-processing & QC loop.**
Gridline snapping, per-series reconstruction, smoothing/resampling, multi-panel stitching; QC judge with taxonomy + overlay input; re-run planner with bounded remediation and candidate re-selection.
*Accept:* stitched forestry_A382 output is one continuous series per panel-pair with recorded edge deltas; snapping demonstrably picks *nearest strong* gridline in the adversarial unit fixture; injected `wrong_line_followed` (feed candidate #2 first) is caught by QC and fixed via re-selection within ≤ 2 rounds; `annotated_points` cases always carry a QC flag; unresolvable majors exit as `failed_qc` with artifacts.

**M5 — Evaluation framework.**
GT annotations for the seed set, metrics, aggregate reports, `fixed_v1` subset, history tracking, QC-correlation report, Batches-API live-eval runner.
*Accept:* `graphdig eval run --subset fixed_v1 --replay` runs in CI without network; report shows per-case r²/peak/edge metrics vs human baseline; history diff between two commits shows metric deltas; QC-verdict correlation table produced.

**M6 — Hardening & historical material.**
Axis-less forestry mode end-to-end (A381), dense-chart tiling (TestGraph5), fine-tuning data pipeline (every QC-failed LineFormer case exports `{crop, corrected_trace}` training pairs into `evals/finetune_pool/` — the lever for dense/faint multi-curve figures), prompt-cache tuning, docs (ARCHITECTURE/CONTRACTS/RUNBOOK), packaging polish.
*Accept:* forestry_A381 produces both series with `annotated_points` provenance + QC flag; TestGraph5 either digitizes within tolerance or exits QC-flagged (never silently wrong — assert no `pass` verdict with r² < 0.8 on the eval set); fine-tune pool export validated against LineFormer's training format; fixed_v1 metrics ≥ M5 baseline; fresh-clone Windows setup ≤ 15 min following RUNBOOK.

## 12. Key risks and mitigations

- **LineFormer on Windows** — never import it in-process; subprocess env or remote bundle only (designed in from M3).
- **Nondeterministic model outputs vs golden tests** — goldens always run in replay mode; live behavior is covered by evals, not goldens.
- **Pixel-coordinate drift after resizing** — all pixel coordinates in contracts are in *crop-native* space with the resize factor recorded in the artifact; one `geometry.py` module owns every transform (unit-tested round-trips).
- **Token cost of dense charts** — tiled crops + prompt caching + Haiku-class model as a per-stage config option for cheap votes (orientation ranking), while Opus 4.8 stays default for extraction-critical calls.
- **Agent SDK API drift** — all SDK touchpoints isolated to `agents/` (3 files); the deterministic plane has zero SDK dependency.

## Critical files for implementation

- `src\graphdig\contracts\__init__.py` (plus sibling contract modules) — the data contracts every stage, test, and model schema derive from; build first.
- `src\graphdig\model\structured.py` — the single structured-vision-call wrapper (parse + schema sanitizer + record/replay + cost hooks); everything agentic flows through it.
- `src\graphdig\agents\orchestrator.py` — Agent SDK session, subagent definitions, hooks, and the QC remediation loop.
- `src\graphdig\runs\rundir.py` — run-directory/manifest/artifact management that makes runs self-contained and reproducible.
- `src\graphdig\stages\calibrate.py` — pixel→data transforms incl. log/dual-axis/annotated-points/hints; the correctness heart of the pipeline.
