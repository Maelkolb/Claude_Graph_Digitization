# Planning brief — Claude-native graph & measurement digitization pipeline

## Mission

Design a professional, maintainable, well-instrumented pipeline that transforms scans of
graphs, diagrams, and handwritten measurement records into faithful digital representations
(structured data series + full provenance). The system must be **Claude-native**: built on the
Claude Agent SDK and Claude models, organized around skills, subagents, hooks, and structured
tool use — the agentic system orchestrates specialized vision/CV tools rather than being a
single monolithic script.

## What the pipeline must handle

1. **Detection & triage** — locate chart/diagram regions in a scanned page (including
   multi-panel sheets, e.g. 12 monthly panels on one annual sheet), classify chart type
   (line, area-fill, scatter, bar, table of handwritten values), and decide per-region whether
   digitization is feasible (e.g. refuse charts with no axis and no recoverable calibration).
2. **Metadata extraction** — everything needed to reconstruct data coordinates:
   axis labels, tick positions and values, units, scale type (linear / log), gridlines,
   legends, multi-series identification, dual y-axes, chart orientation/rotation.
3. **Curve / mark extraction** — polyline tracing via dedicated tools (LineFormer or
   equivalent) **and** a model-native point-extraction fallback so the pipeline degrades
   gracefully without a GPU/CV environment.
4. **Calibration** — robust pixel→data transforms from tick anchors; fallbacks for
   axis-less charts (values handwritten along the curve), user-supplied hint files
   (manual anchors, overrides) with strict schemas and mismatch flags.
5. **Pre-processing** — deskew, denoise, orientation detection (single-view rotation
   estimates are nondeterministic — use multi-view composite checks), resolution
   normalization, panel cropping (margins are profile-dependent; leaking neighboring
   panels' curves is a known failure mode).
6. **Post-processing** — coordinate snapping (nearest strong gridline, not
   strongest-in-window), smoothing/resampling, multi-panel stitching into continuous
   series, per-series reconstruction for multi-series charts.
7. **Quality control** — an LLM-judge QC stage that grades each digitization
   (minor/major verdicts, failure taxonomy like `wrong_line_followed`), with automatic
   candidate re-selection and re-run on major verdicts.
8. **Historical material first-class** — faded ink, handwritten numerals, non-standard
   layouts, area-fill charts, dense/faint multi-curve figures (the known hard case —
   plan for tool fine-tuning as the lever, and ensure such cases are always QC-flagged
   rather than silently wrong).

## Architecture requirements (Claude-native)

- Claude Agent SDK as the orchestration layer; pipeline stages as skills/subagents with
  clear contracts; deterministic tools (CV, geometry, I/O) exposed as tool definitions.
- Structured outputs with strict schemas for every model call (beware SDK schema
  converter edge cases, e.g. integer literal enums).
- A triage-first design: one initial vision call yields classification + panel layout +
  metadata candidates, then specialized stages fan out per panel.
- Config-driven profiles per corpus (e.g. margin, snapping, calibration strategy differ
  between datasets).
- CLI entry points for each stage plus an end-to-end command; every run writes a
  self-contained results directory (inputs, intermediate artifacts, overlays, JSON, logs).

## Engineering quality bar

- Professional logging/observability: structured logs, per-stage timings, token/cost
  accounting, run manifests, reproducible seeds/config snapshots.
- Offline-testable: unit tests for all deterministic logic, recorded-response tests for
  model calls, no network required for the test suite.
- Regression guards: golden end-to-end runs that must reproduce bit-identical (or
  within-tolerance) outputs after any pipeline change.
- Windows-friendly dev experience; heavy CV backends optional (CPU env or remote/Colab
  execution bundles) — the pipeline must run with zero CV dependencies at reduced quality.

## Evaluation framework

- Ground-truth benchmark harness: per-chart metrics (r², peak-score vs human-annotated
  reference, edge/date errors), aggregate reports, comparison against human-annotated
  baselines.
- Continuous eval discipline: after any pipeline change, re-run a fixed ground-truth
  subset before trusting results.
- Failure taxonomy tracked over time; QC verdicts must correlate with measured quality.

## Deliverable

A step-by-step implementation plan for this repository: proposed module/package layout,
agent & skill decomposition, tool integration strategy (LineFormer + fallbacks), data
contracts between stages, logging/observability design, evaluation & regression-guard
design, testing strategy, and a milestone sequence (walking skeleton → calibration →
extraction → QC → evals → hardening), with explicit acceptance criteria per milestone.
