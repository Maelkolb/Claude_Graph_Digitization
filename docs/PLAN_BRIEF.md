# Planning brief — Claude-native graph & measurement digitization pipeline

## Mission

Design a professional, maintainable, nicely designed and thoroughly logged pipeline that
transforms any scan of graphs, diagrams, or handwritten measurements into a digitized
representation. The system is **Claude-native**: built around Claude's capabilities —
skills, subagents, and tool use — as an agentic processing system.

## Requirements

- **Detect the graph** in the scanned image.
- **Extract the metadata** needed to create a digitized version: axis values, scale,
  units — anything required to reconstruct the underlying data.
- **Integrate specialized tools** — e.g. LineFormer line detection and similar — so the
  agentic system can call them where they outperform model-only extraction.
- **Pre-processing and post-processing** stages, following best practices.
- **Evaluations** — a way to measure how well the pipeline digitizes.
- **Historical graphs** must be supported, not just clean modern charts.
- **Professional logging** throughout.

## Ground rules for the planner

Design from first principles. There is no existing codebase and no prior pipeline to
follow — every architectural decision (stage boundaries, agent decomposition, data
formats, tool choices, evaluation design) is yours to make and justify from the
requirements above and the sample scans in the repository.

## Deliverable

A step-by-step implementation plan for this repository: architecture, module layout,
agent/skill decomposition, tool integration strategy, logging design, evaluation design,
testing strategy, and a milestone sequence with acceptance criteria.
