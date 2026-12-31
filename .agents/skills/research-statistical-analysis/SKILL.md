---
name: research-statistical-analysis
description: >-
  Compute exact, reproducible statistical summaries, non-parametric and
  parametric significance tests (Welch t-test, Mann-Whitney U, bootstrap CI,
  effect sizes), and convergence plots directly from raw metrics.jsonl files.
  Use when analyzing experiment outputs after Stage Gate 3.
---

# Statistical Analysis (`research-statistical-analysis`)

## Objective
Derive exact descriptive statistics, hypothesis tests, and convergence visualizations directly from raw experiment `metrics.jsonl` logs in read-only mode (`--mode plan`).

## Procedure
1. Read raw `metrics.jsonl` files for every registered experiment run in the cycle/mission.
2. Recompute exact metrics per `(problem, algorithm)` group: `mean`, `std`, `median`, `IQR`, `min`, `max`, and 95% confidence intervals.
3. Execute pairwise significance tests (Welch's t-test, Mann-Whitney U test, Cohen's d / rank-biserial effect size) matching the pre-registered hypotheses (`H1`, `H2`, `H3`).
4. Generate machine-readable `analysis_report.json`, human-readable `analysis_report.md`, and convergence visual artifacts (`convergence_chart.svg`, `convergence_vega_spec.json`).

## Verification
- Every statistic in `analysis_report.json` must match an independent recomputation from raw `metrics.jsonl` within `1e-6`.
- Never manually edit or round-up statistical p-values or means.
