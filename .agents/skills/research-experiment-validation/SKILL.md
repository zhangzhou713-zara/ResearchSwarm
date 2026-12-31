---
name: research-experiment-validation
description: >-
  Execute controlled, deterministic benchmark and ablation experiments under
  strict resource budgets and stream real per-iteration metrics to disk. Use
  when running comparative optimization benchmarks, multi-seed evaluations, or
  checkpointed experiment runners in research_system or research_monitor.
---

# Controlled Experiment Validation (`research-experiment-validation`)

## Objective
Run reproducible, matched-budget scientific experiments via Python subprocesses and stream real raw telemetry (`metrics.jsonl`, `state.json`, `checkpoint.json`, `run.log`) without fabricating or altering any numbers.

## Budget & Integrity Guards
- Enforce `max_exp_runs <= 35`, `max_iterations_per_exp <= 5000`, `max_wall_time_seconds <= 900`.
- Every run must record its exact `seed`, `problem`, `algorithm`, `dimension`, `max_iterations`, and file SHA-256 in `experiments_index.jsonl`.
- Never allow non-finite (`NaN`/`Inf`) metrics to pass Stage Gate 3.

## Procedure
1. Load the study matrix from `cycle_plan.json` or `study_config.json` and validate run count and iteration caps.
2. Execute each `(problem, algorithm, seed)` run via `research_system.experiments.sphere_study.run_sphere_study` or managed subprocesses.
3. Verify every run exits with `status == "completed"`, exact expected iteration row count, and finite numeric fields.
4. Register all run artifacts in `ExperimentRegistry` and archive `experiment_summary.json`.

## Verification
- `failed_runs == 0` and `completed_runs == total_runs`.
- Every `metrics.jsonl` exists on disk, is non-empty, contains only finite values, and matches its registered SHA-256 hash.
