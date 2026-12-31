---
name: research-algorithm-design
description: >-
  Translate mathematical derivations into clean, deterministic algorithm
  architectures, ablation plans, and interface contracts. Use when designing
  new optimizers, ablations, hyperparameter schedules, and software module
  boundaries prior to isolated code implementation.
---

# Algorithm Design (`research-algorithm-design`)

## Objective
Convert mathematical theory into an unambiguous, reproducible algorithm blueprint with explicit ablation variants and clean file-level ownership to avoid multi-agent edit conflicts.

## Procedure
1. Define the algorithm class interface, input parameters, state transitions, and deterministic RNG seeding (`np.random.default_rng(seed)`).
2. Design controlled ablations that isolate each algorithmic mechanism (e.g., adaptive step size vs. fixed step size; with restart vs. without restart).
3. Define the exact experimental comparison matrix (problems, dimensions, bounds, algorithms, matched evaluation budget, multi-seed list) within active budget caps (`max_exp_runs <= 35`, `max_iterations_per_exp <= 5000`).
4. Specify exact target files and verify they do not collide with canonical read-only baselines (never modify `sphere_random_search/`).

## Verification
- Confirm the algorithm blueprint satisfies matched-budget fairness across all compared methods.
- Confirm deterministic reproducibility for identical seeds.
- Confirm target file list is strictly scoped to isolated study modules.
