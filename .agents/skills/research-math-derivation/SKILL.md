---
name: research-math-derivation
description: >-
  Derive mathematical formulations, convergence analyses, update rules, and
  falsifiable scientific hypotheses for optimization and AI research tasks.
  Use when formalizing objective functions, step-size adaptation rules, bounds
  handling, or statistical test hypotheses before implementation.
---

# Mathematical Derivation (`research-math-derivation`)

## Objective
Formulate rigorous, self-contained mathematical specifications and falsifiable hypotheses that directly guide algorithm design and experimental validation.

## Procedure
1. Define the search domain (e.g., box-constrained $\mathbb{R}^d$, $x \in [l, u]^d$), objective function $f(x)$, and evaluation budget $T$.
2. Specify exact mathematical update rules, stochastic distributions, adaptation laws (e.g., Rechenberg 1/5th success rule), boundary handling (clipping/reflection), and restart triggers.
3. State matched-budget invariants so all baseline and proposed methods consume identical function evaluation budgets $T$.
4. Formulate explicit falsifiable hypotheses (`H1`, `H2`, ...), each containing:
   - `statement`
   - `metric` (e.g., final `best_loss`)
   - `null_hypothesis`
   - `expected_direction`
   - `falsification_criterion` (including statistical significance threshold $\alpha$)

## Verification
- Check dimensional consistency of all equations and boundary conditions.
- Verify every hypothesis has an unambiguous null hypothesis and falsification criterion.
- Ensure read-only mode (`--mode plan`) is respected during derivation.
