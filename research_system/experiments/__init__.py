"""Experiment runners for controlled comparative & ablation studies."""

from __future__ import annotations

from .sphere_study import BudgetExceededError, run_sphere_study

__all__ = ["BudgetExceededError", "run_sphere_study"]
