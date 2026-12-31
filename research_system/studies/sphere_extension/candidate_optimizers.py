"""Optimizers for the 5D Sphere extension study.

Contains deterministic implementations for `RandomSearch`,
`GaussianHillClimb_LinearDecay`, `GaussianHillClimb_FixedSigma`, and
`OnePlusOneES_1FifthRestart` (promoted via Stage Gate 2).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Dict, List, Optional, Type
import numpy as np


@dataclass(frozen=True)
class OptimizationStep:
    """Single evaluation record produced during an optimization run."""

    iteration: int
    loss: float
    best_loss: float
    fitness: float
    best_fitness: float
    improved: bool
    improvement_count: int
    elapsed_seconds: float


@dataclass
class OptimizationSummary:
    """Complete deterministic output of an optimization run."""

    algorithm: str
    problem: str
    dimension: int
    lower_bound: float
    upper_bound: float
    max_iterations: int
    seed: int
    initial_loss: float
    best_loss: float
    best_solution: List[float]
    improvement_count: int
    elapsed_seconds: float
    steps: List[OptimizationStep]


StepCallback = Callable[[OptimizationStep], None]


def evaluate_problem(problem: str, x: np.ndarray) -> float:
    """Evaluate benchmark objective function at vector x."""
    arr = np.asarray(x, dtype=np.float64)
    if problem == "Sphere":
        return float(np.sum(arr ** 2))
    if problem == "Rastrigin":
        d = arr.size
        return float(10.0 * d + np.sum(arr ** 2 - 10.0 * np.cos(2.0 * np.pi * arr)))
    if problem == "Rosenbrock":
        if arr.size < 2:
            return float(np.sum(arr ** 2))
        return float(np.sum(100.0 * (arr[1:] - arr[:-1] ** 2) ** 2 + (1.0 - arr[:-1]) ** 2))
    raise ValueError(f"Unsupported problem: {problem}")


class BaseOptimizer:
    """Shared interface for box-constrained stochastic optimizers."""

    algorithm_name: str = "BaseOptimizer"

    def __init__(
        self,
        problem: str = "Sphere",
        dimension: int = 5,
        lower_bound: float = -5.12,
        upper_bound: float = 5.12,
        max_iterations: int = 1000,
        seed: int = 42,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if lower_bound >= upper_bound:
            raise ValueError("lower_bound must be strictly less than upper_bound")
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")

        self.problem = problem
        self.dimension = dimension
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.max_iterations = max_iterations
        self.seed = seed

    def run(self, step_callback: Optional[StepCallback] = None) -> OptimizationSummary:
        raise NotImplementedError


class RandomSearch(BaseOptimizer):
    """Uniform random sampling baseline matching `sphere_random_search`."""

    algorithm_name = "RandomSearch"

    def run(self, step_callback: Optional[StepCallback] = None) -> OptimizationSummary:
        rng = np.random.default_rng(self.seed)
        best_x: Optional[np.ndarray] = None
        best_loss = float("inf")
        initial_loss = float("inf")
        improvement_count = 0
        steps: List[OptimizationStep] = []
        t0 = time.perf_counter()

        for iteration in range(1, self.max_iterations + 1):
            candidate = rng.uniform(
                low=self.lower_bound,
                high=self.upper_bound,
                size=self.dimension,
            )
            loss = evaluate_problem(self.problem, candidate)
            if iteration == 1:
                initial_loss = loss
            improved = loss < best_loss
            if improved:
                best_loss = loss
                best_x = candidate.copy()
                improvement_count += 1

            elapsed = time.perf_counter() - t0
            step = OptimizationStep(
                iteration=iteration,
                loss=loss,
                best_loss=best_loss,
                fitness=-loss,
                best_fitness=-best_loss,
                improved=improved,
                improvement_count=improvement_count,
                elapsed_seconds=elapsed,
            )
            steps.append(step)
            if step_callback is not None:
                step_callback(step)

        assert best_x is not None
        return OptimizationSummary(
            algorithm=self.algorithm_name,
            problem=self.problem,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            max_iterations=self.max_iterations,
            seed=self.seed,
            initial_loss=initial_loss,
            best_loss=best_loss,
            best_solution=[float(v) for v in best_x],
            improvement_count=improvement_count,
            elapsed_seconds=time.perf_counter() - t0,
            steps=steps,
        )


class GaussianHillClimbLinearDecay(BaseOptimizer):
    """Gaussian hill climber with linear sigma decay (matching demo_experiment_runner)."""

    algorithm_name = "GaussianHillClimb_LinearDecay"

    def run(self, step_callback: Optional[StepCallback] = None) -> OptimizationSummary:
        rng = np.random.default_rng(self.seed)
        best_x: Optional[np.ndarray] = None
        best_loss = float("inf")
        initial_loss = float("inf")
        improvement_count = 0
        steps: List[OptimizationStep] = []
        t0 = time.perf_counter()

        span = self.upper_bound - self.lower_bound
        for iteration in range(1, self.max_iterations + 1):
            if best_x is None:
                candidate = rng.uniform(self.lower_bound, self.upper_bound, size=self.dimension)
            else:
                progress_ratio = iteration / max(1, self.max_iterations)
                sigma = max(0.03, span * 0.12 * (1.0 - 0.85 * progress_ratio))
                candidate = np.clip(
                    best_x + rng.normal(0.0, sigma, size=self.dimension),
                    self.lower_bound,
                    self.upper_bound,
                )

            loss = evaluate_problem(self.problem, candidate)
            if iteration == 1:
                initial_loss = loss
            improved = loss < best_loss
            if improved:
                best_loss = loss
                best_x = candidate.copy()
                improvement_count += 1

            elapsed = time.perf_counter() - t0
            step = OptimizationStep(
                iteration=iteration,
                loss=loss,
                best_loss=best_loss,
                fitness=-loss,
                best_fitness=-best_loss,
                improved=improved,
                improvement_count=improvement_count,
                elapsed_seconds=elapsed,
            )
            steps.append(step)
            if step_callback is not None:
                step_callback(step)

        assert best_x is not None
        return OptimizationSummary(
            algorithm=self.algorithm_name,
            problem=self.problem,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            max_iterations=self.max_iterations,
            seed=self.seed,
            initial_loss=initial_loss,
            best_loss=best_loss,
            best_solution=[float(v) for v in best_x],
            improvement_count=improvement_count,
            elapsed_seconds=time.perf_counter() - t0,
            steps=steps,
        )


class GaussianHillClimbFixedSigma(BaseOptimizer):
    """Ablation removing step-size decay: fixed Gaussian perturbation sigma."""

    algorithm_name = "GaussianHillClimb_FixedSigma"

    def run(self, step_callback: Optional[StepCallback] = None) -> OptimizationSummary:
        rng = np.random.default_rng(self.seed)
        best_x: Optional[np.ndarray] = None
        best_loss = float("inf")
        initial_loss = float("inf")
        improvement_count = 0
        steps: List[OptimizationStep] = []
        t0 = time.perf_counter()

        fixed_sigma = (self.upper_bound - self.lower_bound) * 0.12
        for iteration in range(1, self.max_iterations + 1):
            if best_x is None:
                candidate = rng.uniform(self.lower_bound, self.upper_bound, size=self.dimension)
            else:
                candidate = np.clip(
                    best_x + rng.normal(0.0, fixed_sigma, size=self.dimension),
                    self.lower_bound,
                    self.upper_bound,
                )

            loss = evaluate_problem(self.problem, candidate)
            if iteration == 1:
                initial_loss = loss
            improved = loss < best_loss
            if improved:
                best_loss = loss
                best_x = candidate.copy()
                improvement_count += 1

            elapsed = time.perf_counter() - t0
            step = OptimizationStep(
                iteration=iteration,
                loss=loss,
                best_loss=best_loss,
                fitness=-loss,
                best_fitness=-best_loss,
                improved=improved,
                improvement_count=improvement_count,
                elapsed_seconds=elapsed,
            )
            steps.append(step)
            if step_callback is not None:
                step_callback(step)

        assert best_x is not None
        return OptimizationSummary(
            algorithm=self.algorithm_name,
            problem=self.problem,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            max_iterations=self.max_iterations,
            seed=self.seed,
            initial_loss=initial_loss,
            best_loss=best_loss,
            best_solution=[float(v) for v in best_x],
            improvement_count=improvement_count,
            elapsed_seconds=time.perf_counter() - t0,
            steps=steps,
        )


class OnePlusOneES1FifthRestart(BaseOptimizer):
    """Rechenberg 1/5th-success-rule (1+1)-ES with stagnation restart and box bounds."""

    algorithm_name = "OnePlusOneES_1FifthRestart"

    def run(self, step_callback: Optional[StepCallback] = None) -> OptimizationSummary:
        rng = np.random.default_rng(self.seed)
        span = self.upper_bound - self.lower_bound
        sigma_init = 0.1 * span
        sigma_min = max(1e-8, span * 1e-6)
        sigma_max = span * 0.5
        c_adapt = 0.82
        window_size = max(5, 2 * self.dimension)
        stagnation_limit = max(150, 30 * self.dimension)

        incumbent_x = rng.uniform(self.lower_bound, self.upper_bound, size=self.dimension)
        incumbent_loss = evaluate_problem(self.problem, incumbent_x)

        global_best_x = incumbent_x.copy()
        global_best_loss = incumbent_loss
        initial_loss = incumbent_loss
        improvement_count = 1

        t0 = time.perf_counter()
        first_step = OptimizationStep(
            iteration=1,
            loss=incumbent_loss,
            best_loss=global_best_loss,
            fitness=-incumbent_loss,
            best_fitness=-global_best_loss,
            improved=True,
            improvement_count=improvement_count,
            elapsed_seconds=time.perf_counter() - t0,
        )
        steps: List[OptimizationStep] = [first_step]
        if step_callback is not None:
            step_callback(first_step)

        sigma = sigma_init
        success_window: List[int] = []
        stagnation_count = 0

        for iteration in range(2, self.max_iterations + 1):
            if stagnation_count >= stagnation_limit or sigma <= sigma_min:
                incumbent_x = rng.uniform(
                    self.lower_bound, self.upper_bound, size=self.dimension
                )
                incumbent_loss = evaluate_problem(self.problem, incumbent_x)
                sigma = sigma_init
                success_window.clear()
                stagnation_count = 0
                loss = incumbent_loss
                improved_global = loss < global_best_loss
                if improved_global:
                    global_best_loss = loss
                    global_best_x = incumbent_x.copy()
                    improvement_count += 1
            else:
                candidate = np.clip(
                    incumbent_x + rng.normal(0.0, sigma, size=self.dimension),
                    self.lower_bound,
                    self.upper_bound,
                )
                loss = evaluate_problem(self.problem, candidate)
                accepted = loss < incumbent_loss
                success_window.append(1 if accepted else 0)

                if accepted:
                    incumbent_x = candidate
                    incumbent_loss = loss
                    stagnation_count = 0
                else:
                    stagnation_count += 1

                improved_global = loss < global_best_loss
                if improved_global:
                    global_best_loss = loss
                    global_best_x = candidate.copy()
                    improvement_count += 1

                if len(success_window) >= window_size:
                    success_rate = sum(success_window) / len(success_window)
                    if success_rate > 0.2:
                        sigma = min(sigma / c_adapt, sigma_max)
                    elif success_rate < 0.2:
                        sigma = max(sigma * c_adapt, sigma_min)
                    success_window.clear()

            step = OptimizationStep(
                iteration=iteration,
                loss=loss,
                best_loss=global_best_loss,
                fitness=-loss,
                best_fitness=-global_best_loss,
                improved=improved_global,
                improvement_count=improvement_count,
                elapsed_seconds=time.perf_counter() - t0,
            )
            steps.append(step)
            if step_callback is not None:
                step_callback(step)

        return OptimizationSummary(
            algorithm=self.algorithm_name,
            problem=self.problem,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            max_iterations=self.max_iterations,
            seed=self.seed,
            initial_loss=initial_loss,
            best_loss=global_best_loss,
            best_solution=[float(v) for v in global_best_x],
            improvement_count=improvement_count,
            elapsed_seconds=time.perf_counter() - t0,
            steps=steps,
        )


OPTIMIZER_REGISTRY: Dict[str, Type[BaseOptimizer]] = {
    "RandomSearch": RandomSearch,
    "GaussianHillClimb_LinearDecay": GaussianHillClimbLinearDecay,
    "GaussianHillClimb_FixedSigma": GaussianHillClimbFixedSigma,
    "OnePlusOneES_1FifthRestart": OnePlusOneES1FifthRestart,
}


def create_optimizer(
    algorithm: str,
    *,
    problem: str = "Sphere",
    dimension: int = 5,
    lower_bound: float = -5.12,
    upper_bound: float = 5.12,
    max_iterations: int = 1000,
    seed: int = 42,
) -> BaseOptimizer:
    """Instantiate a registered optimizer by name."""
    if algorithm not in OPTIMIZER_REGISTRY:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. Registered: {sorted(OPTIMIZER_REGISTRY)}"
        )
    cls = OPTIMIZER_REGISTRY[algorithm]
    return cls(
        problem=problem,
        dimension=dimension,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        max_iterations=max_iterations,
        seed=seed,
    )
