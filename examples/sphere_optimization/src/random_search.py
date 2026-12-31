"""Random Search optimization algorithm implementation."""

from dataclasses import dataclass
import time
from typing import Callable, List, Optional
import numpy as np

from .benchmarks import BenchmarkProblem


@dataclass
class IterationRecord:
    """Snapshot recorded at a single optimization iteration."""

    iteration: int
    current_value: float
    best_value: float
    improved: bool
    elapsed_seconds: float


@dataclass
class OptimizationResult:
    """Complete output of a Random Search optimization run."""

    algorithm: str
    problem_name: str
    dimension: int
    lower_bound: float
    upper_bound: float
    max_iterations: int
    seed: int
    best_solution: List[float]
    best_value: float
    initial_value: float
    improvement_count: int
    elapsed_seconds: float
    history: List[IterationRecord]


ProgressCallback = Callable[[int, int, float, float, int, float], None]


class RandomSearchOptimizer:
    """Uniform Random Search optimizer over a box-constrained search space."""

    def __init__(
        self,
        problem: BenchmarkProblem,
        max_iterations: int = 5000,
        seed: int = 42,
        progress_interval: int = 500,
    ) -> None:
        if max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer.")
        if progress_interval <= 0:
            raise ValueError("progress_interval must be a positive integer.")

        self.problem = problem
        self.max_iterations = max_iterations
        self.seed = seed
        self.progress_interval = progress_interval

    def optimize(
        self,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> OptimizationResult:
        """Execute Random Search and invoke progress_callback periodically."""
        rng = np.random.default_rng(self.seed)
        best_x: Optional[np.ndarray] = None
        best_val = float("inf")
        initial_val = float("inf")
        improvement_count = 0
        history: List[IterationRecord] = []

        start_time = time.perf_counter()

        for iteration in range(1, self.max_iterations + 1):
            candidate = rng.uniform(
                low=self.problem.lower_bound,
                high=self.problem.upper_bound,
                size=self.problem.dimension,
            )
            value = self.problem.evaluate(candidate)

            if iteration == 1:
                initial_val = value

            improved = value < best_val
            if improved:
                best_val = value
                best_x = candidate.copy()
                improvement_count += 1

            elapsed = time.perf_counter() - start_time
            history.append(
                IterationRecord(
                    iteration=iteration,
                    current_value=value,
                    best_value=best_val,
                    improved=improved,
                    elapsed_seconds=elapsed,
                )
            )

            should_report = (
                iteration == 1
                or iteration % self.progress_interval == 0
                or iteration == self.max_iterations
            )
            if progress_callback is not None and should_report:
                progress_callback(
                    iteration,
                    self.max_iterations,
                    value,
                    best_val,
                    improvement_count,
                    elapsed,
                )

        total_elapsed = time.perf_counter() - start_time
        assert best_x is not None

        return OptimizationResult(
            algorithm="RandomSearch",
            problem_name=self.problem.name,
            dimension=self.problem.dimension,
            lower_bound=self.problem.lower_bound,
            upper_bound=self.problem.upper_bound,
            max_iterations=self.max_iterations,
            seed=self.seed,
            best_solution=[float(v) for v in best_x],
            best_value=best_val,
            initial_value=initial_val,
            improvement_count=improvement_count,
            elapsed_seconds=total_elapsed,
            history=history,
        )
