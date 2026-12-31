"""Benchmark objective functions for optimization testing."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BenchmarkProblem:
    """Metadata and callable definition for an optimization benchmark problem."""

    name: str
    dimension: int
    lower_bound: float
    upper_bound: float
    global_minimum: float

    def evaluate(self, x: np.ndarray) -> float:
        """Evaluate the objective function at vector x."""
        raise NotImplementedError


class SphereProblem(BenchmarkProblem):
    """Sphere benchmark function: f(x) = sum(x_i^2), global minimum 0 at x = 0."""

    def __init__(
        self,
        dimension: int = 5,
        lower_bound: float = -5.12,
        upper_bound: float = 5.12,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer.")
        if lower_bound >= upper_bound:
            raise ValueError("lower_bound must be strictly less than upper_bound.")
        super().__init__(
            name="Sphere",
            dimension=dimension,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            global_minimum=0.0,
        )

    def evaluate(self, x: np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (self.dimension,):
            raise ValueError(f"Expected vector of shape ({self.dimension},), got {arr.shape}.")
        return float(np.sum(arr ** 2))
