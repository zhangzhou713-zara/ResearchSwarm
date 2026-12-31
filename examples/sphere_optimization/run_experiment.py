#!/usr/bin/env python3
"""Command-line entry point for the Sphere Random Search test project."""

import argparse
import json
from pathlib import Path

from src.experiment import run_sphere_experiment


def load_default_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_args(defaults: dict) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Random Search optimization on the Sphere benchmark function."
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=defaults["dimension"],
        help="Dimension of the Sphere function.",
    )
    parser.add_argument(
        "--low",
        type=float,
        default=defaults["lower_bound"],
        help="Lower bound of the search interval.",
    )
    parser.add_argument(
        "--high",
        type=float,
        default=defaults["upper_bound"],
        help="Upper bound of the search interval.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=defaults["max_iterations"],
        help="Total number of Random Search iterations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults["seed"],
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=defaults["progress_interval"],
        help="Iterations between real-time progress reports.",
    )
    return parser.parse_args()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    defaults = load_default_config(project_root / "config.json")
    args = parse_args(defaults)

    run_sphere_experiment(
        project_root=project_root,
        dimension=args.dim,
        lower_bound=args.low,
        upper_bound=args.high,
        max_iterations=args.iterations,
        seed=args.seed,
        progress_interval=args.progress_interval,
    )


if __name__ == "__main__":
    main()
