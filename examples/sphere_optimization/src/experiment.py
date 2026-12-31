"""Experiment runner with real-time progress reporting, result persistence, and logging."""

import csv
from datetime import datetime
import json
import logging
from pathlib import Path
import platform
import sys
from typing import Any, Dict, Tuple
import numpy as np

from .benchmarks import SphereProblem
from .random_search import OptimizationResult, RandomSearchOptimizer


def setup_logger(log_file: Path) -> logging.Logger:
    """Create a logger that writes real-time output to both stdout and a log file."""
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"sphere_random_search.{log_file.stem}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def save_results(
    result: OptimizationResult,
    result_json_path: Path,
    history_csv_path: Path,
    log_file_path: Path,
    timestamp: str,
) -> None:
    """Persist structured JSON summary and full CSV iteration history."""
    result_json_path.parent.mkdir(parents=True, exist_ok=True)
    history_csv_path.parent.mkdir(parents=True, exist_ok=True)

    summary_payload: Dict[str, Any] = {
        "timestamp": timestamp,
        "environment": {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
        },
        "config": {
            "algorithm": result.algorithm,
            "problem": result.problem_name,
            "dimension": result.dimension,
            "bounds": [result.lower_bound, result.upper_bound],
            "max_iterations": result.max_iterations,
            "seed": result.seed,
        },
        "metrics": {
            "initial_value": result.initial_value,
            "best_value": result.best_value,
            "global_minimum": 0.0,
            "absolute_error": abs(result.best_value - 0.0),
            "improvement_count": result.improvement_count,
            "elapsed_seconds": round(result.elapsed_seconds, 6),
        },
        "best_solution": result.best_solution,
        "artifacts": {
            "result_json": str(result_json_path),
            "history_csv": str(history_csv_path),
            "log_file": str(log_file_path),
        },
    }

    with result_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    with history_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["iteration", "current_value", "best_value", "improved", "elapsed_seconds"]
        )
        for rec in result.history:
            writer.writerow(
                [
                    rec.iteration,
                    f"{rec.current_value:.10f}",
                    f"{rec.best_value:.10f}",
                    int(rec.improved),
                    f"{rec.elapsed_seconds:.6f}",
                ]
            )


def run_sphere_experiment(
    project_root: Path,
    dimension: int = 5,
    lower_bound: float = -5.12,
    upper_bound: float = 5.12,
    max_iterations: int = 5000,
    seed: int = 42,
    progress_interval: int = 500,
) -> Tuple[OptimizationResult, Path, Path, Path]:
    """Run the Sphere Random Search experiment, logging real-time progress and saving outputs."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = project_root / "results"
    logs_dir = project_root / "logs"

    log_file = logs_dir / f"experiment_{timestamp}.log"
    result_json = results_dir / f"result_{timestamp}.json"
    history_csv = results_dir / f"history_{timestamp}.csv"

    logger = setup_logger(log_file)

    logger.info("=== 启动优化算法测试实验 ===")
    logger.info(
        "运行环境: Python %s | NumPy %s | 平台: %s",
        platform.python_version(),
        np.__version__,
        platform.platform(),
    )
    logger.info(
        "实验配置: 函数=Sphere | 算法=RandomSearch | 维度=%d | 搜索区间=[%.2f, %.2f] | 迭代次数=%d | 随机种子=%d",
        dimension,
        lower_bound,
        upper_bound,
        max_iterations,
        seed,
    )

    problem = SphereProblem(
        dimension=dimension,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )
    optimizer = RandomSearchOptimizer(
        problem=problem,
        max_iterations=max_iterations,
        seed=seed,
        progress_interval=progress_interval,
    )

    def on_progress(
        iteration: int,
        total: int,
        current_value: float,
        best_value: float,
        improvements: int,
        elapsed: float,
    ) -> None:
        pct = (iteration / total) * 100.0
        bar_len = 20
        filled = int(bar_len * iteration // total)
        bar = "#" * filled + "-" * (bar_len - filled)
        logger.info(
            "进度 [%s] %5.1f%% (%d/%d) | 当前值=%.6f | 最优值=%.6f | 改进次数=%d | 耗时=%.4fs",
            bar,
            pct,
            iteration,
            total,
            current_value,
            best_value,
            improvements,
            elapsed,
        )
        sys.stdout.flush()

    result = optimizer.optimize(progress_callback=on_progress)

    save_results(
        result=result,
        result_json_path=result_json,
        history_csv_path=history_csv,
        log_file_path=log_file,
        timestamp=timestamp,
    )

    logger.info("=== 实验完成 ===")
    logger.info(
        "最终结果: 初始值=%.6f | 最优值=%.6f | 理论最优=0.0 | 总改进次数=%d | 总耗时=%.4fs",
        result.initial_value,
        result.best_value,
        result.improvement_count,
        result.elapsed_seconds,
    )
    logger.info("最优解向量: %s", [round(v, 6) for v in result.best_solution])
    logger.info("实验结果 JSON 已保存至: %s", result_json)
    logger.info("迭代历史 CSV 已保存至: %s", history_csv)
    logger.info("运行日志已保存至: %s", log_file)

    for handler in logger.handlers:
        handler.flush()
        handler.close()

    return result, result_json, history_csv, log_file
