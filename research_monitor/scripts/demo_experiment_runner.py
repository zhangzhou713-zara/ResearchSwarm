#!/usr/bin/env python3
"""Managed optimization experiment runner with real-time metrics, logging, and checkpointing.

Supports:
- Problems: Sphere, Rastrigin, Rosenbrock
- Algorithms: RandomSearch, GaussianHillClimb
- Real-time JSONL metrics streaming (loss, best_loss, fitness, best_fitness, elapsed_seconds)
- Atomic checkpoint saving (periodic + on SIGTERM) and seamless --resume recovery
- Real-time structured Agent status updates in data/agents/<agent_id>.json
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Dict, Optional
import numpy as np

MONITOR_ROOT = Path(__file__).resolve().parent.parent
if str(MONITOR_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITOR_ROOT))

from monitor.agent_registry import save_agent_state


def evaluate_problem(problem: str, x: np.ndarray) -> float:
    if problem == "Sphere":
        return float(np.sum(x ** 2))
    if problem == "Rastrigin":
        d = x.size
        return float(10.0 * d + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))
    if problem == "Rosenbrock":
        if x.size < 2:
            return float(np.sum(x ** 2))
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))
    raise ValueError(f"Unsupported problem: {problem}")


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def log_line(level: str, msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{ts} | {level:<5} | {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Managed optimization experiment runner")
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", type=str, default="")
    parser.add_argument("--problem", type=str, default="Sphere", choices=["Sphere", "Rastrigin", "Rosenbrock"])
    parser.add_argument("--algorithm", type=str, default="RandomSearch", choices=["RandomSearch", "GaussianHillClimb"])
    parser.add_argument("--dim", type=int, default=5)
    parser.add_argument("--low", type=float, default=-5.12)
    parser.add_argument("--high", type=float, default=5.12)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step-delay", type=float, default=0.02)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--agent-id", type=str, default="agent_opt_01")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_dir: Path = args.exp_dir.resolve()
    exp_dir.mkdir(parents=True, exist_ok=True)

    meta_path = exp_dir / "meta.json"
    state_path = exp_dir / "state.json"
    metrics_path = exp_dir / "metrics.jsonl"
    checkpoint_path = exp_dir / "checkpoint.json"

    stop_requested = False

    def handle_sigterm(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        log_line("WARN", f"收到终止信号 ({signum})，正在保存断点后安全退出...")

    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)

    if args.resume:
        if not meta_path.exists() or not checkpoint_path.exists():
            log_line("ERROR", "断点恢复失败：缺少 meta.json 或 checkpoint.json")
            sys.exit(1)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))

        exp_id = meta["experiment_id"]
        problem = meta["problem"]
        algorithm = meta["algorithm"]
        dim = int(meta["dimension"])
        low = float(meta["lower_bound"])
        high = float(meta["upper_bound"])
        max_iterations = int(meta["max_iterations"])
        seed = int(meta["seed"])
        step_delay = float(meta.get("step_delay", 0.02))
        checkpoint_interval = int(meta.get("checkpoint_interval", 100))
        agent_id = meta.get("agent_id", "agent_opt_01")

        rng = np.random.default_rng(seed)
        rng.bit_generator.state = ckpt["rng_state"]
        start_iter = int(ckpt["iteration"]) + 1
        best_x = np.array(ckpt["best_x"], dtype=np.float64)
        best_loss = float(ckpt["best_loss"])
        improvement_count = int(ckpt["improvement_count"])
        elapsed_offset = float(ckpt["elapsed_seconds"])
        log_line(
            "INFO",
            f"从断点恢复实验 {exp_id}：已恢复至第 {start_iter - 1}/{max_iterations} 步，当前最优 Loss={best_loss:.6f}",
        )
    else:
        exp_id = args.experiment_id or exp_dir.name
        problem = args.problem
        algorithm = args.algorithm
        dim = args.dim
        low = args.low
        high = args.high
        max_iterations = args.iterations
        seed = args.seed
        step_delay = max(0.0, args.step_delay)
        checkpoint_interval = max(10, args.checkpoint_interval)
        agent_id = args.agent_id

        meta = {
            "experiment_id": exp_id,
            "name": f"{problem} · {algorithm} (seed={seed})",
            "problem": problem,
            "algorithm": algorithm,
            "dimension": dim,
            "lower_bound": low,
            "upper_bound": high,
            "max_iterations": max_iterations,
            "seed": seed,
            "step_delay": step_delay,
            "checkpoint_interval": checkpoint_interval,
            "agent_id": agent_id,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pid": os.getpid(),
        }
        atomic_write_json(meta_path, meta)

        rng = np.random.default_rng(seed)
        start_iter = 1
        best_x: Optional[np.ndarray] = None
        best_loss = float("inf")
        improvement_count = 0
        elapsed_offset = 0.0
        log_line(
            "INFO",
            f"启动新实验 {exp_id} | 函数={problem} | 算法={algorithm} | 维度={dim} | 迭代={max_iterations} | 种子={seed}",
        )

    pid = os.getpid()
    t0 = time.perf_counter()

    def write_checkpoint(iteration: int, elapsed: float) -> None:
        if best_x is None:
            return
        ckpt_payload = {
            "experiment_id": exp_id,
            "iteration": iteration,
            "best_loss": best_loss,
            "best_fitness": -best_loss,
            "best_x": [float(v) for v in best_x],
            "improvement_count": improvement_count,
            "elapsed_seconds": elapsed,
            "rng_state": rng.bit_generator.state,
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        atomic_write_json(checkpoint_path, ckpt_payload)

    def sync_agent(status: str, current_iter: int, cur_best: float) -> None:
        pct = (current_iter / max_iterations * 100.0) if max_iterations > 0 else 0.0
        completed = [f"初始化 {problem} ({dim}D) 测试环境与种子 {seed}"]
        if current_iter >= max_iterations // 2:
            completed.append(f"完成 50% 搜索迭代（{max_iterations // 2} 步）")
        if status == "completed":
            completed.append(f"完成全部 {max_iterations} 步优化，最优 Loss={cur_best:.6f}")
        next_steps = (
            []
            if status == "completed"
            else [
                f"继续执行 {algorithm} 搜索至 {max_iterations} 步并定期保存断点",
                "生成最终收敛曲线并与历史实验结果对比",
            ]
        )
        save_agent_state(
            agent_id=agent_id,
            name=f"优化实验 Agent ({agent_id})",
            status=status,
            current_task=(
                f"执行 {problem} / {algorithm} 优化实验 ({current_iter}/{max_iterations}, {pct:.1f}%)"
                if status == "running"
                else f"{problem} / {algorithm} 实验状态: {status}"
            ),
            completed_tasks=completed,
            next_plan=next_steps,
            experiment_id=exp_id,
            pid=pid if status == "running" else None,
            notes=f"当前最优 Loss={cur_best:.6f} | Fitness={-cur_best:.6f}",
        )

    report_stride = max(1, max_iterations // 20)
    last_iter = start_iter - 1
    last_loss = best_loss

    with metrics_path.open("a", encoding="utf-8") as mf:
        for iteration in range(start_iter, max_iterations + 1):
            if stop_requested:
                elapsed = elapsed_offset + (time.perf_counter() - t0)
                write_checkpoint(last_iter, elapsed)
                atomic_write_json(
                    state_path,
                    {
                        "pid": pid,
                        "status": "stopped",
                        "current_iteration": last_iter,
                        "current_loss": last_loss,
                        "best_loss": best_loss,
                        "current_fitness": -last_loss if np.isfinite(last_loss) else None,
                        "best_fitness": -best_loss if np.isfinite(best_loss) else None,
                        "improvement_count": improvement_count,
                        "elapsed_seconds": round(elapsed, 4),
                        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )
                sync_agent("stopped", last_iter, best_loss)
                log_line("INFO", f"已保存断点 (iter={last_iter}) 并安全停止。")
                sys.exit(0)

            if algorithm == "RandomSearch" or best_x is None:
                candidate = rng.uniform(low=low, high=high, size=dim)
            else:
                progress_ratio = iteration / max(1, max_iterations)
                sigma = max(0.03, (high - low) * 0.12 * (1.0 - 0.85 * progress_ratio))
                candidate = np.clip(best_x + rng.normal(0.0, sigma, size=dim), low, high)

            loss = evaluate_problem(problem, candidate)
            fitness = -loss
            improved = loss < best_loss
            if improved:
                best_loss = loss
                best_x = candidate.copy()
                improvement_count += 1

            elapsed = elapsed_offset + (time.perf_counter() - t0)
            last_iter = iteration
            last_loss = loss

            metric_row = {
                "iteration": iteration,
                "loss": round(loss, 8),
                "best_loss": round(best_loss, 8),
                "fitness": round(fitness, 8),
                "best_fitness": round(-best_loss, 8),
                "improved": int(improved),
                "improvement_count": improvement_count,
                "elapsed_seconds": round(elapsed, 4),
            }
            mf.write(json.dumps(metric_row) + "\n")
            if iteration == 1 or iteration % 5 == 0 or iteration == max_iterations:
                mf.flush()

            if iteration == 1 or iteration % 10 == 0 or iteration == max_iterations:
                atomic_write_json(
                    state_path,
                    {
                        "pid": pid,
                        "status": "running",
                        "current_iteration": iteration,
                        "current_loss": round(loss, 8),
                        "best_loss": round(best_loss, 8),
                        "current_fitness": round(fitness, 8),
                        "best_fitness": round(-best_loss, 8),
                        "improvement_count": improvement_count,
                        "elapsed_seconds": round(elapsed, 4),
                        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )

            if iteration % checkpoint_interval == 0 or iteration == max_iterations:
                write_checkpoint(iteration, elapsed)

            if iteration == 1 or iteration % report_stride == 0 or iteration == max_iterations:
                pct = iteration / max_iterations * 100.0
                log_line(
                    "INFO",
                    f"进度 {pct:5.1f}% ({iteration}/{max_iterations}) | Loss={loss:.6f} | BestLoss={best_loss:.6f} | Fitness={-best_loss:.6f} | 改进={improvement_count} | 耗时={elapsed:.2f}s",
                )
                sync_agent("running", iteration, best_loss)

            if step_delay > 0:
                time.sleep(step_delay)

    total_elapsed = elapsed_offset + (time.perf_counter() - t0)
    write_checkpoint(max_iterations, total_elapsed)
    atomic_write_json(
        state_path,
        {
            "pid": pid,
            "status": "completed",
            "current_iteration": max_iterations,
            "current_loss": round(last_loss, 8),
            "best_loss": round(best_loss, 8),
            "current_fitness": round(-last_loss, 8),
            "best_fitness": round(-best_loss, 8),
            "improvement_count": improvement_count,
            "elapsed_seconds": round(total_elapsed, 4),
            "best_solution": [round(float(v), 6) for v in best_x] if best_x is not None else [],
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    sync_agent("completed", max_iterations, best_loss)
    log_line(
        "INFO",
        f"实验完成 {exp_id} | 最优 Loss={best_loss:.6f} | 最优 Fitness={-best_loss:.6f} | 总改进={improvement_count} | 总耗时={total_elapsed:.2f}s",
    )


if __name__ == "__main__":
    main()
