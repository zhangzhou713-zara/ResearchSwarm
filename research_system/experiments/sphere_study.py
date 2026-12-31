"""Controlled 30-run comparative & ablation study extending `sphere_random_search`.

Executes each run inside its own short-lived Python subprocess (`--single-run`),
streaming standard `research_monitor` files (`meta.json`, `state.json`,
`metrics.jsonl`, `checkpoint.json`, `run.log`) to `paths.monitor_experiments_dir / run_id`.
Sets `pid: None` in BOTH `meta.json` and `state.json` upon completion so
`research_monitor/monitor/experiment_store.py` reports `status="completed"`.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional

from research_system.config import (
    DEFAULT_BUDGET,
    DEFAULT_PATHS,
    ResearchBudgetConfig,
    ResearchPaths,
    ensure_directories,
)

DEFAULT_STUDY_CONFIG: Dict[str, Any] = {
    "study_id": "sphere_extension_v1",
    "reference_baseline": "sphere_random_search",
    "dimension": 5,
    "lower_bound": -5.12,
    "upper_bound": 5.12,
    "evaluation_budget": 1000,
    "seeds": [42, 43, 44, 45, 46],
    "problems": {
        "Sphere": [
            "RandomSearch",
            "GaussianHillClimb_LinearDecay",
            "GaussianHillClimb_FixedSigma",
            "OnePlusOneES_1FifthRestart",
        ],
        "Rastrigin": [
            "RandomSearch",
            "OnePlusOneES_1FifthRestart",
        ],
    },
    "planned_total_runs": 30,
}


class BudgetExceededError(RuntimeError):
    """Raised when planned experiments would exceed ResearchBudgetConfig caps."""


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_run_id(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw.strip())


def _load_study_optimizers(study_dir: Path) -> Any:
    """Dynamically load `candidate_optimizers.py` from the given study directory."""
    candidate_file = (study_dir / "candidate_optimizers.py").resolve()
    if not candidate_file.exists():
        raise FileNotFoundError(f"Missing candidate_optimizers.py in {study_dir}")

    module_name = f"_sphere_study_optimizers_{hashlib.sha256(str(candidate_file).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, str(candidate_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {candidate_file}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _execute_single_run(
    *,
    exp_dir: Path,
    run_id: str,
    cycle_id: str,
    problem: str,
    algorithm: str,
    dimension: int,
    low: float,
    high: float,
    max_iterations: int,
    seed: int,
    study_dir: Path,
    agent_id: str = "agent_experiment",
) -> Dict[str, Any]:
    """Execute one deterministic optimization run inside the current subprocess."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    meta_path = exp_dir / "meta.json"
    state_path = exp_dir / "state.json"
    metrics_path = exp_dir / "metrics.jsonl"
    checkpoint_path = exp_dir / "checkpoint.json"
    log_path = exp_dir / "run.log"

    pid = os.getpid()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_payload: Dict[str, Any] = {
        "experiment_id": run_id,
        "cycle_id": cycle_id,
        "name": f"{problem} · {algorithm} (seed={seed})",
        "problem": problem,
        "algorithm": algorithm,
        "dimension": dimension,
        "lower_bound": low,
        "upper_bound": high,
        "max_iterations": max_iterations,
        "seed": seed,
        "agent_id": agent_id,
        "created_at": now_str,
        "pid": pid,
        "status": "running",
    }
    _atomic_write_json(meta_path, meta_payload)
    _atomic_write_json(
        state_path,
        {
            "pid": pid,
            "status": "running",
            "current_iteration": 0,
            "current_loss": None,
            "best_loss": None,
            "current_fitness": None,
            "best_fitness": None,
            "improvement_count": 0,
            "elapsed_seconds": 0.0,
            "updated_at": now_str,
        },
    )

    optimizers_mod = _load_study_optimizers(study_dir)
    optimizer = optimizers_mod.create_optimizer(
        algorithm,
        problem=problem,
        dimension=dimension,
        lower_bound=low,
        upper_bound=high,
        max_iterations=max_iterations,
        seed=seed,
    )

    report_stride = max(1, max_iterations // 4)
    state_stride = max(1, max_iterations // 5)
    last_loss = float("nan")

    with (
        log_path.open("w", encoding="utf-8") as lf,
        metrics_path.open("w", encoding="utf-8") as mf,
    ):
        def log_line(level: str, msg: str) -> None:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            lf.write(f"{ts} | {level:<5} | {msg}\n")
            lf.flush()

        log_line(
            "INFO",
            f"Start run {run_id} | cycle={cycle_id} | problem={problem} | algorithm={algorithm} "
            f"| dim={dimension} | bounds=[{low}, {high}] | iters={max_iterations} | seed={seed}",
        )

        def on_step(step: Any) -> None:
            nonlocal last_loss
            last_loss = float(step.loss)
            row = {
                "iteration": int(step.iteration),
                "loss": float(step.loss),
                "best_loss": float(step.best_loss),
                "fitness": float(step.fitness),
                "best_fitness": float(step.best_fitness),
                "improved": int(bool(step.improved)),
                "improvement_count": int(step.improvement_count),
                "elapsed_seconds": round(float(step.elapsed_seconds), 6),
            }
            for k in ("loss", "best_loss", "fitness", "best_fitness", "elapsed_seconds"):
                if not math.isfinite(row[k]):
                    raise ValueError(f"Non-finite metric '{k}={row[k]}' at iteration {step.iteration}")
            mf.write(json.dumps(row) + "\n")

            if step.iteration == 1 or step.iteration % state_stride == 0:
                _atomic_write_json(
                    state_path,
                    {
                        "pid": pid,
                        "status": "running",
                        "current_iteration": int(step.iteration),
                        "current_loss": float(step.loss),
                        "best_loss": float(step.best_loss),
                        "current_fitness": float(step.fitness),
                        "best_fitness": float(step.best_fitness),
                        "improvement_count": int(step.improvement_count),
                        "elapsed_seconds": round(float(step.elapsed_seconds), 6),
                        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )
            if step.iteration == 1 or step.iteration % report_stride == 0 or step.iteration == max_iterations:
                pct = step.iteration / max_iterations * 100.0
                log_line(
                    "INFO",
                    f"Progress {pct:5.1f}% ({step.iteration}/{max_iterations}) | "
                    f"Loss={step.loss:.6g} | BestLoss={step.best_loss:.6g} | "
                    f"Improvements={step.improvement_count}",
                )

        summary = optimizer.run(step_callback=on_step)
        mf.flush()

        finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _atomic_write_json(
            checkpoint_path,
            {
                "experiment_id": run_id,
                "iteration": int(summary.max_iterations),
                "best_loss": float(summary.best_loss),
                "best_fitness": float(-summary.best_loss),
                "best_x": [float(v) for v in summary.best_solution],
                "improvement_count": int(summary.improvement_count),
                "elapsed_seconds": round(float(summary.elapsed_seconds), 6),
                "saved_at": finished_at,
            },
        )

        # CRITICAL: clear `pid` to None in BOTH meta.json and state.json upon completion
        # so research_monitor/monitor/experiment_store.py reports status="completed".
        _atomic_write_json(
            state_path,
            {
                "pid": None,
                "status": "completed",
                "current_iteration": int(summary.max_iterations),
                "current_loss": float(last_loss),
                "best_loss": float(summary.best_loss),
                "current_fitness": float(-last_loss),
                "best_fitness": float(-summary.best_loss),
                "improvement_count": int(summary.improvement_count),
                "elapsed_seconds": round(float(summary.elapsed_seconds), 6),
                "best_solution": [float(v) for v in summary.best_solution],
                "updated_at": finished_at,
            },
        )
        meta_payload["pid"] = None
        meta_payload["status"] = "completed"
        meta_payload["completed_at"] = finished_at
        _atomic_write_json(meta_path, meta_payload)

        log_line(
            "INFO",
            f"Completed {run_id} | BestLoss={summary.best_loss:.6g} | "
            f"InitialLoss={summary.initial_loss:.6g} | Improvements={summary.improvement_count} | "
            f"Elapsed={summary.elapsed_seconds:.4f}s",
        )

    return {
        "run_id": run_id,
        "cycle_id": cycle_id,
        "problem": problem,
        "algorithm": algorithm,
        "dimension": dimension,
        "lower_bound": low,
        "upper_bound": high,
        "max_iterations": max_iterations,
        "seed": seed,
        "status": "completed",
        "initial_loss": float(summary.initial_loss),
        "best_loss": float(summary.best_loss),
        "best_fitness": float(-summary.best_loss),
        "improvement_count": int(summary.improvement_count),
        "elapsed_seconds": round(float(summary.elapsed_seconds), 6),
        "exp_dir": str(exp_dir),
        "meta_path": str(meta_path),
        "state_path": str(state_path),
        "metrics_path": str(metrics_path),
        "checkpoint_path": str(checkpoint_path),
        "log_path": str(log_path),
        "metrics_sha256": _sha256_file(metrics_path),
    }


def _record_run_in_registry(registry: Any, run_info: Dict[str, Any]) -> None:
    """Invoke `registry.record_experiment_run` cleanly across compatible signatures."""
    if registry is None:
        return
    fn = getattr(registry, "record_experiment_run", None)
    if fn is None:
        return
    run_dir = Path(run_info["exp_dir"])
    extra_fields = {
        "max_iterations": run_info["max_iterations"],
        "lower_bound": run_info["lower_bound"],
        "upper_bound": run_info["upper_bound"],
        "initial_loss": run_info["initial_loss"],
        "best_loss": run_info["best_loss"],
        "best_fitness": run_info["best_fitness"],
        "improvement_count": run_info["improvement_count"],
        "elapsed_seconds": run_info["elapsed_seconds"],
    }
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if "run_dir" in params:
            kwargs: Dict[str, Any] = {
                "run_id": run_info["run_id"],
                "cycle_id": run_info["cycle_id"],
                "role": "experiment",
                "problem": run_info["problem"],
                "algorithm": run_info["algorithm"],
                "dimension": run_info["dimension"],
                "seed": run_info["seed"],
                "status": run_info["status"],
                "run_dir": run_dir,
            }
            if "extra" in params:
                kwargs["extra"] = extra_fields
            fn(**kwargs)
            return
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            fn(**run_info)
            return
        accepted = {k: v for k, v in run_info.items() if k in params}
        if "role" in params and "role" not in accepted:
            accepted["role"] = "experiment"
        if "experiment_id" in params and "experiment_id" not in accepted:
            accepted["experiment_id"] = run_info["run_id"]
        fn(**accepted)
    except (TypeError, ValueError):
        fn(
            run_id=run_info["run_id"],
            cycle_id=run_info["cycle_id"],
            role="experiment",
            problem=run_info["problem"],
            algorithm=run_info["algorithm"],
            dimension=run_info["dimension"],
            seed=run_info["seed"],
            status=run_info["status"],
            run_dir=run_dir,
            extra=extra_fields,
        )


def _count_existing_cycle_runs(registry: Any, cycle_id: str) -> int:
    if registry is None:
        return 0
    for attr in ("list_experiment_runs", "list_runs"):
        fn = getattr(registry, attr, None)
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                if "cycle_id" in sig.parameters:
                    return len(fn(cycle_id=cycle_id))
                items = fn()
                return sum(1 for r in items if isinstance(r, dict) and r.get("cycle_id") == cycle_id)
            except Exception:
                return 0
    return 0


def run_sphere_study(
    paths: ResearchPaths = DEFAULT_PATHS,
    cycle_id: str = "cycle_001",
    registry: Any = None,
    budget: ResearchBudgetConfig = DEFAULT_BUDGET,
    study_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> Dict[str, Any]:
    """Execute the 30-run controlled comparative & ablation study via subprocesses."""
    ensure_directories(paths)
    resolved_study_dir = (study_dir or paths.sphere_extension_dir).resolve()
    cfg_path = resolved_study_dir / "study_config.json"
    if cfg_path.exists():
        study_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        study_cfg = dict(DEFAULT_STUDY_CONFIG)

    dimension = int(study_cfg.get("dimension", 5))
    lower_bound = float(study_cfg.get("lower_bound", -5.12))
    upper_bound = float(study_cfg.get("upper_bound", 5.12))
    eval_budget = int(study_cfg.get("evaluation_budget", 1000))
    seeds = [int(s) for s in study_cfg.get("seeds", [42, 43, 44, 45, 46])]
    problems_map: Dict[str, List[str]] = study_cfg.get("problems", DEFAULT_STUDY_CONFIG["problems"])

    if eval_budget > budget.max_iterations_per_exp:
        raise BudgetExceededError(
            f"Study evaluation_budget ({eval_budget}) exceeds budget.max_iterations_per_exp ({budget.max_iterations_per_exp})."
        )

    plan: List[Dict[str, Any]] = []
    for problem, algorithms in problems_map.items():
        for algorithm in algorithms:
            for seed in seeds:
                raw_id = f"{cycle_id}__{problem.lower()}__{algorithm}__s{seed}"
                run_id = _safe_run_id(raw_id)
                plan.append(
                    {
                        "run_id": run_id,
                        "problem": problem,
                        "algorithm": algorithm,
                        "seed": seed,
                    }
                )

    existing_runs = _count_existing_cycle_runs(registry, cycle_id)
    if existing_runs + len(plan) > budget.max_exp_runs:
        raise BudgetExceededError(
            f"Planned runs ({len(plan)}) + existing ({existing_runs}) exceed budget.max_exp_runs ({budget.max_exp_runs})."
        )

    python_exe = str(paths.venv_python if paths.venv_python.exists() else sys.executable)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    proj_root_str = str(paths.project_root)
    env["PYTHONPATH"] = f"{proj_root_str}{os.pathsep}{existing_pp}" if existing_pp else proj_root_str

    runs_out: List[Dict[str, Any]] = []
    run_hashes: Dict[str, str] = {}
    failed_runs: List[Dict[str, Any]] = []
    total_runs = len(plan)

    for idx, item in enumerate(plan, start=1):
        run_id = item["run_id"]
        exp_dir = (paths.monitor_experiments_dir / run_id).resolve()
        cmd = [
            python_exe,
            "-m",
            "research_system.experiments.sphere_study",
            "--single-run",
            "--exp-dir",
            str(exp_dir),
            "--run-id",
            run_id,
            "--cycle-id",
            cycle_id,
            "--problem",
            item["problem"],
            "--algorithm",
            item["algorithm"],
            "--dim",
            str(dimension),
            "--low",
            str(lower_bound),
            "--high",
            str(upper_bound),
            "--iterations",
            str(eval_budget),
            "--seed",
            str(item["seed"]),
            "--study-dir",
            str(resolved_study_dir),
        ]
        per_run_timeout = max(30.0, min(120.0, budget.max_wall_time_seconds / 2.0))
        proc = subprocess.run(
            cmd,
            cwd=proj_root_str,
            env=env,
            capture_output=True,
            text=True,
            timeout=per_run_timeout,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or proc.stdout.strip() or f"Exit code {proc.returncode}"
            failed_runs.append({"run_id": run_id, "error": err_msg})
            raise RuntimeError(f"Experiment subprocess failed for {run_id}: {err_msg}")

        run_summary = json.loads(proc.stdout.strip().splitlines()[-1])

        # Double-check experiment_store.py compatibility invariant
        meta_data = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
        state_data = json.loads((exp_dir / "state.json").read_text(encoding="utf-8"))
        if meta_data.get("pid") is not None or state_data.get("pid") is not None:
            raise AssertionError(f"Completed run {run_id} retained non-null pid")
        if state_data.get("status") != "completed":
            raise AssertionError(f"Completed run {run_id} has status={state_data.get('status')}")

        runs_out.append(run_summary)
        run_hashes[run_id] = run_summary["metrics_sha256"]
        _record_run_in_registry(registry, run_summary)

        if progress_callback is not None:
            progress_callback(run_id, idx, total_runs)

    return {
        "cycle_id": cycle_id,
        "study_id": study_cfg.get("study_id", "sphere_extension_v1"),
        "study_dir": str(resolved_study_dir),
        "study_config": study_cfg,
        "dimension": dimension,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "evaluation_budget": eval_budget,
        "seeds": seeds,
        "total_runs": total_runs,
        "completed_runs": len(runs_out),
        "failed_runs": len(failed_runs),
        "failed_run_details": failed_runs,
        "runs": runs_out,
        "run_hashes": run_hashes,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled Sphere/Rastrigin comparative study runner")
    parser.add_argument("--single-run", action="store_true", help="Execute a single experiment subprocess")
    parser.add_argument("--exp-dir", type=Path)
    parser.add_argument("--run-id", type=str)
    parser.add_argument("--cycle-id", type=str, default="cycle_001")
    parser.add_argument("--problem", type=str, default="Sphere")
    parser.add_argument("--algorithm", type=str, default="RandomSearch")
    parser.add_argument("--dim", type=int, default=5)
    parser.add_argument("--low", type=float, default=-5.12)
    parser.add_argument("--high", type=float, default=5.12)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_PATHS.sphere_extension_dir)
    parser.add_argument("--agent-id", type=str, default="agent_experiment")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.single_run:
        if not args.exp_dir or not args.run_id:
            raise SystemExit("--exp-dir and --run-id are required with --single-run")
        result = _execute_single_run(
            exp_dir=args.exp_dir.resolve(),
            run_id=args.run_id,
            cycle_id=args.cycle_id,
            problem=args.problem,
            algorithm=args.algorithm,
            dimension=args.dim,
            low=args.low,
            high=args.high,
            max_iterations=args.iterations,
            seed=args.seed,
            study_dir=args.study_dir.resolve(),
            agent_id=args.agent_id,
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)
    else:
        summary = run_sphere_study(
            paths=DEFAULT_PATHS,
            cycle_id=args.cycle_id,
            registry=None,
            budget=DEFAULT_BUDGET,
            study_dir=args.study_dir.resolve(),
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
