"""Unified experiment discovery, metric streaming parser, and history reader.

Discovers experiments from:
1. Managed live runs in `research_monitor/data/experiments/<run_id>/`
2. Existing workspace runs such as `sphere_random_search/results/result_*.json`
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import psutil

from .config import EXPERIMENTS_DIR, WORKSPACE_ROOT, ensure_directories


def _inspect_pid_status(pid: Optional[int]) -> Optional[str]:
    if not pid:
        return None
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running():
            return None
        status = proc.status()
        if status == psutil.STATUS_ZOMBIE:
            return None
        if status == psutil.STATUS_STOPPED:
            return "paused"
        return "running"
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return None


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_jsonl_tail_and_count(path: Path) -> tuple[Optional[Dict[str, Any]], int]:
    if not path.exists():
        return None, 0
    last_obj: Optional[Dict[str, Any]] = None
    count = 0
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    last_obj = obj
                    count += 1
                except json.JSONDecodeError:
                    continue
    except Exception:
        return None, 0
    return last_obj, count


def _load_managed_experiment(exp_dir: Path) -> Optional[Dict[str, Any]]:
    meta = _read_json(exp_dir / "meta.json")
    if not meta:
        return None

    metrics_file = exp_dir / "metrics.jsonl"
    checkpoint_file = exp_dir / "checkpoint.json"
    log_file = exp_dir / "run.log"
    state_file = exp_dir / "state.json"

    state = _read_json(state_file) or {}
    last_metric, metric_rows = _read_jsonl_tail_and_count(metrics_file)
    checkpoint = _read_json(checkpoint_file)

    pid = state.get("pid") or meta.get("pid")
    live_pid_state = _inspect_pid_status(pid)
    recorded_status = state.get("status") or meta.get("status") or "unknown"

    if live_pid_state in ("running", "paused"):
        effective_status = live_pid_state
    elif recorded_status in ("running", "paused"):
        effective_status = "interrupted"
    else:
        effective_status = recorded_status

    max_iter = int(meta.get("max_iterations") or 0)
    current_iter = int(
        (last_metric or {}).get("iteration")
        or state.get("current_iteration")
        or (checkpoint or {}).get("iteration")
        or 0
    )
    progress = (current_iter / max_iter * 100.0) if max_iter > 0 else 0.0

    best_loss = (
        (last_metric or {}).get("best_loss")
        if last_metric and "best_loss" in last_metric
        else state.get("best_loss")
    )
    current_loss = (
        (last_metric or {}).get("loss")
        if last_metric and "loss" in last_metric
        else state.get("current_loss")
    )
    best_fitness = (
        (last_metric or {}).get("best_fitness")
        if last_metric and "best_fitness" in last_metric
        else state.get("best_fitness")
    )
    current_fitness = (
        (last_metric or {}).get("fitness")
        if last_metric and "fitness" in last_metric
        else state.get("current_fitness")
    )
    elapsed_seconds = float(
        (last_metric or {}).get("elapsed_seconds")
        or state.get("elapsed_seconds")
        or 0.0
    )

    return {
        "experiment_id": meta.get("experiment_id", exp_dir.name),
        "source": "managed",
        "name": meta.get("name", exp_dir.name),
        "algorithm": meta.get("algorithm", "Unknown"),
        "problem": meta.get("problem", "Unknown"),
        "dimension": meta.get("dimension"),
        "seed": meta.get("seed"),
        "status": effective_status,
        "pid": pid if live_pid_state else None,
        "last_pid": pid,
        "current_iteration": current_iter,
        "max_iterations": max_iter,
        "progress_pct": min(100.0, max(0.0, progress)),
        "elapsed_seconds": elapsed_seconds,
        "current_loss": current_loss,
        "best_loss": best_loss,
        "current_fitness": current_fitness,
        "best_fitness": best_fitness,
        "improvement_count": (last_metric or {}).get("improvement_count", state.get("improvement_count")),
        "created_at": meta.get("created_at", ""),
        "updated_at": state.get("updated_at") or meta.get("created_at", ""),
        "has_checkpoint": checkpoint is not None,
        "checkpoint_iteration": (checkpoint or {}).get("iteration"),
        "can_resume": checkpoint is not None and effective_status not in ("running", "paused", "completed"),
        "agent_id": meta.get("agent_id", ""),
        "exp_dir": str(exp_dir),
        "metrics_path": str(metrics_file) if metrics_file.exists() else "",
        "log_path": str(log_file) if log_file.exists() else "",
        "checkpoint_path": str(checkpoint_file) if checkpoint_file.exists() else "",
        "metric_rows": metric_rows,
        "raw_meta": meta,
    }


def _load_sphere_workspace_experiments() -> List[Dict[str, Any]]:
    candidate_dirs = [
        WORKSPACE_ROOT / "examples" / "sphere_optimization" / "results",
        WORKSPACE_ROOT / "sphere_random_search" / "results",
    ]
    results_dir = next((d for d in candidate_dirs if d.exists()), None)
    if results_dir is None:
        return []

    items: List[Dict[str, Any]] = []
    for json_path in sorted(results_dir.glob("result_*.json"), reverse=True):
        data = _read_json(json_path)
        if not data:
            continue
        cfg = data.get("config", {}) or {}
        metrics = data.get("metrics", {}) or {}
        artifacts = data.get("artifacts", {}) or {}
        ts = data.get("timestamp", json_path.stem.replace("result_", ""))
        best_val = metrics.get("best_value")
        init_val = metrics.get("initial_value")
        max_iter = int(cfg.get("max_iterations") or 0)

        items.append(
            {
                "experiment_id": f"sphere_{ts}",
                "source": "sphere_random_search",
                "name": f"Sphere RandomSearch ({ts})",
                "algorithm": cfg.get("algorithm", "RandomSearch"),
                "problem": cfg.get("problem", "Sphere"),
                "dimension": cfg.get("dimension"),
                "seed": cfg.get("seed"),
                "status": "completed",
                "pid": None,
                "last_pid": None,
                "current_iteration": max_iter,
                "max_iterations": max_iter,
                "progress_pct": 100.0,
                "elapsed_seconds": float(metrics.get("elapsed_seconds") or 0.0),
                "current_loss": init_val,
                "best_loss": best_val,
                "current_fitness": (-float(init_val)) if init_val is not None else None,
                "best_fitness": (-float(best_val)) if best_val is not None else None,
                "improvement_count": metrics.get("improvement_count"),
                "created_at": ts,
                "updated_at": ts,
                "has_checkpoint": False,
                "checkpoint_iteration": None,
                "can_resume": False,
                "agent_id": "",
                "exp_dir": str(results_dir.parent),
                "metrics_path": artifacts.get("history_csv", ""),
                "log_path": artifacts.get("log_file", ""),
                "checkpoint_path": "",
                "metric_rows": max_iter,
                "raw_meta": data,
            }
        )
    return items


def list_experiments() -> List[Dict[str, Any]]:
    """Return all discovered experiments sorted by recency."""
    ensure_directories()
    experiments: List[Dict[str, Any]] = []

    for sub in sorted(EXPERIMENTS_DIR.iterdir(), reverse=True):
        if sub.is_dir():
            item = _load_managed_experiment(sub)
            if item:
                experiments.append(item)

    experiments.extend(_load_sphere_workspace_experiments())
    experiments.sort(key=lambda x: str(x.get("updated_at", "")), reverse=True)
    return experiments


def load_experiment_history(exp: Dict[str, Any], max_points: int = 1000) -> pd.DataFrame:
    """Load convergence history DataFrame for an experiment (downsampled if very large)."""
    metrics_path_str = exp.get("metrics_path", "")
    if not metrics_path_str:
        return pd.DataFrame()
    path = Path(metrics_path_str)
    if not path.exists():
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    if path.suffix == ".jsonl":
        try:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except Exception:
            return pd.DataFrame()
    elif path.suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    cur = float(r["current_value"])
                    best = float(r["best_value"])
                    rows.append(
                        {
                            "iteration": int(r["iteration"]),
                            "loss": cur,
                            "best_loss": best,
                            "fitness": -cur,
                            "best_fitness": -best,
                            "elapsed_seconds": float(r["elapsed_seconds"]),
                        }
                    )
        except Exception:
            return pd.DataFrame()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if len(df) > max_points:
        step = max(1, len(df) // max_points)
        sampled = df.iloc[::step].copy()
        if sampled.iloc[-1]["iteration"] != df.iloc[-1]["iteration"]:
            sampled = pd.concat([sampled, df.iloc[[-1]]], ignore_index=True)
        df = sampled
    return df


def read_log_tail(log_path_str: str, max_lines: int = 150) -> Dict[str, Any]:
    """Read tail lines and extract error/warning lines from a log file."""
    if not log_path_str:
        return {"exists": False, "content": "", "errors": [], "total_lines": 0}
    path = Path(log_path_str)
    if not path.exists():
        return {"exists": False, "content": "", "errors": [], "total_lines": 0}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as exc:
        return {"exists": False, "content": f"读取日志失败: {exc}", "errors": [], "total_lines": 0}

    error_keywords = ("ERROR", "Traceback", "Exception", "CRITICAL", "FAILED", "WARNING")
    errors = [ln for ln in lines if any(k in ln for k in error_keywords)]
    tail = lines[-max_lines:]
    return {
        "exists": True,
        "content": "\n".join(tail),
        "errors": errors[-50:],
        "total_lines": len(lines),
    }
