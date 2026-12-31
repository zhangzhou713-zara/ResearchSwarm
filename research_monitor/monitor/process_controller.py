"""Safe process lifecycle control: start, pause, resume, stop, and checkpoint resume."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
from typing import Any, Dict, Optional
import psutil

from .config import EXPERIMENTS_DIR, LOG_ARCHIVES_DIR, SCRIPTS_DIR, VENV_PYTHON, ensure_directories


def _update_state_file(exp_dir: Path, updates: Dict[str, Any]) -> None:
    state_file = exp_dir / "state.json"
    state: Dict[str, Any] = {}
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            state = {}
    state.update(updates)
    state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = exp_dir / ".state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(state_file)


def _append_log(exp_dir: Path, message: str) -> None:
    log_file = exp_dir / "run.log"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_file.open("a", encoding="utf-8") as f:
        f.write(f"{ts} | CTRL  | {message}\n")


def start_experiment(
    problem: str = "Sphere",
    algorithm: str = "RandomSearch",
    dimension: int = 5,
    max_iterations: int = 2000,
    seed: int = 42,
    step_delay: float = 0.02,
    checkpoint_interval: int = 100,
    agent_id: str = "agent_opt_01",
    resume_experiment_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Start a new managed experiment or resume one from checkpoint."""
    ensure_directories()
    runner_script = SCRIPTS_DIR / "demo_experiment_runner.py"
    if not runner_script.exists():
        return {"ok": False, "message": f"找不到实验运行脚本: {runner_script}"}

    if resume_experiment_id:
        exp_id = resume_experiment_id
        exp_dir = EXPERIMENTS_DIR / exp_id
        if not (exp_dir / "checkpoint.json").exists():
            return {"ok": False, "message": f"实验 {exp_id} 不存在可用断点文件 checkpoint.json"}
        cmd = [
            str(VENV_PYTHON),
            str(runner_script),
            "--exp-dir",
            str(exp_dir),
            "--resume",
        ]
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_id = f"exp_{problem.lower()}_{algorithm.lower()}_{ts}"
        exp_dir = EXPERIMENTS_DIR / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(VENV_PYTHON),
            str(runner_script),
            "--exp-dir",
            str(exp_dir),
            "--experiment-id",
            exp_id,
            "--problem",
            problem,
            "--algorithm",
            algorithm,
            "--dim",
            str(dimension),
            "--iterations",
            str(max_iterations),
            "--seed",
            str(seed),
            "--step-delay",
            str(step_delay),
            "--checkpoint-interval",
            str(checkpoint_interval),
            "--agent-id",
            agent_id,
        ]

    log_file = exp_dir / "run.log"
    with log_file.open("a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            cwd=str(exp_dir),
            start_new_session=True,
        )

    _update_state_file(exp_dir, {"pid": proc.pid, "status": "running"})
    action_label = "从断点恢复启动" if resume_experiment_id else "新建并启动"
    _append_log(exp_dir, f"{action_label}实验进程 PID={proc.pid}")
    return {"ok": True, "experiment_id": exp_id, "pid": proc.pid, "message": f"已启动实验 {exp_id} (PID={proc.pid})"}


def pause_experiment(exp_dir_str: str, pid: int) -> Dict[str, Any]:
    """Pause a running managed experiment via SIGSTOP."""
    exp_dir = Path(exp_dir_str)
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running():
            return {"ok": False, "message": f"进程 PID={pid} 已不在运行"}
        os.kill(int(pid), signal.SIGSTOP)
        _update_state_file(exp_dir, {"status": "paused", "pid": int(pid)})
        _append_log(exp_dir, f"已向进程 PID={pid} 发送 SIGSTOP 暂停信号")
        return {"ok": True, "message": f"已暂停进程 PID={pid}"}
    except Exception as exc:
        return {"ok": False, "message": f"暂停失败 (PID={pid}): {exc}"}


def resume_experiment_process(exp_dir_str: str, pid: int) -> Dict[str, Any]:
    """Resume a paused managed experiment via SIGCONT."""
    exp_dir = Path(exp_dir_str)
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running():
            return {"ok": False, "message": f"进程 PID={pid} 已不存在，可使用断点恢复"}
        os.kill(int(pid), signal.SIGCONT)
        _update_state_file(exp_dir, {"status": "running", "pid": int(pid)})
        _append_log(exp_dir, f"已向进程 PID={pid} 发送 SIGCONT 恢复信号")
        return {"ok": True, "message": f"已恢复进程 PID={pid}"}
    except Exception as exc:
        return {"ok": False, "message": f"恢复失败 (PID={pid}): {exc}"}


def stop_experiment_process(
    exp_dir_str: str,
    pid: int,
    force: bool = False,
) -> Dict[str, Any]:
    """Terminate a managed experiment process (must only be called after human confirmation)."""
    exp_dir = Path(exp_dir_str)
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running():
            _update_state_file(exp_dir, {"status": "stopped"})
            return {"ok": True, "message": f"进程 PID={pid} 已结束"}

        # If paused, wake it up so SIGTERM can trigger graceful checkpoint save
        if proc.status() == psutil.STATUS_STOPPED:
            os.kill(int(pid), signal.SIGCONT)

        sig = signal.SIGKILL if force else signal.SIGTERM
        os.kill(int(pid), sig)
        try:
            proc.wait(timeout=3.0)
        except psutil.TimeoutExpired:
            if not force:
                os.kill(int(pid), signal.SIGKILL)
                proc.wait(timeout=2.0)

        _update_state_file(exp_dir, {"status": "stopped"})
        _append_log(exp_dir, f"人工确认后已终止进程 PID={pid} (force={force})")
        return {"ok": True, "message": f"已终止进程 PID={pid}"}
    except psutil.NoSuchProcess:
        _update_state_file(exp_dir, {"status": "stopped"})
        return {"ok": True, "message": f"进程 PID={pid} 已结束"}
    except Exception as exc:
        return {"ok": False, "message": f"终止进程失败 (PID={pid}): {exc}"}


def archive_log_snapshot(label: str, content: str) -> Path:
    """Save a timestamped historical log snapshot inside data/log_archives/."""
    ensure_directories()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in label)[:48]
    out_path = LOG_ARCHIVES_DIR / f"{ts}_{safe_label or 'snapshot'}.log"
    out_path.write_text(content, encoding="utf-8")
    return out_path
