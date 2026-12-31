"""Dynamic tmux Worker session and window lifecycle manager.

Creates and manages independent tmux windows for Antigravity Workers so the
operator can attach to or inspect any Worker terminal in real time while
enforcing max_workers caps and clean dynamic startup/shutdown.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional

from .config import DEFAULT_PATHS, PROJECT_ROOT, ResearchPaths
from .state_store import HybridStateStore, is_pid_alive

DEFAULT_WORKER_TMUX_SESSION = "ai_research_workers"


class TmuxWorkerError(RuntimeError):
    """Raised when tmux worker management encounters an unrecoverable error."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tmux_cmd(args: List[str], socket_path: Optional[Path] = None) -> List[str]:
    tmux_bin = shutil.which("tmux") or "tmux"
    if socket_path is not None:
        return [tmux_bin, "-S", str(socket_path)] + args
    return [tmux_bin] + args


def _run_tmux(args: List[str], socket_path: Optional[Path] = None, timeout: float = 5.0) -> Dict[str, Any]:
    cmd = _tmux_cmd(args, socket_path=socket_path)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr.strip(),
            "cmd": cmd,
        }
    except FileNotFoundError:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": "tmux not installed", "cmd": cmd}
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -2, "stdout": "", "stderr": "tmux timed out", "cmd": cmd}
    except Exception as exc:
        return {"ok": False, "returncode": -3, "stdout": "", "stderr": str(exc), "cmd": cmd}


class TmuxWorkerManager:
    """Spawns, inspects, captures, and stops independent tmux Worker windows."""

    def __init__(
        self,
        store: HybridStateStore,
        *,
        paths: ResearchPaths = DEFAULT_PATHS,
        session_name: str = DEFAULT_WORKER_TMUX_SESSION,
        socket_path: Optional[Path] = None,
        max_workers: int = 2,
    ) -> None:
        self.store = store
        self.paths = paths
        self.session_name = session_name
        self.socket_path = socket_path
        self.max_workers = int(max_workers)

    def _session_exists(self) -> bool:
        res = _run_tmux(["has-session", "-t", self.session_name], socket_path=self.socket_path)
        return bool(res["ok"])

    def list_tmux_windows(self) -> List[Dict[str, Any]]:
        if not self._session_exists():
            return []
        fmt = "#{window_index}\t#{window_name}\t#{pane_id}\t#{pane_pid}\t#{pane_current_command}\t#{pane_dead}"
        res = _run_tmux(
            ["list-windows", "-t", self.session_name, "-F", fmt],
            socket_path=self.socket_path,
        )
        if not res["ok"]:
            return []
        windows: List[Dict[str, Any]] = []
        for line in res["stdout"].splitlines():
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            windows.append(
                {
                    "session": self.session_name,
                    "window_index": parts[0],
                    "window_name": parts[1],
                    "target": f"{self.session_name}:{parts[1]}",
                    "pane_id": parts[2],
                    "pane_pid": int(parts[3]) if parts[3].isdigit() else None,
                    "current_command": parts[4],
                    "dead": parts[5] == "1",
                }
            )
        return windows

    def sync_worker_liveness(self) -> List[Dict[str, Any]]:
        """Reconcile SQLite workers table with actual tmux windows & PIDs."""
        windows = {w["window_name"]: w for w in self.list_tmux_windows()}
        workers = self.store.list_workers(include_stopped=True)
        for w in workers:
            wid = w["worker_id"]
            win_name = w.get("tmux_window") or wid
            status = w.get("status", "stopped")
            if status == "stopped":
                continue
            win = windows.get(win_name)
            pid = w.get("pid")
            if win is None and not is_pid_alive(pid):
                self.store.set_worker_status(wid, "stopped")
            elif win is not None and win.get("dead") and not is_pid_alive(pid):
                self.store.set_worker_status(wid, "stopped")
        return self.store.list_workers(include_stopped=True)

    def active_worker_count(self) -> int:
        workers = self.sync_worker_liveness()
        return sum(1 for w in workers if w["status"] not in {"stopped", "stopping"})

    def spawn_worker(
        self,
        worker_id: str,
        *,
        name: Optional[str] = None,
        role_affinity: str = "general",
        model: Optional[str] = None,
        poll_interval: float = 1.0,
    ) -> Dict[str, Any]:
        """Dynamically create an independent tmux window running `worker_daemon`."""
        cleaned_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in worker_id.strip())
        if not cleaned_id:
            raise TmuxWorkerError("worker_id cannot be empty")

        self.sync_worker_liveness()
        existing = self.store.get_worker(cleaned_id)
        if existing and existing["status"] not in {"stopped"}:
            # Check if window is alive
            wins = {w["window_name"]: w for w in self.list_tmux_windows()}
            if cleaned_id in wins and not wins[cleaned_id]["dead"]:
                return existing

        active_cnt = self.active_worker_count()
        if active_cnt >= self.max_workers:
            raise TmuxWorkerError(
                f"Worker cap reached: active_workers={active_cnt} >= max_workers={self.max_workers}. "
                f"Stop an existing worker before spawning '{cleaned_id}'."
            )

        log_dir = self.paths.agy_logs_dir / "workers"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{cleaned_id}.log"
        ws_dir = self.paths.workspaces_dir / f"worker_{cleaned_id}"
        ws_dir.mkdir(parents=True, exist_ok=True)

        py_exe = str(self.paths.venv_python) if self.paths.venv_python.exists() else (shutil.which("python3") or "python3")
        eff_model = model or os.environ.get("RESEARCH_AGY_MODEL", "gemini-helium-low")
        tmux_target = f"{self.session_name}:{cleaned_id}"
        display_name = name or f"Antigravity Worker ({cleaned_id})"

        daemon_cmd_parts = [
            py_exe,
            "-u",
            "-m",
            "research_system.worker_daemon",
            "--worker-id",
            cleaned_id,
            "--name",
            display_name,
            "--role-affinity",
            role_affinity,
            "--db-path",
            str(self.store.db_path),
            "--data-dir",
            str(self.paths.data_dir),
            "--monitor-data-dir",
            str(self.paths.monitor_data_dir),
            "--tmux-session",
            self.session_name,
            "--tmux-window",
            cleaned_id,
            "--workspace-dir",
            str(ws_dir),
            "--log-path",
            str(log_path),
            "--model",
            eff_model,
            "--poll-interval",
            str(poll_interval),
        ]
        shell_cmd = f"cd {shlex.quote(str(PROJECT_ROOT))} && " + " ".join(
            shlex.quote(p) for p in daemon_cmd_parts
        )

        # Register before launch so UI immediately sees starting worker
        self.store.upsert_worker(
            worker_id=cleaned_id,
            name=display_name,
            role_affinity=role_affinity,
            tmux_session=self.session_name,
            tmux_window=cleaned_id,
            tmux_target=tmux_target,
            pid=None,
            status="starting",
            workspace_dir=str(ws_dir),
            log_path=str(log_path),
        )

        if not self._session_exists():
            res = _run_tmux(
                [
                    "new-session",
                    "-d",
                    "-s",
                    self.session_name,
                    "-n",
                    cleaned_id,
                    "-c",
                    str(PROJECT_ROOT),
                    shell_cmd,
                ],
                socket_path=self.socket_path,
            )
            if not res["ok"]:
                self.store.set_worker_status(cleaned_id, "stopped")
                raise TmuxWorkerError(f"Failed to create tmux session '{self.session_name}': {res['stderr']}")
            # Keep pane open on crash briefly if needed? Prefer remain-on-exit off for clean close, log file captures all output.
        else:
            existing_wins = {w["window_name"]: w for w in self.list_tmux_windows()}
            if cleaned_id in existing_wins:
                _run_tmux(["kill-window", "-t", tmux_target], socket_path=self.socket_path)
            res = _run_tmux(
                [
                    "new-window",
                    "-d",
                    "-t",
                    self.session_name,
                    "-n",
                    cleaned_id,
                    "-c",
                    str(PROJECT_ROOT),
                    shell_cmd,
                ],
                socket_path=self.socket_path,
            )
            if not res["ok"]:
                self.store.set_worker_status(cleaned_id, "stopped")
                raise TmuxWorkerError(f"Failed to create tmux window '{tmux_target}': {res['stderr']}")

        # Wait briefly for worker_daemon to register PID & idle status
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            rec = self.store.get_worker(cleaned_id)
            if rec and rec.get("status") in {"idle", "busy"} and rec.get("pid"):
                return rec
            time.sleep(0.2)

        return self.store.get_worker(cleaned_id) or {}

    def stop_worker(self, worker_id: str, force: bool = False) -> Dict[str, Any]:
        """Gracefully signal a Worker to stop and close its tmux window."""
        rec = self.store.get_worker(worker_id)
        if not rec:
            return {"ok": False, "worker_id": worker_id, "message": f"Worker '{worker_id}' not found"}

        self.store.set_worker_status(worker_id, "stopping")
        tmux_target = rec.get("tmux_target") or f"{self.session_name}:{worker_id}"

        if not force:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                cur = self.store.get_worker(worker_id)
                if cur and cur.get("status") == "stopped":
                    break
                time.sleep(0.2)

        # Ensure tmux window is closed
        _run_tmux(["kill-window", "-t", tmux_target], socket_path=self.socket_path)
        self.store.set_worker_status(worker_id, "stopped")
        self.store.recover_orphaned_tasks()

        # Also update research_monitor agent file
        agent_file = self.paths.monitor_agents_dir / f"{worker_id}.json"
        if agent_file.exists():
            try:
                import json

                data = json.loads(agent_file.read_text(encoding="utf-8"))
                data["status"] = "stopped"
                data["pid"] = None
                data["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                agent_file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except Exception:
                pass

        return {"ok": True, "worker_id": worker_id, "tmux_target": tmux_target, "status": "stopped"}

    def stop_all_workers(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for w in self.store.list_workers(include_stopped=False):
            results.append(self.stop_worker(w["worker_id"]))
        if self._session_exists():
            _run_tmux(["kill-session", "-t", self.session_name], socket_path=self.socket_path)
        return results

    def capture_worker_output(self, worker_id: str, lines: int = 80) -> Dict[str, Any]:
        """Capture live terminal output from the Worker's tmux pane (with log fallback)."""
        rec = self.store.get_worker(worker_id)
        if not rec:
            return {"ok": False, "output": "", "source": "none", "error": f"Worker '{worker_id}' not found"}
        target = rec.get("tmux_target") or f"{self.session_name}:{worker_id}"
        res = _run_tmux(
            ["capture-pane", "-p", "-J", "-t", target, "-S", f"-{max(20, int(lines))}"],
            socket_path=self.socket_path,
        )
        if res["ok"]:
            return {"ok": True, "output": res["stdout"], "source": "tmux", "target": target, "error": ""}

        # Fallback to persistent worker log file if window closed
        log_path = Path(str(rec.get("log_path", "")))
        if log_path.is_file():
            content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return {
                "ok": True,
                "output": "\n".join(content[-lines:]),
                "source": "log_file",
                "target": target,
                "error": "",
            }
        return {"ok": False, "output": "", "source": "none", "target": target, "error": res["stderr"]}

    def attach_command(self, worker_id: Optional[str] = None) -> str:
        prefix = f"tmux -S {shlex.quote(str(self.socket_path))} " if self.socket_path else "tmux "
        if worker_id:
            return f"{prefix}attach -t {shlex.quote(self.session_name)} \\; select-window -t {shlex.quote(worker_id)}"
        return f"{prefix}attach -t {shlex.quote(self.session_name)}"
