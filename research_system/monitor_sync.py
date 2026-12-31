"""Synchronizes research_system 7-role state, logs, and notes with research_monitor."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from .config import DEFAULT_PATHS, ROLE_ORDER, ResearchPaths, get_role_spec
from .task_queue import TaskRecord


def _monitor_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class MonitorSync:
    """Backward-compatible writer into `research_monitor/data/`."""

    def __init__(self, paths: ResearchPaths = DEFAULT_PATHS) -> None:
        self.paths = paths
        self.agents_dir = paths.monitor_agents_dir.resolve()
        self.notes_path = paths.monitor_notes_path.resolve()
        self.log_archives_dir = paths.monitor_log_archives_dir.resolve()
        self.agents_dir.mkdir(parents=True, exist_ok=True)
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_archives_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _locked(self, lock_path: Path) -> Iterator[None]:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def sync_role_state(
        self,
        role: str,
        *,
        status: str,
        current_task: str = "",
        completed_tasks: Optional[Sequence[str]] = None,
        next_plan: Optional[Sequence[str]] = None,
        progress: float = 0.0,
        last_message: str = "",
        experiment_id: str = "",
        pid: Optional[int] = None,
        notes: str = "",
        cycle_id: str = "",
        agy_conversation_id: str = "",
        dispatch_backend: str = "local_deterministic",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically write `<monitor_agents_dir>/agent_<role>.json` compatible with `agent_registry.py`."""
        role_spec = get_role_spec(role)
        target = self.agents_dir / f"{role_spec.monitor_agent_id}.json"
        lock_path = self.agents_dir / f".{role_spec.monitor_agent_id}.json.lock"

        extra_payload: Dict[str, Any] = {
            "cycle_id": cycle_id,
            "agy_conversation_id": agy_conversation_id,
            "dispatch_backend": dispatch_backend,
            "agy_agent_name": role_spec.agy_agent_name,
            "read_only": role_spec.read_only,
        }
        if extra:
            extra_payload.update(extra)

        clamped_progress = round(min(100.0, max(0.0, float(progress))), 2)
        payload: Dict[str, Any] = {
            "agent_id": role_spec.monitor_agent_id,
            "name": role_spec.display_name,
            "role": role_spec.role,
            "status": (status or "idle").strip(),
            "current_task": (current_task or "").strip(),
            "completed_tasks": [str(t).strip() for t in (completed_tasks or []) if str(t).strip()],
            "next_plan": [str(t).strip() for t in (next_plan or []) if str(t).strip()],
            "progress": clamped_progress,
            "last_message": (last_message or "").strip(),
            "tmux_session": "",
            "experiment_id": (experiment_id or "").strip(),
            "pid": pid,
            "notes": (notes or "").strip(),
            "updated_at": _monitor_timestamp(),
            "extra": extra_payload,
        }

        with self._locked(lock_path):
            tmp = self.agents_dir / f".{role_spec.monitor_agent_id}.{os.getpid()}.tmp"
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, target)
        return target

    def sync_all_roles(
        self,
        cycle_id: str,
        tasks: Sequence[TaskRecord],
        *,
        active_role: Optional[str] = None,
        cycle_status: str = "running",
        dispatch_backend: str = "local_deterministic",
        last_messages: Optional[Dict[str, str]] = None,
        experiment_id: str = "",
    ) -> List[Path]:
        """Sync all 7 role files (`agent_pi.json` ... `agent_reviewer.json`) from cycle tasks."""
        written: List[Path] = []
        by_role: Dict[str, List[TaskRecord]] = {r: [] for r in ROLE_ORDER}
        for t in tasks:
            if t.cycle_id == cycle_id and t.role in by_role:
                by_role[t.role].append(t)

        for role in ROLE_ORDER:
            role_tasks = by_role[role]
            done = [f"{t.stage}: {t.title}" for t in role_tasks if t.status == "completed"]
            running = [t for t in role_tasks if t.status == "running"]
            blocked = [t for t in role_tasks if t.status == "blocked_human"]
            failed = [t for t in role_tasks if t.status in {"failed", "aborted"}]
            queued = [t for t in role_tasks if t.status in {"pending", "queued", "retry_scheduled", "waiting_review"}]

            total = len(role_tasks)
            progress = (len(done) / total * 100.0) if total > 0 else 0.0

            conv_id = ""
            backend = dispatch_backend
            for t in reversed(role_tasks):
                if t.agy_conversation_id:
                    conv_id = t.agy_conversation_id
                if t.dispatch_backend:
                    backend = t.dispatch_backend
                if conv_id:
                    break

            if blocked or (cycle_status == "waiting_human" and active_role == role):
                status = "blocked"
                cur = blocked[0].title if blocked else (running[0].title if running else "Awaiting human decision")
                pid = None
            elif running:
                status = "running"
                cur = f"{running[0].stage}: {running[0].title}"
                pid = running[0].worker_pid
                progress = max(progress, 25.0)
            elif failed and not queued:
                status = "failed"
                cur = f"{failed[-1].stage}: {failed[-1].error or failed[-1].status}"
                pid = None
            elif total > 0 and len(done) == total:
                status = "completed"
                cur = f"Completed {len(done)}/{total} task(s) in {cycle_id}"
                progress = 100.0
                pid = None
            elif queued:
                status = "idle"
                cur = f"Queued: {queued[0].stage}"
                pid = None
            else:
                status = "idle"
                cur = ""
                pid = None

            if active_role == role and status == "idle" and cycle_status == "running":
                status = "running"

            msg_text = (last_messages or {}).get(role, "")
            if not msg_text and role_tasks:
                latest = role_tasks[-1]
                msg_text = latest.error or f"{latest.stage} -> {latest.status}"

            notes = f"cycle={cycle_id} | backend={backend}"
            if conv_id:
                notes += f" | conv={conv_id}"

            out_path = self.sync_role_state(
                role,
                status=status,
                current_task=cur,
                completed_tasks=done,
                next_plan=[f"{t.stage}: {t.title}" for t in queued],
                progress=progress,
                last_message=msg_text,
                experiment_id=experiment_id if role in {"experiment", "pi"} else "",
                pid=pid,
                notes=notes,
                cycle_id=cycle_id,
                agy_conversation_id=conv_id,
                dispatch_backend=backend,
            )
            written.append(out_path)
        return written

    def append_research_round(
        self,
        *,
        hypothesis: str,
        algorithm_changes: str,
        experiment_results: str,
        conclusion: str,
        linked_experiment: str = "",
        status: str = "verified",
        cycle_id: str = "",
    ) -> Dict[str, Any]:
        """Append a verified cycle round to `research_monitor/data/notes/research_log.jsonl`."""
        lock_path = self.notes_path.parent / f".{self.notes_path.name}.lock"
        with self._locked(lock_path):
            existing_count = 0
            if self.notes_path.exists():
                with self.notes_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            existing_count += 1
            round_num = existing_count + 1
            record: Dict[str, Any] = {
                "round_id": f"R{round_num:03d}",
                "timestamp": _monitor_timestamp(),
                "linked_experiment": linked_experiment.strip(),
                "status": (status or "verified").strip(),
                "hypothesis": hypothesis.strip(),
                "algorithm_changes": algorithm_changes.strip(),
                "experiment_results": experiment_results.strip(),
                "conclusion": conclusion.strip(),
            }
            if cycle_id:
                record["cycle_id"] = cycle_id
            with self.notes_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            return record

    def archive_cycle_log(self, cycle_id: str, content: str) -> Path:
        """Archive cycle execution log into `research_monitor/data/log_archives/`."""
        self.log_archives_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_label = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in cycle_id)[:48]
        out_path = self.log_archives_dir / f"{ts}_{safe_label or 'cycle'}.log"
        out_path.write_text(content, encoding="utf-8")
        return out_path
