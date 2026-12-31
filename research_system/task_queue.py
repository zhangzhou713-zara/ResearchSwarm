"""File-locked persistent research task queue (`task_queue.json`).

Provides atomic persistence (`fcntl.flock` + temp file + `os.replace`),
dependency validation, revisioned task appending (`<task_id>_rev<n>`),
and orphan dead-PID recovery via `psutil`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence
import psutil

from .config import DEFAULT_PATHS, ResearchPaths, get_role_spec

VALID_TASK_STATUSES = frozenset(
    {
        "pending",
        "queued",
        "running",
        "waiting_review",
        "retry_scheduled",
        "blocked_human",
        "completed",
        "failed",
        "aborted",
    }
)

VALID_DISPATCH_BACKENDS = frozenset(
    {"agy_cli", "agy_in_session", "local_deterministic"}
)

CLAIMABLE_STATUSES = frozenset({"pending", "queued", "retry_scheduled"})

_REV_SUFFIX_RE = re.compile(r"^(?P<stem>.+?)_rev(?P<num>\d+)$")


class TaskQueueError(Exception):
    """Base error for task queue invariant violations."""


class DependencyNotSatisfiedError(TaskQueueError):
    """Raised when attempting to run a task before its dependencies complete."""


class TaskNotFoundError(TaskQueueError):
    """Raised when a requested task_id does not exist in the queue."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_pid_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 0:
        return False
    if not psutil.pid_exists(pid):
        return False
    try:
        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


@dataclass
class TaskRecord:
    """Persistent record representing a single research workflow task."""

    task_id: str
    cycle_id: str
    role: str
    stage: str
    title: str
    description: str = ""
    dependencies: List[str] = field(default_factory=list)
    status: str = "queued"
    priority: int = 100
    attempt: int = 0
    max_retries: int = 2
    assigned_agent_id: str = ""
    worker_pid: Optional[int] = None
    agy_conversation_id: str = ""
    dispatch_backend: str = "local_deterministic"
    workspace_id: str = ""
    artifacts_in: List[str] = field(default_factory=list)
    artifacts_out: List[str] = field(default_factory=list)
    error: str = ""
    created_at: str = ""
    updated_at: str = ""
    started_at: str = ""
    completed_at: str = ""

    def __post_init__(self) -> None:
        role_spec = get_role_spec(self.role)
        self.role = role_spec.role
        if not self.assigned_agent_id:
            self.assigned_agent_id = role_spec.monitor_agent_id
        if self.status not in VALID_TASK_STATUSES:
            raise ValueError(f"Invalid task status '{self.status}'")
        if self.dispatch_backend not in VALID_DISPATCH_BACKENDS:
            raise ValueError(f"Invalid dispatch_backend '{self.dispatch_backend}'")
        now = _utc_now()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TaskRecord":
        return cls(
            task_id=str(payload["task_id"]),
            cycle_id=str(payload["cycle_id"]),
            role=str(payload["role"]),
            stage=str(payload["stage"]),
            title=str(payload["title"]),
            description=str(payload.get("description", "")),
            dependencies=[str(d) for d in payload.get("dependencies", [])],
            status=str(payload.get("status", "queued")),
            priority=int(payload.get("priority", 100)),
            attempt=int(payload.get("attempt", 0)),
            max_retries=int(payload.get("max_retries", 2)),
            assigned_agent_id=str(payload.get("assigned_agent_id", "")),
            worker_pid=payload.get("worker_pid"),
            agy_conversation_id=str(payload.get("agy_conversation_id", "")),
            dispatch_backend=str(payload.get("dispatch_backend", "local_deterministic")),
            workspace_id=str(payload.get("workspace_id", "")),
            artifacts_in=[str(a) for a in payload.get("artifacts_in", [])],
            artifacts_out=[str(a) for a in payload.get("artifacts_out", [])],
            error=str(payload.get("error", "")),
            created_at=str(payload.get("created_at", "")),
            updated_at=str(payload.get("updated_at", "")),
            started_at=str(payload.get("started_at", "")),
            completed_at=str(payload.get("completed_at", "")),
        )


class TaskQueue:
    """Thread/process-safe persistent task queue backed by `task_queue.json`."""

    def __init__(
        self,
        queue_path: Optional[Path] = None,
        paths: ResearchPaths = DEFAULT_PATHS,
    ) -> None:
        self.queue_path = (queue_path or paths.task_queue_path).resolve()
        self.lock_path = self.queue_path.parent / f".{self.queue_path.name}.lock"
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_unlocked(self) -> Dict[str, Any]:
        if not self.queue_path.exists():
            return {"version": 1, "tasks": []}
        raw = self.queue_path.read_text(encoding="utf-8").strip()
        if not raw:
            return {"version": 1, "tasks": []}
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
            raise TaskQueueError(f"Malformed task queue JSON at {self.queue_path}")
        return data

    def _write_unlocked(self, payload: Dict[str, Any]) -> None:
        tmp_path = self.queue_path.parent / f".{self.queue_path.name}.{os.getpid()}.tmp"
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self.queue_path)

    @staticmethod
    def _index_tasks(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        return {str(t["task_id"]): t for t in data["tasks"]}

    @staticmethod
    def _deps_satisfied(task: Dict[str, Any], by_id: Dict[str, Dict[str, Any]]) -> bool:
        for dep_id in task.get("dependencies", []):
            dep = by_id.get(dep_id)
            if dep is None or dep.get("status") != "completed":
                return False
        return True

    def enqueue(self, task: TaskRecord, overwrite: bool = False) -> TaskRecord:
        """Add a new task record to the persistent queue."""
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            if task.task_id in by_id:
                if not overwrite:
                    raise TaskQueueError(f"Task '{task.task_id}' already exists in queue.")
                data["tasks"] = [t for t in data["tasks"] if t["task_id"] != task.task_id]
            data["tasks"].append(task.to_dict())
            self._write_unlocked(data)
            return task

    def enqueue_many(self, tasks: Sequence[TaskRecord], overwrite: bool = False) -> List[TaskRecord]:
        """Atomically enqueue multiple tasks in order."""
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            incoming_ids = [t.task_id for t in tasks]
            if len(set(incoming_ids)) != len(incoming_ids):
                raise TaskQueueError("Duplicate task_id in enqueue_many batch.")
            if not overwrite:
                collisions = [tid for tid in incoming_ids if tid in by_id]
                if collisions:
                    raise TaskQueueError(f"Tasks already exist in queue: {collisions}")
            else:
                remove_set = set(incoming_ids)
                data["tasks"] = [t for t in data["tasks"] if t["task_id"] not in remove_set]
            for task in tasks:
                data["tasks"].append(task.to_dict())
            self._write_unlocked(data)
            return list(tasks)

    def get_task(self, task_id: str) -> TaskRecord:
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            if task_id not in by_id:
                raise TaskNotFoundError(f"Task '{task_id}' not found.")
            return TaskRecord.from_dict(by_id[task_id])

    def list_tasks(
        self,
        cycle_id: Optional[str] = None,
        role: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[TaskRecord]:
        with self._locked():
            data = self._read_unlocked()
            out: List[TaskRecord] = []
            for item in data["tasks"]:
                if cycle_id is not None and item.get("cycle_id") != cycle_id:
                    continue
                if role is not None and item.get("role") != role:
                    continue
                if status is not None and item.get("status") != status:
                    continue
                out.append(TaskRecord.from_dict(item))
            return out

    def dependencies_satisfied(self, task_id: str) -> bool:
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            if task_id not in by_id:
                raise TaskNotFoundError(f"Task '{task_id}' not found.")
            return self._deps_satisfied(by_id[task_id], by_id)

    def get_ready_tasks(self, cycle_id: Optional[str] = None) -> List[TaskRecord]:
        """Return tasks eligible to run (claimable status + all dependencies completed)."""
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            ready: List[TaskRecord] = []
            for item in data["tasks"]:
                if cycle_id is not None and item.get("cycle_id") != cycle_id:
                    continue
                if item.get("status") not in CLAIMABLE_STATUSES:
                    continue
                if self._deps_satisfied(item, by_id):
                    ready.append(TaskRecord.from_dict(item))
            ready.sort(key=lambda t: (-t.priority, t.created_at, t.task_id))
            return ready

    def claim_next_task(
        self,
        cycle_id: Optional[str] = None,
        role: Optional[str] = None,
        worker_pid: Optional[int] = None,
        dispatch_backend: Optional[str] = None,
        agy_conversation_id: Optional[str] = None,
    ) -> Optional[TaskRecord]:
        """Atomically claim the highest-priority ready task and mark it `running`."""
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            candidates: List[Dict[str, Any]] = []
            for item in data["tasks"]:
                if cycle_id is not None and item.get("cycle_id") != cycle_id:
                    continue
                if role is not None and item.get("role") != role:
                    continue
                if item.get("status") not in CLAIMABLE_STATUSES:
                    continue
                if self._deps_satisfied(item, by_id):
                    candidates.append(item)
            if not candidates:
                return None

            candidates.sort(
                key=lambda t: (-int(t.get("priority", 100)), str(t.get("created_at", "")), str(t["task_id"]))
            )
            chosen = candidates[0]
            now = _utc_now()
            chosen["status"] = "running"
            chosen["worker_pid"] = os.getpid() if worker_pid is None else worker_pid
            if dispatch_backend is not None:
                if dispatch_backend not in VALID_DISPATCH_BACKENDS:
                    raise ValueError(f"Invalid dispatch_backend '{dispatch_backend}'")
                chosen["dispatch_backend"] = dispatch_backend
            if agy_conversation_id is not None:
                chosen["agy_conversation_id"] = agy_conversation_id
            chosen["started_at"] = chosen.get("started_at") or now
            chosen["updated_at"] = now
            self._write_unlocked(data)
            return TaskRecord.from_dict(chosen)

    def start_task(
        self,
        task_id: str,
        worker_pid: Optional[int] = None,
        dispatch_backend: Optional[str] = None,
        agy_conversation_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> TaskRecord:
        """Transition a specific task to `running` after verifying all dependencies."""
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            if task_id not in by_id:
                raise TaskNotFoundError(f"Task '{task_id}' not found.")
            task = by_id[task_id]
            if not self._deps_satisfied(task, by_id):
                missing = [
                    d
                    for d in task.get("dependencies", [])
                    if d not in by_id or by_id[d].get("status") != "completed"
                ]
                raise DependencyNotSatisfiedError(
                    f"Cannot start '{task_id}': incomplete dependencies {missing}"
                )
            now = _utc_now()
            task["status"] = "running"
            task["worker_pid"] = os.getpid() if worker_pid is None else worker_pid
            if dispatch_backend is not None:
                if dispatch_backend not in VALID_DISPATCH_BACKENDS:
                    raise ValueError(f"Invalid dispatch_backend '{dispatch_backend}'")
                task["dispatch_backend"] = dispatch_backend
            if agy_conversation_id is not None:
                task["agy_conversation_id"] = agy_conversation_id
            if workspace_id is not None:
                task["workspace_id"] = workspace_id
            task["started_at"] = task.get("started_at") or now
            task["updated_at"] = now
            self._write_unlocked(data)
            return TaskRecord.from_dict(task)

    def update_task(
        self,
        task_id: str,
        *,
        status: Optional[str] = None,
        worker_pid: Optional[int] = None,
        clear_worker_pid: bool = False,
        agy_conversation_id: Optional[str] = None,
        dispatch_backend: Optional[str] = None,
        workspace_id: Optional[str] = None,
        artifacts_in: Optional[List[str]] = None,
        artifacts_out: Optional[List[str]] = None,
        error: Optional[str] = None,
        attempt: Optional[int] = None,
    ) -> TaskRecord:
        """Update fields on an existing task while enforcing queue invariants."""
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            if task_id not in by_id:
                raise TaskNotFoundError(f"Task '{task_id}' not found.")
            task = by_id[task_id]

            if status is not None:
                if status not in VALID_TASK_STATUSES:
                    raise ValueError(f"Invalid task status '{status}'")
                if status == "running" and not self._deps_satisfied(task, by_id):
                    raise DependencyNotSatisfiedError(
                        f"Cannot mark '{task_id}' running before dependencies complete."
                    )
                task["status"] = status
                if status == "completed":
                    task["completed_at"] = _utc_now()
                    task["worker_pid"] = None
                elif status in {"failed", "aborted", "blocked_human", "retry_scheduled", "waiting_review"}:
                    task["worker_pid"] = None

            if clear_worker_pid:
                task["worker_pid"] = None
            elif worker_pid is not None:
                task["worker_pid"] = worker_pid

            if agy_conversation_id is not None:
                task["agy_conversation_id"] = agy_conversation_id
            if dispatch_backend is not None:
                if dispatch_backend not in VALID_DISPATCH_BACKENDS:
                    raise ValueError(f"Invalid dispatch_backend '{dispatch_backend}'")
                task["dispatch_backend"] = dispatch_backend
            if workspace_id is not None:
                task["workspace_id"] = workspace_id
            if artifacts_in is not None:
                task["artifacts_in"] = list(artifacts_in)
            if artifacts_out is not None:
                task["artifacts_out"] = list(artifacts_out)
            if error is not None:
                task["error"] = error
            if attempt is not None:
                task["attempt"] = int(attempt)

            task["updated_at"] = _utc_now()
            self._write_unlocked(data)
            return TaskRecord.from_dict(task)

    def complete_task(
        self,
        task_id: str,
        *,
        artifacts_out: Optional[List[str]] = None,
        agy_conversation_id: Optional[str] = None,
    ) -> TaskRecord:
        return self.update_task(
            task_id,
            status="completed",
            clear_worker_pid=True,
            artifacts_out=artifacts_out,
            agy_conversation_id=agy_conversation_id,
            error="",
        )

    def schedule_retry_or_fail(self, task_id: str, error: str) -> TaskRecord:
        """Increment attempt; schedule retry if within max_retries, else mark blocked_human."""
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            if task_id not in by_id:
                raise TaskNotFoundError(f"Task '{task_id}' not found.")
            task = by_id[task_id]
            new_attempt = int(task.get("attempt", 0)) + 1
            max_retries = int(task.get("max_retries", 2))
            task["attempt"] = new_attempt
            task["worker_pid"] = None
            task["error"] = error
            task["status"] = "retry_scheduled" if new_attempt <= max_retries else "blocked_human"
            task["updated_at"] = _utc_now()
            self._write_unlocked(data)
            return TaskRecord.from_dict(task)

    def append_revision_task(
        self,
        base_task_id: str,
        *,
        dependencies: Optional[List[str]] = None,
        description: Optional[str] = None,
        artifacts_in: Optional[List[str]] = None,
        priority: Optional[int] = None,
    ) -> TaskRecord:
        """Append `<stem>_rev<n>` preserving completed prior tasks immutably."""
        with self._locked():
            data = self._read_unlocked()
            by_id = self._index_tasks(data)
            if base_task_id not in by_id:
                raise TaskNotFoundError(f"Base task '{base_task_id}' not found.")
            base = by_id[base_task_id]
            match = _REV_SUFFIX_RE.match(base_task_id)
            stem = match.group("stem") if match else base_task_id

            max_rev = 0
            for existing_id in by_id:
                if existing_id == stem:
                    continue
                m = _REV_SUFFIX_RE.match(existing_id)
                if m and m.group("stem") == stem:
                    max_rev = max(max_rev, int(m.group("num")))

            new_rev = max_rev + 1
            new_task_id = f"{stem}_rev{new_rev}"
            now = _utc_now()
            rev_record = TaskRecord(
                task_id=new_task_id,
                cycle_id=str(base["cycle_id"]),
                role=str(base["role"]),
                stage=f"{base['stage']}_rev{new_rev}"
                if not str(base["stage"]).endswith(f"_rev{max_rev}")
                else f"{stem}_rev{new_rev}",
                title=f"{base['title']} (Revision {new_rev})",
                description=description if description is not None else str(base.get("description", "")),
                dependencies=list(dependencies) if dependencies is not None else list(base.get("dependencies", [])),
                status="queued",
                priority=priority if priority is not None else int(base.get("priority", 100)),
                attempt=0,
                max_retries=int(base.get("max_retries", 2)),
                assigned_agent_id=str(base.get("assigned_agent_id", "")),
                worker_pid=None,
                agy_conversation_id="",
                dispatch_backend=str(base.get("dispatch_backend", "local_deterministic")),
                workspace_id="",
                artifacts_in=list(artifacts_in) if artifacts_in is not None else list(base.get("artifacts_in", [])),
                artifacts_out=[],
                error="",
                created_at=now,
                updated_at=now,
            )
            data["tasks"].append(rev_record.to_dict())
            self._write_unlocked(data)
            return rev_record

    def recover_orphaned_tasks(self, cycle_id: Optional[str] = None) -> List[TaskRecord]:
        """Reset any `running` tasks whose `worker_pid` is dead or missing via psutil."""
        with self._locked():
            data = self._read_unlocked()
            recovered: List[TaskRecord] = []
            changed = False
            now = _utc_now()
            for task in data["tasks"]:
                if cycle_id is not None and task.get("cycle_id") != cycle_id:
                    continue
                if task.get("status") != "running":
                    continue
                pid = task.get("worker_pid")
                if _is_pid_alive(pid):
                    continue
                new_attempt = int(task.get("attempt", 0)) + 1
                max_retries = int(task.get("max_retries", 2))
                task["attempt"] = new_attempt
                task["worker_pid"] = None
                task["status"] = "retry_scheduled" if new_attempt <= max_retries else "blocked_human"
                task["error"] = (
                    f"Recovered orphaned running task (dead/missing worker_pid={pid})."
                )
                task["updated_at"] = now
                changed = True
                recovered.append(TaskRecord.from_dict(task))
            if changed:
                self._write_unlocked(data)
            return recovered
