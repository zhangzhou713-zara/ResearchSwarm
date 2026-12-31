"""SQLite-backed persistent state store for the hybrid multi-agent scheduler.

Manages missions, DAG tasks, dynamic tmux workers, inter-agent messages,
exclusive file-conflict locks, human approval gates, and quota snapshots
under SQLite WAL mode with atomic `BEGIN IMMEDIATE` transactions.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, Sequence
import uuid

import psutil

from .config import DEFAULT_PATHS, ResearchPaths

DEFAULT_HYBRID_DB_NAME = "hybrid_orchestrator.db"

VALID_MISSION_STATUSES = frozenset(
    {"pending_approval", "running", "paused", "completed", "failed", "cancelled"}
)
VALID_HYBRID_TASK_STATUSES = frozenset(
    {"queued", "running", "retry_scheduled", "completed", "failed", "cancelled"}
)
VALID_WORKER_STATUSES = frozenset(
    {"starting", "idle", "busy", "paused", "stopping", "stopped"}
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def is_pid_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 0:
        return False
    if not psutil.pid_exists(pid):
        return False
    try:
        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


def normalize_lock_path(raw_path: str) -> str:
    cleaned = str(raw_path).strip()
    if not cleaned:
        return ""
    try:
        return str(Path(cleaned).resolve())
    except Exception:
        return cleaned


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS missions (
    mission_id TEXT PRIMARY KEY,
    natural_language TEXT NOT NULL,
    status TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'agy-hybrid',
    max_workers INTEGER NOT NULL DEFAULT 2,
    max_cycles INTEGER NOT NULL DEFAULT 1,
    max_wall_time_seconds REAL NOT NULL DEFAULT 900.0,
    max_model_calls INTEGER NOT NULL DEFAULT 20,
    agy_invocations INTEGER NOT NULL DEFAULT 0,
    model_turns INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cycles_used INTEGER NOT NULL DEFAULT 1,
    require_approval INTEGER NOT NULL DEFAULT 0,
    master_conversation_id TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    synthesis_path TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT '',
    completed_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL,
    role TEXT NOT NULL,
    skill TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    dependencies_json TEXT NOT NULL DEFAULT '[]',
    target_files_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'queued',
    priority INTEGER NOT NULL DEFAULT 100,
    attempt INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 2,
    worker_id TEXT NOT NULL DEFAULT '',
    tmux_target TEXT NOT NULL DEFAULT '',
    worker_pid INTEGER,
    agy_conversation_id TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    num_turns INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    allow_subagents INTEGER NOT NULL DEFAULT 1,
    read_only INTEGER NOT NULL DEFAULT 0,
    artifacts_json TEXT NOT NULL DEFAULT '[]',
    result_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT '',
    completed_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (mission_id) REFERENCES missions(mission_id)
);

CREATE INDEX IF NOT EXISTS idx_tasks_mission_status ON tasks(mission_id, status);

CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role_affinity TEXT NOT NULL DEFAULT 'general',
    tmux_session TEXT NOT NULL DEFAULT '',
    tmux_window TEXT NOT NULL DEFAULT '',
    tmux_target TEXT NOT NULL DEFAULT '',
    pid INTEGER,
    status TEXT NOT NULL DEFAULT 'starting',
    current_task_id TEXT NOT NULL DEFAULT '',
    agy_conversation_id TEXT NOT NULL DEFAULT '',
    workspace_dir TEXT NOT NULL DEFAULT '',
    log_path TEXT NOT NULL DEFAULT '',
    heartbeat_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    msg_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL,
    from_agent TEXT NOT NULL,
    to_agent TEXT NOT NULL,
    msg_type TEXT NOT NULL,
    task_id TEXT NOT NULL DEFAULT '',
    agy_conversation_id TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL,
    artifact_refs_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_mission_time ON messages(mission_id, created_at);

CREATE TABLE IF NOT EXISTS file_locks (
    file_path TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    acquired_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL,
    task_id TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    decision_note TEXT NOT NULL DEFAULT '',
    requested_at TEXT NOT NULL,
    resolved_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS quota_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    available INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'agy_usage',
    payload_json TEXT NOT NULL DEFAULT '{}',
    captured_at TEXT NOT NULL
);
"""


def _row_to_mission(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["require_approval"] = bool(d.get("require_approval", 0))
    return d


def _row_to_task(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["dependencies"] = json.loads(d.pop("dependencies_json", "[]") or "[]")
    d["target_files"] = json.loads(d.pop("target_files_json", "[]") or "[]")
    d["artifacts"] = json.loads(d.pop("artifacts_json", "[]") or "[]")
    try:
        d["result"] = json.loads(d.pop("result_json", "{}") or "{}")
    except json.JSONDecodeError:
        d["result"] = {}
    d["allow_subagents"] = bool(d.get("allow_subagents", 1))
    d["read_only"] = bool(d.get("read_only", 0))
    return d


def _row_to_message(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["artifact_refs"] = json.loads(d.pop("artifact_refs_json", "[]") or "[]")
    return d


class HybridStateStore:
    """Reliable SQLite WAL state store for Master + tmux Worker coordination."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        paths: ResearchPaths = DEFAULT_PATHS,
    ) -> None:
        self.paths = paths
        self.db_path = (db_path or (paths.data_dir / DEFAULT_HYBRID_DB_NAME)).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    @contextmanager
    def _tx(self, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(SCHEMA_SQL)
        finally:
            conn.close()

    # ---------- Missions ----------

    def create_mission(
        self,
        *,
        natural_language: str,
        mission_id: Optional[str] = None,
        mode: str = "agy-hybrid",
        max_workers: int = 2,
        max_cycles: int = 1,
        max_wall_time_seconds: float = 900.0,
        max_model_calls: int = 20,
        require_approval: bool = False,
        master_conversation_id: str = "",
        summary: str = "",
    ) -> Dict[str, Any]:
        mid = mission_id or f"mission_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        now = utc_now()
        status = "pending_approval" if require_approval else "running"
        started_at = "" if require_approval else now

        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO missions (
                    mission_id, natural_language, status, mode,
                    max_workers, max_cycles, max_wall_time_seconds, max_model_calls,
                    require_approval, master_conversation_id, summary,
                    created_at, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    natural_language.strip(),
                    status,
                    mode,
                    int(max_workers),
                    int(max_cycles),
                    float(max_wall_time_seconds),
                    int(max_model_calls),
                    1 if require_approval else 0,
                    master_conversation_id,
                    summary,
                    now,
                    started_at,
                    now,
                ),
            )
            if require_approval:
                conn.execute(
                    """
                    INSERT INTO approvals (approval_id, mission_id, task_id, reason, status, requested_at)
                    VALUES (?, ?, '', ?, 'pending', ?)
                    """,
                    (
                        f"appr_{uuid.uuid4().hex[:10]}",
                        mid,
                        f"Mission '{mid}' requires human approval before Worker dispatch.",
                        now,
                    ),
                )
            row = conn.execute("SELECT * FROM missions WHERE mission_id = ?", (mid,)).fetchone()
            return _row_to_mission(row)

    def get_mission(self, mission_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM missions WHERE mission_id = ?", (mission_id,)).fetchone()
            return _row_to_mission(row) if row else None
        finally:
            conn.close()

    def list_missions(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM missions ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [_row_to_mission(r) for r in rows]
        finally:
            conn.close()

    def update_mission(
        self,
        mission_id: str,
        *,
        status: Optional[str] = None,
        summary: Optional[str] = None,
        synthesis_path: Optional[str] = None,
        error: Optional[str] = None,
        master_conversation_id: Optional[str] = None,
        add_agy_invocations: int = 0,
        add_model_turns: int = 0,
        add_input_tokens: int = 0,
        add_output_tokens: int = 0,
        add_total_tokens: int = 0,
    ) -> Optional[Dict[str, Any]]:
        now = utc_now()
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM missions WHERE mission_id = ?", (mission_id,)).fetchone()
            if not row:
                return None
            cur = dict(row)
            new_status = status if status is not None else cur["status"]
            if new_status not in VALID_MISSION_STATUSES:
                raise ValueError(f"Invalid mission status '{new_status}'")

            started_at = cur["started_at"]
            completed_at = cur["completed_at"]
            if new_status == "running" and not started_at:
                started_at = now
            if new_status in {"completed", "failed", "cancelled"} and not completed_at:
                completed_at = now

            conn.execute(
                """
                UPDATE missions SET
                    status = ?,
                    summary = ?,
                    synthesis_path = ?,
                    error = ?,
                    master_conversation_id = ?,
                    agy_invocations = agy_invocations + ?,
                    model_turns = model_turns + ?,
                    input_tokens = input_tokens + ?,
                    output_tokens = output_tokens + ?,
                    total_tokens = total_tokens + ?,
                    started_at = ?,
                    completed_at = ?,
                    updated_at = ?
                WHERE mission_id = ?
                """,
                (
                    new_status,
                    summary if summary is not None else cur["summary"],
                    synthesis_path if synthesis_path is not None else cur["synthesis_path"],
                    error if error is not None else cur["error"],
                    master_conversation_id if master_conversation_id is not None else cur["master_conversation_id"],
                    int(add_agy_invocations),
                    int(add_model_turns),
                    int(add_input_tokens),
                    int(add_output_tokens),
                    int(add_total_tokens),
                    started_at,
                    completed_at,
                    now,
                    mission_id,
                ),
            )
            if new_status == "cancelled":
                conn.execute(
                    """
                    UPDATE tasks SET status = 'cancelled', worker_pid = NULL, updated_at = ?
                    WHERE mission_id = ? AND status IN ('queued', 'retry_scheduled', 'running')
                    """,
                    (now, mission_id),
                )
                conn.execute("DELETE FROM file_locks WHERE mission_id = ?", (mission_id,))
            updated = conn.execute("SELECT * FROM missions WHERE mission_id = ?", (mission_id,)).fetchone()
            return _row_to_mission(updated)

    # ---------- Tasks & DAG Scheduling ----------

    def add_tasks(self, tasks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        now = utc_now()
        inserted_ids: List[str] = []
        with self._tx() as conn:
            for item in tasks:
                tid = str(item.get("task_id") or f"task_{uuid.uuid4().hex[:10]}")
                deps = [str(d) for d in item.get("dependencies", [])]
                tfiles = [normalize_lock_path(f) for f in item.get("target_files", []) if str(f).strip()]
                status = str(item.get("status", "queued"))
                if status not in VALID_HYBRID_TASK_STATUSES:
                    raise ValueError(f"Invalid task status '{status}'")
                conn.execute(
                    """
                    INSERT INTO tasks (
                        task_id, mission_id, role, skill, title, prompt,
                        dependencies_json, target_files_json, status, priority,
                        max_retries, allow_subagents, read_only, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tid,
                        str(item["mission_id"]),
                        str(item.get("role", "experiment")),
                        str(item.get("skill", "")),
                        str(item["title"]),
                        str(item["prompt"]),
                        json.dumps(deps, ensure_ascii=False),
                        json.dumps(tfiles, ensure_ascii=False),
                        status,
                        int(item.get("priority", 100)),
                        int(item.get("max_retries", 2)),
                        1 if item.get("allow_subagents", True) else 0,
                        1 if item.get("read_only", False) else 0,
                        now,
                        now,
                    ),
                )
                inserted_ids.append(tid)
            out: List[Dict[str, Any]] = []
            for tid in inserted_ids:
                row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (tid,)).fetchone()
                out.append(_row_to_task(row))
            return out

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return _row_to_task(row) if row else None
        finally:
            conn.close()

    def list_tasks(
        self,
        mission_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            clauses: List[str] = []
            params: List[Any] = []
            if mission_id is not None:
                clauses.append("mission_id = ?")
                params.append(mission_id)
            if status is not None:
                clauses.append("status = ?")
                params.append(status)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM tasks {where} ORDER BY priority DESC, created_at ASC, task_id ASC",
                params,
            ).fetchall()
            return [_row_to_task(r) for r in rows]
        finally:
            conn.close()

    def claim_next_ready_task(
        self,
        *,
        worker_id: str,
        role_affinity: str = "general",
        worker_pid: Optional[int] = None,
        tmux_target: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Atomically claim one ready task respecting mission status, budgets, DAG deps, and file locks."""
        now = utc_now()
        now_dt = datetime.now(timezone.utc)
        eff_pid = os.getpid() if worker_pid is None else int(worker_pid)

        with self._tx(immediate=True) as conn:
            # Check worker isn't paused/stopping
            w_row = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if w_row and w_row["status"] in {"paused", "stopping", "stopped"}:
                return None

            # Fetch running missions
            m_rows = conn.execute("SELECT * FROM missions WHERE status = 'running'").fetchall()
            running_missions: Dict[str, Dict[str, Any]] = {}
            for mr in m_rows:
                m = _row_to_mission(mr)
                mid = m["mission_id"]
                # Enforce wall-time and model-call budgets before claiming new work
                started_dt = parse_utc(m["started_at"] or m["created_at"])
                elapsed = (now_dt - started_dt).total_seconds() if started_dt else 0.0
                calls_used = max(int(m["agy_invocations"]), int(m["model_turns"]))
                if elapsed > float(m["max_wall_time_seconds"]):
                    reason = (
                        f"Budget exceeded: wall time {elapsed:.1f}s > "
                        f"{float(m['max_wall_time_seconds']):.1f}s"
                    )
                    conn.execute(
                        "UPDATE missions SET status='failed', error=?, completed_at=?, updated_at=? WHERE mission_id=?",
                        (reason, now, now, mid),
                    )
                    conn.execute(
                        "UPDATE tasks SET status='cancelled', error=?, updated_at=? WHERE mission_id=? AND status IN ('queued','retry_scheduled')",
                        (reason, now, mid),
                    )
                    continue
                if calls_used >= int(m["max_model_calls"]):
                    reason = (
                        f"Budget exceeded: model calls/turns {calls_used} >= "
                        f"max_model_calls ({int(m['max_model_calls'])})"
                    )
                    conn.execute(
                        "UPDATE missions SET status='failed', error=?, completed_at=?, updated_at=? WHERE mission_id=?",
                        (reason, now, now, mid),
                    )
                    conn.execute(
                        "UPDATE tasks SET status='cancelled', error=?, updated_at=? WHERE mission_id=? AND status IN ('queued','retry_scheduled')",
                        (reason, now, mid),
                    )
                    continue
                running_missions[mid] = m

            if not running_missions:
                return None

            # Load locked file paths
            locked_files = {
                str(r["file_path"])
                for r in conn.execute("SELECT file_path FROM file_locks").fetchall()
            }

            # Load all tasks for running missions to evaluate DAG dependencies
            placeholders = ",".join("?" for _ in running_missions)
            all_rows = conn.execute(
                f"SELECT * FROM tasks WHERE mission_id IN ({placeholders})",
                list(running_missions.keys()),
            ).fetchall()
            all_tasks = [_row_to_task(r) for r in all_rows]
            status_by_id = {t["task_id"]: t["status"] for t in all_tasks}

            candidates: List[Dict[str, Any]] = []
            for t in all_tasks:
                if t["status"] not in {"queued", "retry_scheduled"}:
                    continue
                # All dependencies must be completed
                if any(status_by_id.get(dep) != "completed" for dep in t["dependencies"]):
                    continue
                # Target files must not be locked by any other task
                if any(fp in locked_files for fp in t["target_files"]):
                    continue
                candidates.append(t)

            if not candidates:
                return None

            # Prefer matching role_affinity, then priority desc, then created_at asc
            aff = (role_affinity or "general").strip().lower()
            candidates.sort(
                key=lambda t: (
                    0 if (aff != "general" and t["role"].lower() == aff) else 1,
                    -int(t["priority"]),
                    str(t["created_at"]),
                    str(t["task_id"]),
                )
            )
            chosen = candidates[0]
            tid = chosen["task_id"]
            mid = chosen["mission_id"]

            # Acquire exclusive file locks
            for fp in chosen["target_files"]:
                conn.execute(
                    """
                    INSERT INTO file_locks (file_path, mission_id, task_id, worker_id, acquired_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (fp, mid, tid, worker_id, now),
                )

            conn.execute(
                """
                UPDATE tasks SET
                    status = 'running',
                    worker_id = ?,
                    tmux_target = ?,
                    worker_pid = ?,
                    started_at = CASE WHEN started_at = '' THEN ? ELSE started_at END,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (worker_id, tmux_target, eff_pid, now, now, tid),
            )
            if w_row:
                conn.execute(
                    """
                    UPDATE workers SET
                        status = 'busy',
                        current_task_id = ?,
                        pid = ?,
                        heartbeat_at = ?,
                        updated_at = ?
                    WHERE worker_id = ?
                    """,
                    (tid, eff_pid, now, now, worker_id),
                )

            updated = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (tid,)).fetchone()
            return _row_to_task(updated)

    def complete_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        agy_conversation_id: str = "",
        model: str = "",
        num_turns: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
        artifacts: Optional[Sequence[str]] = None,
        result: Optional[Dict[str, Any]] = None,
        count_agy_invocation: int = 1,
    ) -> Optional[Dict[str, Any]]:
        now = utc_now()
        with self._tx(immediate=True) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if not row:
                return None
            mid = str(row["mission_id"])
            conn.execute("DELETE FROM file_locks WHERE task_id = ?", (task_id,))
            conn.execute(
                """
                UPDATE tasks SET
                    status = 'completed',
                    worker_pid = NULL,
                    agy_conversation_id = ?,
                    model = ?,
                    num_turns = num_turns + ?,
                    input_tokens = input_tokens + ?,
                    output_tokens = output_tokens + ?,
                    total_tokens = total_tokens + ?,
                    artifacts_json = ?,
                    result_json = ?,
                    error = '',
                    completed_at = ?,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (
                    agy_conversation_id,
                    model,
                    int(num_turns),
                    int(input_tokens),
                    int(output_tokens),
                    int(total_tokens),
                    json.dumps(list(artifacts or []), ensure_ascii=False),
                    json.dumps(result or {}, ensure_ascii=False),
                    now,
                    now,
                    task_id,
                ),
            )
            conn.execute(
                """
                UPDATE missions SET
                    agy_invocations = agy_invocations + ?,
                    model_turns = model_turns + ?,
                    input_tokens = input_tokens + ?,
                    output_tokens = output_tokens + ?,
                    total_tokens = total_tokens + ?,
                    updated_at = ?
                WHERE mission_id = ?
                """,
                (
                    int(count_agy_invocation),
                    int(num_turns),
                    int(input_tokens),
                    int(output_tokens),
                    int(total_tokens),
                    now,
                    mid,
                ),
            )
            conn.execute(
                """
                UPDATE workers SET
                    status = CASE WHEN status = 'busy' THEN 'idle' ELSE status END,
                    current_task_id = '',
                    agy_conversation_id = CASE WHEN ? != '' THEN ? ELSE agy_conversation_id END,
                    heartbeat_at = ?,
                    updated_at = ?
                WHERE worker_id = ?
                """,
                (agy_conversation_id, agy_conversation_id, now, now, worker_id),
            )

            # Check if every task in this mission is now completed
            rem = conn.execute(
                "SELECT COUNT(*) AS cnt FROM tasks WHERE mission_id = ? AND status != 'completed'",
                (mid,),
            ).fetchone()
            if rem and int(rem["cnt"]) == 0:
                m_row = conn.execute("SELECT status FROM missions WHERE mission_id = ?", (mid,)).fetchone()
                if m_row and m_row["status"] == "running":
                    conn.execute(
                        "UPDATE missions SET status = 'completed', completed_at = ?, updated_at = ? WHERE mission_id = ?",
                        (now, now, mid),
                    )

            updated = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return _row_to_task(updated)

    def fail_or_retry_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        error: str,
        agy_conversation_id: str = "",
        num_turns: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
        count_agy_invocation: int = 1,
    ) -> Optional[Dict[str, Any]]:
        now = utc_now()
        with self._tx(immediate=True) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            if not row:
                return None
            mid = str(row["mission_id"])
            new_attempt = int(row["attempt"]) + 1
            max_retries = int(row["max_retries"])
            next_status = "retry_scheduled" if new_attempt <= max_retries else "failed"

            conn.execute("DELETE FROM file_locks WHERE task_id = ?", (task_id,))
            conn.execute(
                """
                UPDATE tasks SET
                    status = ?,
                    attempt = ?,
                    worker_pid = NULL,
                    agy_conversation_id = CASE WHEN ? != '' THEN ? ELSE agy_conversation_id END,
                    num_turns = num_turns + ?,
                    input_tokens = input_tokens + ?,
                    output_tokens = output_tokens + ?,
                    total_tokens = total_tokens + ?,
                    error = ?,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (
                    next_status,
                    new_attempt,
                    agy_conversation_id,
                    agy_conversation_id,
                    int(num_turns),
                    int(input_tokens),
                    int(output_tokens),
                    int(total_tokens),
                    error,
                    now,
                    task_id,
                ),
            )
            conn.execute(
                """
                UPDATE missions SET
                    agy_invocations = agy_invocations + ?,
                    model_turns = model_turns + ?,
                    input_tokens = input_tokens + ?,
                    output_tokens = output_tokens + ?,
                    total_tokens = total_tokens + ?,
                    updated_at = ?
                WHERE mission_id = ?
                """,
                (
                    int(count_agy_invocation),
                    int(num_turns),
                    int(input_tokens),
                    int(output_tokens),
                    int(total_tokens),
                    now,
                    mid,
                ),
            )
            conn.execute(
                """
                UPDATE workers SET
                    status = CASE WHEN status = 'busy' THEN 'idle' ELSE status END,
                    current_task_id = '',
                    heartbeat_at = ?,
                    updated_at = ?
                WHERE worker_id = ?
                """,
                (now, now, worker_id),
            )
            if next_status == "failed":
                conn.execute(
                    """
                    UPDATE missions SET status = 'failed', error = ?, completed_at = ?, updated_at = ?
                    WHERE mission_id = ? AND status = 'running'
                    """,
                    (f"Task '{task_id}' failed after {new_attempt} attempts: {error}", now, now, mid),
                )
            updated = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return _row_to_task(updated)

    def recover_orphaned_tasks(self, mission_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Recover running tasks whose worker PIDs have died and release stale file locks."""
        now = utc_now()
        recovered: List[Dict[str, Any]] = []
        with self._tx(immediate=True) as conn:
            if mission_id:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE status = 'running' AND mission_id = ?",
                    (mission_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tasks WHERE status = 'running'").fetchall()

            for row in rows:
                pid = row["worker_pid"]
                if is_pid_alive(pid):
                    continue
                tid = str(row["task_id"])
                new_attempt = int(row["attempt"]) + 1
                max_retries = int(row["max_retries"])
                next_status = "retry_scheduled" if new_attempt <= max_retries else "failed"
                err = f"Recovered orphaned running task (dead worker_pid={pid})."
                conn.execute("DELETE FROM file_locks WHERE task_id = ?", (tid,))
                conn.execute(
                    """
                    UPDATE tasks SET
                        status = ?,
                        attempt = ?,
                        worker_pid = NULL,
                        error = ?,
                        updated_at = ?
                    WHERE task_id = ?
                    """,
                    (next_status, new_attempt, err, now, tid),
                )
                updated = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (tid,)).fetchone()
                recovered.append(_row_to_task(updated))
        return recovered

    # ---------- Workers ----------

    def upsert_worker(
        self,
        *,
        worker_id: str,
        name: str,
        role_affinity: str = "general",
        tmux_session: str = "",
        tmux_window: str = "",
        tmux_target: str = "",
        pid: Optional[int] = None,
        status: str = "starting",
        current_task_id: str = "",
        agy_conversation_id: str = "",
        workspace_dir: str = "",
        log_path: str = "",
    ) -> Dict[str, Any]:
        if status not in VALID_WORKER_STATUSES:
            raise ValueError(f"Invalid worker status '{status}'")
        now = utc_now()
        with self._tx(immediate=True) as conn:
            existing = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE workers SET
                        name = ?,
                        role_affinity = ?,
                        tmux_session = COALESCE(NULLIF(?, ''), tmux_session),
                        tmux_window = COALESCE(NULLIF(?, ''), tmux_window),
                        tmux_target = COALESCE(NULLIF(?, ''), tmux_target),
                        pid = ?,
                        status = ?,
                        current_task_id = ?,
                        agy_conversation_id = COALESCE(NULLIF(?, ''), agy_conversation_id),
                        workspace_dir = COALESCE(NULLIF(?, ''), workspace_dir),
                        log_path = COALESCE(NULLIF(?, ''), log_path),
                        heartbeat_at = ?,
                        updated_at = ?
                    WHERE worker_id = ?
                    """,
                    (
                        name,
                        role_affinity,
                        tmux_session,
                        tmux_window,
                        tmux_target,
                        pid,
                        status,
                        current_task_id,
                        agy_conversation_id,
                        workspace_dir,
                        log_path,
                        now,
                        now,
                        worker_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO workers (
                        worker_id, name, role_affinity, tmux_session, tmux_window, tmux_target,
                        pid, status, current_task_id, agy_conversation_id, workspace_dir,
                        log_path, heartbeat_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        worker_id,
                        name,
                        role_affinity,
                        tmux_session,
                        tmux_window,
                        tmux_target,
                        pid,
                        status,
                        current_task_id,
                        agy_conversation_id,
                        workspace_dir,
                        log_path,
                        now,
                        now,
                        now,
                    ),
                )
            row = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
            return dict(row)

    def heartbeat_worker(self, worker_id: str, *, status: Optional[str] = None, pid: Optional[int] = None) -> None:
        now = utc_now()
        with self._tx(immediate=True) as conn:
            if status is not None and pid is not None:
                conn.execute(
                    "UPDATE workers SET status = ?, pid = ?, heartbeat_at = ?, updated_at = ? WHERE worker_id = ?",
                    (status, int(pid), now, now, worker_id),
                )
            elif status is not None:
                conn.execute(
                    "UPDATE workers SET status = ?, heartbeat_at = ?, updated_at = ? WHERE worker_id = ?",
                    (status, now, now, worker_id),
                )
            else:
                conn.execute(
                    "UPDATE workers SET heartbeat_at = ?, updated_at = ? WHERE worker_id = ?",
                    (now, now, worker_id),
                )

    def get_worker(self, worker_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_workers(self, include_stopped: bool = True) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            if include_stopped:
                rows = conn.execute("SELECT * FROM workers ORDER BY worker_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM workers WHERE status != 'stopped' ORDER BY worker_id ASC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def set_worker_status(self, worker_id: str, status: str) -> Optional[Dict[str, Any]]:
        if status not in VALID_WORKER_STATUSES:
            raise ValueError(f"Invalid worker status '{status}'")
        now = utc_now()
        with self._tx(immediate=True) as conn:
            conn.execute(
                "UPDATE workers SET status = ?, updated_at = ? WHERE worker_id = ?",
                (status, now, worker_id),
            )
            if status == "stopped":
                conn.execute("UPDATE workers SET pid = NULL, current_task_id = '' WHERE worker_id = ?", (worker_id,))
            row = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
            return dict(row) if row else None

    # ---------- Messages ----------

    def record_message(
        self,
        *,
        mission_id: str,
        from_agent: str,
        to_agent: str,
        msg_type: str,
        summary: str,
        task_id: str = "",
        agy_conversation_id: str = "",
        artifact_refs: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        mid = f"hmsg_{uuid.uuid4().hex[:12]}"
        now = utc_now()
        refs = [str(r) for r in (artifact_refs or [])]
        with self._tx(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    msg_id, mission_id, from_agent, to_agent, msg_type,
                    task_id, agy_conversation_id, summary, artifact_refs_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    mission_id,
                    from_agent,
                    to_agent,
                    msg_type,
                    task_id,
                    agy_conversation_id,
                    summary,
                    json.dumps(refs, ensure_ascii=False),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM messages WHERE msg_id = ?", (mid,)).fetchone()
            return _row_to_message(row)

    def list_messages(self, mission_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            if mission_id is not None:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE mission_id = ? ORDER BY created_at ASC LIMIT ?",
                    (mission_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM messages ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                rows = list(reversed(rows))
            return [_row_to_message(r) for r in rows]
        finally:
            conn.close()

    # ---------- File Locks ----------

    def list_file_locks(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM file_locks ORDER BY acquired_at ASC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ---------- Approvals ----------

    def list_approvals(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM approvals WHERE status = ? ORDER BY requested_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM approvals ORDER BY requested_at DESC").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def resolve_approval(
        self,
        mission_id: str,
        *,
        approved: bool,
        note: str = "",
    ) -> Optional[Dict[str, Any]]:
        now = utc_now()
        with self._tx(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE mission_id = ? AND status = 'pending' ORDER BY requested_at DESC LIMIT 1",
                (mission_id,),
            ).fetchone()
            appr_status = "approved" if approved else "rejected"
            if row:
                conn.execute(
                    "UPDATE approvals SET status = ?, decision_note = ?, resolved_at = ? WHERE approval_id = ?",
                    (appr_status, note, now, row["approval_id"]),
                )
            if approved:
                conn.execute(
                    """
                    UPDATE missions SET
                        status = 'running',
                        started_at = CASE WHEN started_at = '' THEN ? ELSE started_at END,
                        updated_at = ?
                    WHERE mission_id = ? AND status = 'pending_approval'
                    """,
                    (now, now, mission_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE missions SET
                        status = 'cancelled',
                        error = ?,
                        completed_at = ?,
                        updated_at = ?
                    WHERE mission_id = ?
                    """,
                    (f"Rejected by human approval: {note}", now, now, mission_id),
                )
                conn.execute(
                    "UPDATE tasks SET status = 'cancelled', updated_at = ? WHERE mission_id = ? AND status IN ('queued','retry_scheduled')",
                    (now, mission_id),
                )
            updated_m = conn.execute("SELECT * FROM missions WHERE mission_id = ?", (mission_id,)).fetchone()
            return _row_to_mission(updated_m) if updated_m else None

    # ---------- Quota Snapshots ----------

    def save_quota_snapshot(self, payload: Dict[str, Any], source: str = "agy_usage") -> Dict[str, Any]:
        sid = f"quota_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        avail = 1 if payload.get("available") else 0
        with self._tx(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO quota_snapshots (snapshot_id, available, source, payload_json, captured_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, avail, source, json.dumps(payload, ensure_ascii=False), now),
            )
        return {
            "snapshot_id": sid,
            "available": bool(avail),
            "source": source,
            "payload": payload,
            "captured_at": now,
        }

    def get_latest_quota_snapshot(self) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM quota_snapshots ORDER BY captured_at DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["available"] = bool(d["available"])
            d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
            return d
        finally:
            conn.close()
