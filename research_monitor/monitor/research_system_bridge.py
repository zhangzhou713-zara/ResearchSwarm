"""Read-only bridge loading `research_system/data/` state for `research_monitor`.

Returns clean empty/inactive defaults whenever `research_system/data/` or any
runtime file does not yet exist. Never mutates `research_system` state.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional

from .config import WORKSPACE_ROOT

DEFAULT_RESEARCH_SYSTEM_DATA_DIR = WORKSPACE_ROOT / "research_system" / "data"
DEFAULT_HYBRID_DB_PATH = DEFAULT_RESEARCH_SYSTEM_DATA_DIR / "hybrid_orchestrator.db"


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_jsonl_safe(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    items: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict):
                        items.append(obj)
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []
    if limit is not None and len(items) > limit:
        return items[-limit:]
    return items


def load_research_system_state(data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load read-only snapshot of `research_system/data/`."""
    root = (data_dir or DEFAULT_RESEARCH_SYSTEM_DATA_DIR).resolve()
    if not root.exists() or not root.is_dir():
        return {
            "active": False,
            "data_dir": str(root),
            "cycles": [],
            "latest_cycle": None,
            "tasks": [],
            "messages": [],
            "artifacts": [],
            "human_requests": [],
            "pending_human_requests": [],
            "experiments_index": [],
            "latest_reviewer_audit": None,
            "latest_analysis_report": None,
            "latest_literature_survey": None,
        }

    # 1. Checkpoints / Cycles
    cycles: List[Dict[str, Any]] = []
    ckpt_dir = root / "checkpoints"
    if ckpt_dir.exists() and ckpt_dir.is_dir():
        for ckpt_file in sorted(ckpt_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = _read_json_safe(ckpt_file)
            if data:
                cycles.append(data)
    cycles.sort(key=lambda c: str(c.get("updated_at") or c.get("started_at") or ""), reverse=True)
    latest_cycle = cycles[0] if cycles else None

    # 2. Task queue
    tq_data = _read_json_safe(root / "task_queue.json") or {}
    raw_tasks = tq_data.get("tasks") if isinstance(tq_data.get("tasks"), list) else []
    tasks = [t for t in raw_tasks if isinstance(t, dict)]

    # 3. Inter-agent messages
    messages = _read_jsonl_safe(root / "messages.jsonl", limit=300)

    # 4. Human intervention requests
    human_requests: List[Dict[str, Any]] = []
    hr_dir = root / "human_requests"
    if hr_dir.exists() and hr_dir.is_dir():
        for hr_file in sorted(hr_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = _read_json_safe(hr_file)
            if data:
                human_requests.append(data)
    pending_human_requests = [
        req for req in human_requests if str(req.get("status", "")).lower() == "pending"
    ]

    # 5. Experiments index
    experiments_index = _read_jsonl_safe(root / "experiments_index.jsonl", limit=200)

    # 6. Artifacts manifest & reports (prefer latest cycle if present)
    artifacts: List[Dict[str, Any]] = []
    latest_reviewer_audit: Optional[Dict[str, Any]] = None
    latest_analysis_report: Optional[Dict[str, Any]] = None
    latest_literature_survey: Optional[Dict[str, Any]] = None

    art_root = root / "artifacts"
    if art_root.exists() and art_root.is_dir():
        cycle_dirs: List[Path] = []
        if latest_cycle and latest_cycle.get("cycle_id"):
            preferred_dir = art_root / str(latest_cycle["cycle_id"])
            if preferred_dir.exists() and preferred_dir.is_dir():
                cycle_dirs.append(preferred_dir)
        for d in sorted(art_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if d.is_dir() and d not in cycle_dirs:
                cycle_dirs.append(d)

        for cdir in cycle_dirs:
            manifest = _read_json_safe(cdir / "artifacts_manifest.json")
            if manifest and isinstance(manifest.get("artifacts"), list):
                for item in manifest["artifacts"]:
                    if isinstance(item, dict):
                        artifacts.append(item)
            if latest_reviewer_audit is None:
                latest_reviewer_audit = _read_json_safe(cdir / "reviewer_audit.json")
            if latest_analysis_report is None:
                latest_analysis_report = _read_json_safe(cdir / "analysis_report.json")
            if latest_literature_survey is None:
                latest_literature_survey = _read_json_safe(cdir / "literature_survey.json")

    active = bool(cycles or tasks or messages or artifacts or human_requests or experiments_index)
    return {
        "active": active,
        "data_dir": str(root),
        "cycles": cycles,
        "latest_cycle": latest_cycle,
        "tasks": tasks,
        "messages": messages,
        "artifacts": artifacts,
        "human_requests": human_requests,
        "pending_human_requests": pending_human_requests,
        "experiments_index": experiments_index,
        "latest_reviewer_audit": latest_reviewer_audit,
        "latest_analysis_report": latest_analysis_report,
        "latest_literature_survey": latest_literature_survey,
    }


def load_hybrid_orchestrator_state(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load read-only snapshot from SQLite `hybrid_orchestrator.db` plus agy-hybrid verification evidence."""
    path = (db_path or DEFAULT_HYBRID_DB_PATH).resolve()
    agy_hybrid_verify_dir = DEFAULT_RESEARCH_SYSTEM_DATA_DIR / "agy_hybrid_verification" / "research_system_data"
    agy_hybrid_state = (
        load_research_system_state(agy_hybrid_verify_dir)
        if agy_hybrid_verify_dir.is_dir()
        else None
    )

    empty: Dict[str, Any] = {
        "active": False,
        "db_path": str(path),
        "missions": [],
        "latest_mission": None,
        "tasks": [],
        "workers": [],
        "messages": [],
        "file_locks": [],
        "approvals": [],
        "pending_approvals": [],
        "quota_snapshot": None,
        "agy_hybrid_verification": agy_hybrid_state,
    }
    if not path.is_file():
        return empty

    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
    except Exception:
        return empty

    try:
        missions = [dict(r) for r in conn.execute("SELECT * FROM missions ORDER BY created_at DESC LIMIT 50").fetchall()]
        for m in missions:
            m["require_approval"] = bool(m.get("require_approval", 0))

        tasks: List[Dict[str, Any]] = []
        for r in conn.execute("SELECT * FROM tasks ORDER BY priority DESC, created_at ASC").fetchall():
            d = dict(r)
            d["dependencies"] = json.loads(d.pop("dependencies_json", "[]") or "[]")
            d["target_files"] = json.loads(d.pop("target_files_json", "[]") or "[]")
            d["artifacts"] = json.loads(d.pop("artifacts_json", "[]") or "[]")
            try:
                d["result"] = json.loads(d.pop("result_json", "{}") or "{}")
            except json.JSONDecodeError:
                d["result"] = {}
            d["allow_subagents"] = bool(d.get("allow_subagents", 1))
            d["read_only"] = bool(d.get("read_only", 0))
            tasks.append(d)

        workers = [dict(r) for r in conn.execute("SELECT * FROM workers ORDER BY worker_id ASC").fetchall()]

        messages: List[Dict[str, Any]] = []
        for r in conn.execute("SELECT * FROM messages ORDER BY created_at DESC LIMIT 200").fetchall():
            d = dict(r)
            d["artifact_refs"] = json.loads(d.pop("artifact_refs_json", "[]") or "[]")
            messages.append(d)
        messages.reverse()

        file_locks = [dict(r) for r in conn.execute("SELECT * FROM file_locks ORDER BY acquired_at ASC").fetchall()]
        approvals = [dict(r) for r in conn.execute("SELECT * FROM approvals ORDER BY requested_at DESC LIMIT 50").fetchall()]
        pending_approvals = [a for a in approvals if str(a.get("status", "")).lower() == "pending"]

        q_row = conn.execute("SELECT * FROM quota_snapshots ORDER BY captured_at DESC LIMIT 1").fetchone()
        quota_snapshot: Optional[Dict[str, Any]] = None
        if q_row:
            qd = dict(q_row)
            qd["available"] = bool(qd.get("available", 0))
            try:
                qd["payload"] = json.loads(qd.pop("payload_json", "{}") or "{}")
            except json.JSONDecodeError:
                qd["payload"] = {}
            quota_snapshot = qd

        return {
            "active": bool(missions or tasks or workers or messages),
            "db_path": str(path),
            "missions": missions,
            "latest_mission": missions[0] if missions else None,
            "tasks": tasks,
            "workers": workers,
            "messages": messages,
            "file_locks": file_locks,
            "approvals": approvals,
            "pending_approvals": pending_approvals,
            "quota_snapshot": quota_snapshot,
            "agy_hybrid_verification": agy_hybrid_state,
        }
    except Exception:
        return empty
    finally:
        conn.close()
