"""Structured multi-agent task and plan registry stored in data/agents/."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from .config import AGENTS_DIR, ensure_directories


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip())
    return cleaned or "agent"


def list_agents() -> List[Dict[str, Any]]:
    """Load all structured agent status files from data/agents/*.json."""
    ensure_directories()
    agents: List[Dict[str, Any]] = []
    for path in sorted(AGENTS_DIR.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("agent_id", path.stem)
                data.setdefault("name", path.stem)
                data.setdefault("status", "unknown")
                data.setdefault("current_task", "")
                data.setdefault("completed_tasks", [])
                data.setdefault("next_plan", [])
                data.setdefault("tmux_session", "")
                data.setdefault("experiment_id", "")
                data.setdefault("pid", None)
                data.setdefault("source_file", str(path))
                agents.append(data)
        except Exception:
            continue
    agents.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return agents


def save_agent_state(
    agent_id: str,
    name: str,
    status: str,
    current_task: str,
    completed_tasks: List[str],
    next_plan: List[str],
    tmux_session: str = "",
    experiment_id: str = "",
    pid: Optional[int] = None,
    notes: str = "",
) -> Path:
    """Persist structured state for an AI Agent atomically."""
    ensure_directories()
    safe_id = _safe_id(agent_id)
    target = AGENTS_DIR / f"{safe_id}.json"
    tmp = AGENTS_DIR / f".{safe_id}.json.tmp"
    payload = {
        "agent_id": safe_id,
        "name": name.strip() or safe_id,
        "status": status.strip() or "idle",
        "current_task": current_task.strip(),
        "completed_tasks": [t.strip() for t in completed_tasks if t.strip()],
        "next_plan": [t.strip() for t in next_plan if t.strip()],
        "tmux_session": tmux_session.strip(),
        "experiment_id": experiment_id.strip(),
        "pid": pid,
        "notes": notes.strip(),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp.replace(target)
    return target
