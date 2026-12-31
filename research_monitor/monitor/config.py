"""Workspace-scoped configuration and directory paths."""

import os
from pathlib import Path
import sys

MONITOR_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = MONITOR_ROOT.parent

DATA_DIR = MONITOR_ROOT / "data"
AGENTS_DIR = DATA_DIR / "agents"
EXPERIMENTS_DIR = DATA_DIR / "experiments"
NOTES_DIR = DATA_DIR / "notes"
LOG_ARCHIVES_DIR = DATA_DIR / "log_archives"
CODE_SNAPSHOTS_DIR = DATA_DIR / "code_snapshots"
SCRIPTS_DIR = MONITOR_ROOT / "scripts"


def _resolve_venv_python() -> Path:
    env_py = os.environ.get("RESEARCH_SWARM_PYTHON", "").strip()
    if env_py:
        return Path(env_py).expanduser()
    for candidate in (
        WORKSPACE_ROOT / ".venv" / "bin" / "python",
        MONITOR_ROOT / ".venv" / "bin" / "python",
    ):
        if candidate.exists():
            return candidate
    return Path(sys.executable)


VENV_PYTHON = _resolve_venv_python()

RESEARCH_LOG_FILE = NOTES_DIR / "research_log.jsonl"
CODE_BASELINE_FILE = CODE_SNAPSHOTS_DIR / "baseline.json"
WORKSPACE_TMUX_SOCKET = DATA_DIR / "tmux.sock"


def ensure_directories() -> None:
    """Create all monitor data directories strictly within the repository workspace."""
    for directory in (
        DATA_DIR,
        AGENTS_DIR,
        EXPERIMENTS_DIR,
        NOTES_DIR,
        LOG_ARCHIVES_DIR,
        CODE_SNAPSHOTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
