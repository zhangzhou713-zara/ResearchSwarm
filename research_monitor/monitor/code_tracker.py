"""Workspace code modification tracker (git-aware + lightweight baseline diff fallback)."""

from __future__ import annotations

from datetime import datetime
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List

from .config import CODE_BASELINE_FILE, CODE_SNAPSHOTS_DIR, WORKSPACE_ROOT, ensure_directories

TRACKED_EXTENSIONS = {".py", ".json", ".toml", ".md", ".sh", ".yaml", ".yml", ".txt"}
EXCLUDED_PARTS = {".venv", "__pycache__", ".git", "results", "logs", "data", ".DS_Store"}
BASELINE_TEXTS_FILE = CODE_SNAPSHOTS_DIR / "baseline_texts.json"
MAX_DIFF_FILE_BYTES = 128 * 1024


def _is_tracked_code_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() not in TRACKED_EXTENSIONS:
        return False
    rel_parts = set(path.relative_to(WORKSPACE_ROOT).parts)
    return not bool(rel_parts & EXCLUDED_PARTS)


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def scan_workspace_code_files() -> Dict[str, Dict[str, Any]]:
    """Scan code files strictly inside the repository workspace."""
    snapshot: Dict[str, Dict[str, Any]] = {}
    for path in sorted(WORKSPACE_ROOT.rglob("*")):
        if not _is_tracked_code_file(path):
            continue
        rel = str(path.relative_to(WORKSPACE_ROOT))
        try:
            stat = path.stat()
            snapshot[rel] = {
                "sha256": _hash_file(path),
                "size": stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            }
        except OSError:
            continue
    return snapshot


def save_code_baseline() -> Dict[str, Any]:
    """Capture current workspace code snapshot and text copies for unified diffs."""
    ensure_directories()
    files = scan_workspace_code_files()
    payload = {
        "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "files": files,
    }
    CODE_BASELINE_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    texts: Dict[str, str] = {}
    for rel, info in files.items():
        if info["size"] <= MAX_DIFF_FILE_BYTES:
            try:
                texts[rel] = (WORKSPACE_ROOT / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    BASELINE_TEXTS_FILE.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    return payload


def get_code_changes() -> Dict[str, Any]:
    """Return git status/diff if in a git repo, plus file-level changes and diffs against baseline."""
    ensure_directories()
    current = scan_workspace_code_files()

    if not CODE_BASELINE_FILE.exists():
        baseline = save_code_baseline()
    else:
        try:
            baseline = json.loads(CODE_BASELINE_FILE.read_text(encoding="utf-8"))
        except Exception:
            baseline = save_code_baseline()

    base_texts: Dict[str, str] = {}
    if BASELINE_TEXTS_FILE.exists():
        try:
            base_texts = json.loads(BASELINE_TEXTS_FILE.read_text(encoding="utf-8"))
        except Exception:
            base_texts = {}

    base_files = baseline.get("files", {})
    added: List[str] = []
    modified: List[str] = []
    deleted: List[str] = []
    diffs: Dict[str, str] = {}

    for rel, info in current.items():
        if rel not in base_files:
            added.append(rel)
        elif base_files[rel].get("sha256") != info.get("sha256"):
            modified.append(rel)
            if rel in base_texts and info["size"] <= MAX_DIFF_FILE_BYTES:
                try:
                    new_text = (WORKSPACE_ROOT / rel).read_text(encoding="utf-8", errors="replace")
                    udiff = "".join(
                        difflib.unified_diff(
                            base_texts[rel].splitlines(keepends=True),
                            new_text.splitlines(keepends=True),
                            fromfile=f"baseline/{rel}",
                            tofile=f"current/{rel}",
                            n=2,
                        )
                    )
                    if udiff:
                        diffs[rel] = udiff[:6000]
                except OSError:
                    pass

    for rel in base_files:
        if rel not in current:
            deleted.append(rel)

    recent_files = sorted(
        [
            {"file": rel, "mtime": info["mtime"], "size_bytes": info["size"]}
            for rel, info in current.items()
        ],
        key=lambda x: x["mtime"],
        reverse=True,
    )[:20]

    git_info: Dict[str, Any] = {"is_git_repo": False, "status": "", "diff_stat": ""}
    if (WORKSPACE_ROOT / ".git").exists():
        git_info["is_git_repo"] = True
        try:
            st = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(WORKSPACE_ROOT),
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            df = subprocess.run(
                ["git", "diff", "--stat"],
                cwd=str(WORKSPACE_ROOT),
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            git_info["status"] = st.stdout.strip()
            git_info["diff_stat"] = df.stdout.strip()
        except Exception as exc:
            git_info["status"] = f"git 查询异常: {exc}"

    return {
        "baseline_captured_at": baseline.get("captured_at", ""),
        "added": added,
        "modified": modified,
        "deleted": deleted,
        "diffs": diffs,
        "recent_files": recent_files,
        "total_tracked_files": len(current),
        "git": git_info,
    }
