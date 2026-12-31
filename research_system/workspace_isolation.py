"""Isolated workspace management (`git_worktree` / `isolated_snapshot`) and merge gate.

Ensures multi-role and concurrent code edits occur in isolated workspace copies
and are promoted to canonical targets only after Stage Gate 2 approval and full
base-manifest conflict verification under `fcntl.flock`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import difflib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, Iterator, List, Optional

from .config import DEFAULT_PATHS, PROJECT_ROOT, ResearchPaths, get_role_spec

IGNORED_DIR_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache"})
IGNORED_SUFFIXES = (".pyc", ".pyo")


class WorkspaceError(Exception):
    """Base exception for workspace isolation errors."""


class WorkspaceNotFoundError(WorkspaceError):
    """Raised when a workspace_id does not exist."""


class ConflictError(WorkspaceError):
    """Raised when promotion is unapproved or target diverged from base_manifest."""


@dataclass(frozen=True)
class WorkspaceHandle:
    """Metadata handle for an isolated workspace."""

    workspace_id: str
    owner_role: str
    backend: str
    source_dir: str
    workspace_root: str
    workspace_dir: str
    base_manifest_path: str
    created_at: str
    status: str = "active"
    branch_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkspaceDiff:
    """Structured diff and conflict report for an isolated workspace."""

    workspace_id: str
    source_dir: str
    target_dir: str
    added: List[str]
    modified: List[str]
    deleted: List[str]
    diffs: Dict[str, str]
    patch_text: str
    base_conflicts: List[Dict[str, str]] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.deleted)

    @property
    def has_conflicts(self) -> bool:
        return bool(self.base_conflicts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromoteResult:
    """Result returned by `promote_workspace`."""

    workspace_id: str
    target_dir: str
    added: List[str]
    modified: List[str]
    deleted: List[str]
    patch_diff_path: str
    promoted_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _should_ignore(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts[:-1]:
        if part in IGNORED_DIR_NAMES:
            return True
    name = rel_parts[-1]
    if name in IGNORED_DIR_NAMES or name.endswith(IGNORED_SUFFIXES):
        return True
    return False


def _scan_manifest(root: Path) -> Dict[str, Dict[str, Any]]:
    manifest: Dict[str, Dict[str, Any]] = {}
    if not root.exists():
        return manifest
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIR_NAMES)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root)
            if _should_ignore(rel.parts):
                continue
            rel_posix = rel.as_posix()
            manifest[rel_posix] = {
                "sha256": _sha256_file(fpath),
                "size": fpath.stat().st_size,
            }
    return manifest


def _copy_tree_clean(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIR_NAMES)
        rel_dir = Path(dirpath).relative_to(src)
        (dst / rel_dir).mkdir(parents=True, exist_ok=True)
        for fname in sorted(filenames):
            src_file = Path(dirpath) / fname
            rel = src_file.relative_to(src)
            if _should_ignore(rel.parts):
                continue
            shutil.copy2(src_file, dst / rel)


def _find_git_root(path: Path) -> Optional[Path]:
    cur = path.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _unified_file_diff(
    rel_path: str,
    base_bytes: Optional[bytes],
    ws_bytes: Optional[bytes],
) -> str:
    if base_bytes is not None and b"\x00" in base_bytes:
        return f"Binary file a/{rel_path} and b/{rel_path} differ\n"
    if ws_bytes is not None and b"\x00" in ws_bytes:
        return f"Binary file a/{rel_path} and b/{rel_path} differ\n"

    a_lines = (
        base_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
        if base_bytes is not None
        else []
    )
    b_lines = (
        ws_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
        if ws_bytes is not None
        else []
    )
    fromfile = "/dev/null" if base_bytes is None else f"a/{rel_path}"
    tofile = "/dev/null" if ws_bytes is None else f"b/{rel_path}"
    return "".join(
        difflib.unified_diff(a_lines, b_lines, fromfile=fromfile, tofile=tofile)
    )


class WorkspaceManager:
    """Manages isolated workspaces and conflict-checked promotions."""

    def __init__(
        self,
        workspaces_dir: Optional[Path] = None,
        paths: ResearchPaths = DEFAULT_PATHS,
    ) -> None:
        self.workspaces_dir = (workspaces_dir or paths.workspaces_dir).resolve()
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)
        self.locks_dir = self.workspaces_dir / ".locks"
        self.locks_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _target_lock(self, target_dir: Path) -> Iterator[None]:
        digest = hashlib.sha256(str(target_dir.resolve()).encode("utf-8")).hexdigest()[:16]
        lock_file_path = self.locks_dir / f"promote_{digest}.lock"
        with lock_file_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _ws_root(self, workspace_id: str) -> Path:
        return self.workspaces_dir / workspace_id

    def _load_meta(self, workspace_id: str) -> Dict[str, Any]:
        meta_path = self._ws_root(workspace_id) / "workspace_meta.json"
        if not meta_path.exists():
            raise WorkspaceNotFoundError(f"Workspace '{workspace_id}' not found.")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def _save_meta(self, workspace_id: str, meta: Dict[str, Any]) -> None:
        meta_path = self._ws_root(workspace_id) / "workspace_meta.json"
        tmp = meta_path.parent / f".workspace_meta.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, meta_path)

    def get_workspace(self, workspace_id: str) -> WorkspaceHandle:
        meta = self._load_meta(workspace_id)
        return WorkspaceHandle(
            workspace_id=meta["workspace_id"],
            owner_role=meta["owner_role"],
            backend=meta["backend"],
            source_dir=meta["source_dir"],
            workspace_root=meta["workspace_root"],
            workspace_dir=meta["workspace_dir"],
            base_manifest_path=meta["base_manifest_path"],
            created_at=meta["created_at"],
            status=meta.get("status", "active"),
            branch_name=meta.get("branch_name", ""),
        )

    def create_workspace(
        self,
        workspace_id: str,
        owner_role: str,
        source_dir: Path,
        backend: str = "auto",
    ) -> WorkspaceHandle:
        """Create an isolated workspace (`git_worktree` if `.git` exists, else `isolated_snapshot`)."""
        role_spec = get_role_spec(owner_role)
        src_resolved = source_dir.resolve()
        if not src_resolved.exists() or not src_resolved.is_dir():
            raise WorkspaceError(f"source_dir does not exist or is not a directory: {src_resolved}")

        ws_root = self._ws_root(workspace_id)
        if ws_root.exists():
            raise WorkspaceError(f"Workspace '{workspace_id}' already exists at {ws_root}")

        ws_root.mkdir(parents=True, exist_ok=True)
        base_snapshot_dir = ws_root / "base_snapshot"
        base_manifest = _scan_manifest(src_resolved)
        base_manifest_path = ws_root / "base_manifest.json"
        base_manifest_path.write_text(
            json.dumps(base_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _copy_tree_clean(src_resolved, base_snapshot_dir)

        git_root = _find_git_root(src_resolved)
        chosen_backend = backend
        if backend == "auto":
            use_wt = False
            if git_root is not None:
                try:
                    rel_check = src_resolved.relative_to(git_root).as_posix()
                    ls_proc = subprocess.run(
                        ["git", "-C", str(git_root), "ls-files", "--", rel_check],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    use_wt = ls_proc.returncode == 0 and bool(ls_proc.stdout.strip())
                except ValueError:
                    use_wt = False
            chosen_backend = "git_worktree" if use_wt else "isolated_snapshot"
        elif backend not in {"git_worktree", "isolated_snapshot"}:
            raise ValueError(f"Unsupported workspace backend '{backend}'")

        branch_name = ""
        if chosen_backend == "git_worktree":
            if git_root is None:
                raise WorkspaceError("git_worktree backend requested but no .git repository found.")
            wt_root = ws_root / "worktree"
            branch_name = f"rs/{workspace_id}"
            proc = subprocess.run(
                ["git", "-C", str(git_root), "worktree", "add", "-b", branch_name, str(wt_root)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                shutil.rmtree(ws_root, ignore_errors=True)
                raise WorkspaceError(
                    f"git worktree add failed: {proc.stderr.strip() or proc.stdout.strip()}"
                )
            rel_src = src_resolved.relative_to(git_root)
            ws_dir = (wt_root / rel_src).resolve()
        else:
            ws_dir = (ws_root / "files").resolve()
            _copy_tree_clean(src_resolved, ws_dir)

        created_at = _utc_now()
        meta = {
            "workspace_id": workspace_id,
            "owner_role": role_spec.role,
            "backend": chosen_backend,
            "source_dir": str(src_resolved),
            "git_root": str(git_root) if git_root else "",
            "workspace_root": str(ws_root),
            "workspace_dir": str(ws_dir),
            "base_snapshot_dir": str(base_snapshot_dir),
            "base_manifest_path": str(base_manifest_path),
            "branch_name": branch_name,
            "created_at": created_at,
            "status": "active",
        }
        self._save_meta(workspace_id, meta)
        return WorkspaceHandle(
            workspace_id=workspace_id,
            owner_role=role_spec.role,
            backend=chosen_backend,
            source_dir=str(src_resolved),
            workspace_root=str(ws_root),
            workspace_dir=str(ws_dir),
            base_manifest_path=str(base_manifest_path),
            created_at=created_at,
            status="active",
            branch_name=branch_name,
        )

    def compute_diff(
        self,
        workspace_id: str,
        target_dir: Optional[Path] = None,
    ) -> WorkspaceDiff:
        """Compute added/modified/deleted files, unified diffs, and base_manifest conflicts."""
        meta = self._load_meta(workspace_id)
        ws_dir = Path(meta["workspace_dir"])
        if not ws_dir.exists():
            raise WorkspaceError(
                f"Workspace working directory missing (already cleaned up?): {ws_dir}"
            )
        resolved_target = (target_dir or Path(meta["source_dir"])).resolve()
        base_manifest: Dict[str, Dict[str, Any]] = json.loads(
            Path(meta["base_manifest_path"]).read_text(encoding="utf-8")
        )
        base_snapshot_dir = Path(meta["base_snapshot_dir"])

        ws_manifest = _scan_manifest(ws_dir)
        target_manifest = _scan_manifest(resolved_target)

        added = sorted(p for p in ws_manifest if p not in base_manifest)
        deleted = sorted(p for p in base_manifest if p not in ws_manifest)
        modified = sorted(
            p
            for p in ws_manifest
            if p in base_manifest and ws_manifest[p]["sha256"] != base_manifest[p]["sha256"]
        )

        diffs: Dict[str, str] = {}
        patch_parts: List[str] = []

        for rel_path in added:
            ws_bytes = (ws_dir / rel_path).read_bytes()
            d = _unified_file_diff(rel_path, None, ws_bytes)
            diffs[rel_path] = d
            if d:
                patch_parts.append(d)

        for rel_path in modified:
            base_file = base_snapshot_dir / rel_path
            base_bytes = base_file.read_bytes() if base_file.exists() else b""
            ws_bytes = (ws_dir / rel_path).read_bytes()
            d = _unified_file_diff(rel_path, base_bytes, ws_bytes)
            diffs[rel_path] = d
            if d:
                patch_parts.append(d)

        for rel_path in deleted:
            base_file = base_snapshot_dir / rel_path
            base_bytes = base_file.read_bytes() if base_file.exists() else b""
            d = _unified_file_diff(rel_path, base_bytes, None)
            diffs[rel_path] = d
            if d:
                patch_parts.append(d)

        base_conflicts: List[Dict[str, str]] = []

        for rel_path in added:
            if rel_path in target_manifest:
                if target_manifest[rel_path]["sha256"] != ws_manifest[rel_path]["sha256"]:
                    base_conflicts.append(
                        {
                            "path": rel_path,
                            "change": "added",
                            "reason": "Target already has path with a different SHA-256.",
                            "base_sha256": "",
                            "target_sha256": target_manifest[rel_path]["sha256"],
                            "workspace_sha256": ws_manifest[rel_path]["sha256"],
                        }
                    )

        for rel_path in modified:
            base_sha = base_manifest[rel_path]["sha256"]
            if rel_path not in target_manifest:
                base_conflicts.append(
                    {
                        "path": rel_path,
                        "change": "modified",
                        "reason": "Target path was deleted since base_manifest was captured.",
                        "base_sha256": base_sha,
                        "target_sha256": "",
                        "workspace_sha256": ws_manifest[rel_path]["sha256"],
                    }
                )
            elif target_manifest[rel_path]["sha256"] != base_sha:
                base_conflicts.append(
                    {
                        "path": rel_path,
                        "change": "modified",
                        "reason": "Target path SHA-256 diverged from base_manifest.",
                        "base_sha256": base_sha,
                        "target_sha256": target_manifest[rel_path]["sha256"],
                        "workspace_sha256": ws_manifest[rel_path]["sha256"],
                    }
                )

        for rel_path in deleted:
            base_sha = base_manifest[rel_path]["sha256"]
            if rel_path not in target_manifest:
                base_conflicts.append(
                    {
                        "path": rel_path,
                        "change": "deleted",
                        "reason": "Target path is already missing (diverged from base_manifest).",
                        "base_sha256": base_sha,
                        "target_sha256": "",
                        "workspace_sha256": "",
                    }
                )
            elif target_manifest[rel_path]["sha256"] != base_sha:
                base_conflicts.append(
                    {
                        "path": rel_path,
                        "change": "deleted",
                        "reason": "Target path was modified since base_manifest; refusing blind delete.",
                        "base_sha256": base_sha,
                        "target_sha256": target_manifest[rel_path]["sha256"],
                        "workspace_sha256": "",
                    }
                )

        return WorkspaceDiff(
            workspace_id=workspace_id,
            source_dir=meta["source_dir"],
            target_dir=str(resolved_target),
            added=added,
            modified=modified,
            deleted=deleted,
            diffs=diffs,
            patch_text="\n".join(patch_parts),
            base_conflicts=base_conflicts,
        )

    def promote_workspace(
        self,
        workspace_id: str,
        target_dir: Optional[Path] = None,
        *,
        gate_approved: bool,
        archive_dir: Optional[Path] = None,
    ) -> PromoteResult:
        """Promote verified workspace changes to target_dir under `fcntl.flock`."""
        if not gate_approved:
            raise ConflictError(
                f"Cannot promote workspace '{workspace_id}': Stage Gate 2 approval required (gate_approved=False)."
            )

        meta = self._load_meta(workspace_id)
        resolved_target = (target_dir or Path(meta["source_dir"])).resolve()
        ws_dir = Path(meta["workspace_dir"])

        with self._target_lock(resolved_target):
            diff = self.compute_diff(workspace_id, target_dir=resolved_target)
            if diff.has_conflicts:
                details = "; ".join(f"{c['path']} ({c['reason']})" for c in diff.base_conflicts)
                raise ConflictError(
                    f"Workspace '{workspace_id}' promotion blocked by base_manifest conflict(s): {details}"
                )

            resolved_target.mkdir(parents=True, exist_ok=True)
            patch_path = self._ws_root(workspace_id) / "patch.diff"
            patch_path.write_text(diff.patch_text, encoding="utf-8")

            if archive_dir is not None:
                archive_dir.mkdir(parents=True, exist_ok=True)
                (archive_dir / f"{workspace_id}_patch.diff").write_text(
                    diff.patch_text, encoding="utf-8"
                )

            for rel_path in [*diff.added, *diff.modified]:
                src_file = ws_dir / rel_path
                dst_file = resolved_target / rel_path
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_dst = dst_file.parent / f".{dst_file.name}.{os.getpid()}.tmp"
                shutil.copy2(src_file, tmp_dst)
                os.replace(tmp_dst, dst_file)

            for rel_path in diff.deleted:
                dst_file = resolved_target / rel_path
                if dst_file.exists():
                    dst_file.unlink()
                parent = dst_file.parent
                while parent != resolved_target and parent.exists():
                    try:
                        parent.rmdir()
                    except OSError:
                        break
                    parent = parent.parent

            promoted_at = _utc_now()
            meta["status"] = "promoted"
            meta["promoted_at"] = promoted_at
            meta["patch_diff_path"] = str(patch_path)
            self._save_meta(workspace_id, meta)

            return PromoteResult(
                workspace_id=workspace_id,
                target_dir=str(resolved_target),
                added=diff.added,
                modified=diff.modified,
                deleted=diff.deleted,
                patch_diff_path=str(patch_path),
                promoted_at=promoted_at,
            )

    def cleanup_workspace(self, workspace_id: str) -> None:
        """Remove temporary workspace copy while preserving patch.diff and metadata."""
        meta = self._load_meta(workspace_id)
        ws_root = Path(meta["workspace_root"])
        backend = meta.get("backend", "isolated_snapshot")

        if backend == "git_worktree":
            git_root = Path(meta["git_root"])
            wt_root = ws_root / "worktree"
            if wt_root.exists() and git_root.exists():
                subprocess.run(
                    ["git", "-C", str(git_root), "worktree", "remove", "--force", str(wt_root)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
        else:
            files_dir = ws_root / "files"
            if files_dir.exists():
                shutil.rmtree(files_dir, ignore_errors=True)

        base_snapshot_dir = ws_root / "base_snapshot"
        if base_snapshot_dir.exists():
            shutil.rmtree(base_snapshot_dir, ignore_errors=True)

        meta["status"] = f"{meta.get('status', 'active')}_cleaned"
        meta["cleaned_at"] = _utc_now()
        self._save_meta(workspace_id, meta)
