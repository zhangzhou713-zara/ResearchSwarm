"""Unified experiment record index and SHA-256 verified artifact archive."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
import uuid

from .config import DEFAULT_PATHS, ResearchPaths, get_role_spec


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


class ExperimentRegistry:
    """File-locked registry for experiment runs and SHA-256 verified artifacts."""

    def __init__(self, paths: ResearchPaths = DEFAULT_PATHS) -> None:
        self.paths = paths
        self.index_path = paths.experiments_index_path.resolve()
        self.index_lock_path = self.index_path.parent / f".{self.index_path.name}.lock"
        self.artifacts_dir = paths.artifacts_dir.resolve()
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _locked_file(self, lock_path: Path) -> Iterator[None]:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _allowed_artifact_roots(self) -> List[Path]:
        roots = [
            self.paths.project_root,
            self.paths.data_dir,
            self.paths.monitor_data_dir,
            self.paths.sphere_extension_dir,
        ]
        # Remove duplicates while preserving order
        unique: List[Path] = []
        seen: set[str] = set()
        for r in roots:
            resolved = r.resolve()
            key = str(resolved)
            if key not in seen:
                seen.add(key)
                unique.append(resolved)
        return unique

    def _validate_artifact_path(self, path: Path) -> Path:
        resolved = path.resolve()
        if not any(_is_within(resolved, root) for root in self._allowed_artifact_roots()):
            raise ValueError(
                f"Artifact path '{resolved}' is outside allowed workspace roots "
                f"({[str(r) for r in self._allowed_artifact_roots()]})"
            )
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Artifact file does not exist: {resolved}")
        return resolved

    def record_experiment_run(
        self,
        run_id: str,
        cycle_id: str,
        role: str,
        problem: str,
        algorithm: str,
        dimension: int,
        seed: int,
        status: str,
        run_dir: Path | str,
        created_at: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record a managed experiment run with `metrics.jsonl` SHA-256 to `experiments_index.jsonl`."""
        role_spec = get_role_spec(role)
        resolved_dir = Path(run_dir).resolve()
        metrics_path = resolved_dir / "metrics.jsonl"
        log_path = resolved_dir / "run.log"
        meta_path = resolved_dir / "meta.json"
        state_path = resolved_dir / "state.json"

        metrics_sha256 = compute_sha256(metrics_path) if metrics_path.is_file() else ""

        record: Dict[str, Any] = {
            "run_id": str(run_id),
            "cycle_id": str(cycle_id),
            "role": role_spec.role,
            "problem": str(problem),
            "algorithm": str(algorithm),
            "dimension": int(dimension),
            "seed": int(seed),
            "status": str(status),
            "run_dir": str(resolved_dir),
            "metrics_path": str(metrics_path),
            "log_path": str(log_path) if log_path.exists() else "",
            "meta_path": str(meta_path) if meta_path.exists() else "",
            "state_path": str(state_path) if state_path.exists() else "",
            "metrics_sha256": metrics_sha256,
            "created_at": created_at or _utc_now(),
        }
        if extra:
            for k, v in extra.items():
                if k not in record:
                    record[k] = v

        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._locked_file(self.index_lock_path):
            with self.index_path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
        return record

    def list_experiment_runs(self, cycle_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Read experiment run records from `experiments_index.jsonl`."""
        with self._locked_file(self.index_lock_path):
            if not self.index_path.exists():
                return []
            runs: List[Dict[str, Any]] = []
            with self.index_path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        item = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(item, dict):
                        continue
                    if cycle_id is not None and item.get("cycle_id") != cycle_id:
                        continue
                    runs.append(item)
            return runs

    def _manifest_path(self, cycle_id: str) -> Path:
        return self.artifacts_dir / cycle_id / "artifacts_manifest.json"

    def _manifest_lock_path(self, cycle_id: str) -> Path:
        return self.artifacts_dir / cycle_id / ".artifacts_manifest.json.lock"

    def _read_manifest_unlocked(self, manifest_path: Path, cycle_id: str) -> Dict[str, Any]:
        if not manifest_path.exists():
            return {"cycle_id": cycle_id, "artifacts": []}
        raw = manifest_path.read_text(encoding="utf-8").strip()
        if not raw:
            return {"cycle_id": cycle_id, "artifacts": []}
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("artifacts"), list):
            return {"cycle_id": cycle_id, "artifacts": []}
        return data

    def _write_manifest_unlocked(self, manifest_path: Path, payload: Dict[str, Any]) -> None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.parent / f".{manifest_path.name}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, manifest_path)

    def register_artifact(
        self,
        cycle_id: str,
        producer_role: str,
        kind: str,
        path: Path | str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Register an artifact in `<artifacts_dir>/<cycle_id>/artifacts_manifest.json` with SHA-256."""
        norm_role = producer_role.strip().lower()
        if norm_role not in {"system", "orchestrator"}:
            norm_role = get_role_spec(norm_role).role

        resolved = self._validate_artifact_path(Path(path))
        sha256 = compute_sha256(resolved)
        size_bytes = resolved.stat().st_size

        entry: Dict[str, Any] = {
            "artifact_id": f"art_{uuid.uuid4().hex[:12]}",
            "cycle_id": str(cycle_id),
            "producer_role": norm_role,
            "kind": str(kind),
            "path": str(resolved),
            "sha256": sha256,
            "size_bytes": int(size_bytes),
            "metadata": dict(metadata or {}),
            "created_at": _utc_now(),
        }

        manifest_path = self._manifest_path(cycle_id)
        lock_path = self._manifest_lock_path(cycle_id)
        with self._locked_file(lock_path):
            manifest = self._read_manifest_unlocked(manifest_path, cycle_id)
            artifacts = [
                a for a in manifest["artifacts"] if str(a.get("path", "")) != str(resolved)
            ]
            artifacts.append(entry)
            manifest["artifacts"] = artifacts
            self._write_manifest_unlocked(manifest_path, manifest)

        return entry

    def list_artifacts(self, cycle_id: str) -> List[Dict[str, Any]]:
        """List all registered artifacts for a cycle."""
        manifest_path = self._manifest_path(cycle_id)
        lock_path = self._manifest_lock_path(cycle_id)
        with self._locked_file(lock_path):
            manifest = self._read_manifest_unlocked(manifest_path, cycle_id)
            return list(manifest["artifacts"])

    def verify_artifact_integrity(self, cycle_id: str) -> Dict[str, Any]:
        """Recompute SHA-256 and size for every registered artifact in a cycle."""
        artifacts = self.list_artifacts(cycle_id)
        verified = 0
        mismatches: List[str] = []

        for item in artifacts:
            art_path = Path(str(item.get("path", "")))
            expected_sha = str(item.get("sha256", ""))
            expected_size = item.get("size_bytes")
            label = f"{item.get('kind', 'artifact')} ({art_path})"

            if not any(_is_within(art_path, root) for root in self._allowed_artifact_roots()):
                mismatches.append(f"Outside allowed workspace roots: {label}")
                continue
            if not art_path.exists() or not art_path.is_file():
                mismatches.append(f"Missing artifact file: {label}")
                continue

            actual_sha = compute_sha256(art_path)
            actual_size = art_path.stat().st_size
            if actual_sha != expected_sha:
                mismatches.append(
                    f"SHA-256 mismatch for {label}: expected {expected_sha}, got {actual_sha}"
                )
                continue
            if expected_size is not None and int(actual_size) != int(expected_size):
                mismatches.append(
                    f"Size mismatch for {label}: expected {expected_size}, got {actual_size}"
                )
                continue
            verified += 1

        return {
            "ok": len(mismatches) == 0,
            "verified": verified,
            "mismatches": mismatches,
        }
