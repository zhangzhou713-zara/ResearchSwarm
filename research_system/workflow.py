"""7-role, 8-stage workflow state machine with gates, retry, checkpoint/resume, human intervention, and budget circuit breakers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import uuid

from .config import (
    DEFAULT_BUDGET,
    DEFAULT_PATHS,
    ResearchBudgetConfig,
    ResearchPaths,
    ensure_directories,
)
from .experiment_registry import ExperimentRegistry
from .messaging import MessageBus
from .monitor_sync import MonitorSync
from .roles.base import ExecutionMode, RoleContext, RoleExecutionResult
from .roles.handlers import DEFAULT_STAGE_HANDLERS, StageHandler, get_role_for_stage
from .task_queue import TaskQueue, TaskRecord
from .workspace_isolation import ConflictError, WorkspaceManager

STAGE_SEQUENCE: Tuple[str, ...] = (
    "S1_PI_PLAN",
    "S2_LITERATURE",
    "S3_THEORY",
    "S4_IMPLEMENTATION",
    "S5_EXPERIMENT",
    "S6_ANALYSIS",
    "S7_REVIEWER",
    "S8_PI_SYNTHESIS",
)

TERMINAL_CYCLE_STATUSES = frozenset(
    {"completed", "failed", "aborted_budget", "aborted_human"}
)

VALID_HUMAN_DECISIONS = frozenset({"approve", "retry_stage", "abort"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _normalize_target_stage(raw_target: str) -> str:
    cleaned = (raw_target or "").strip()
    role_to_stage = {
        "pi": "S1_PI_PLAN",
        "literature": "S2_LITERATURE",
        "theory": "S3_THEORY",
        "implementation": "S4_IMPLEMENTATION",
        "experiment": "S5_EXPERIMENT",
        "analysis": "S6_ANALYSIS",
        "reviewer": "S7_REVIEWER",
    }
    if cleaned.lower() in role_to_stage:
        return role_to_stage[cleaned.lower()]
    base = cleaned.split("_rev")[0]
    if base in STAGE_SEQUENCE and base != "S8_PI_SYNTHESIS":
        return base
    return "S4_IMPLEMENTATION"


class WorkflowOrchestrator:
    """Executes and recovers 7-role scientific research cycles."""

    def __init__(
        self,
        *,
        paths: ResearchPaths = DEFAULT_PATHS,
        budget: ResearchBudgetConfig = DEFAULT_BUDGET,
        mode: ExecutionMode = "deterministic",
        stage_handlers: Optional[Dict[str, StageHandler]] = None,
    ) -> None:
        self.paths = paths
        self.budget = budget
        self.mode: ExecutionMode = mode
        ensure_directories(self.paths)

        self.task_queue = TaskQueue(paths=self.paths)
        self.message_bus = MessageBus(paths=self.paths)
        self.workspace_manager = WorkspaceManager(paths=self.paths)
        self.registry = ExperimentRegistry(paths=self.paths)
        self.monitor_sync = MonitorSync(paths=self.paths)

        self.stage_handlers: Dict[str, StageHandler] = dict(DEFAULT_STAGE_HANDLERS)
        if stage_handlers:
            self.stage_handlers.update(stage_handlers)

        self.cycles_started = 0
        self._stop_requested = False

    def checkpoint_path(self, cycle_id: str) -> Path:
        return self.paths.checkpoints_dir / f"{cycle_id}.json"

    def human_request_path(self, cycle_id: str) -> Path:
        return self.paths.human_requests_dir / f"{cycle_id}.json"

    @property
    def cycles_registry_path(self) -> Path:
        return self.paths.data_dir / "cycles_registry.json"

    @contextmanager
    def _cycles_registry_lock(self) -> Iterator[None]:
        lock_path = self.paths.data_dir / ".cycles_registry.json.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _register_or_check_cycle_budget(
        self,
        cycle_id: str,
        explicit_cycle_number: Optional[int],
    ) -> Tuple[int, bool]:
        """Persist started cycles on disk and check against `budget.max_cycles`.

        Returns `(effective_cycle_number, budget_exceeded)`.
        """
        with self._cycles_registry_lock():
            if self.cycles_registry_path.exists():
                raw = self.cycles_registry_path.read_text(encoding="utf-8").strip()
                reg = json.loads(raw) if raw else {"started_cycles": []}
            else:
                reg = {"started_cycles": []}
            started = [str(c) for c in reg.get("started_cycles", [])]
            prior_distinct = [c for c in started if c != cycle_id]
            persisted_num = len(prior_distinct) + 1
            effective_num = max(
                persisted_num,
                explicit_cycle_number if explicit_cycle_number is not None else self.cycles_started,
            )
            if len(prior_distinct) >= self.budget.max_cycles or effective_num > self.budget.max_cycles:
                return effective_num, True
            if cycle_id not in started:
                started.append(cycle_id)
                _atomic_write_json(self.cycles_registry_path, {"started_cycles": started})
            return effective_num, False

    def load_checkpoint(self, cycle_id: str) -> Dict[str, Any]:
        ckpt_file = self.checkpoint_path(cycle_id)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found for cycle '{cycle_id}': {ckpt_file}")
        return json.loads(ckpt_file.read_text(encoding="utf-8"))

    def save_checkpoint(self, state: Dict[str, Any]) -> Path:
        state["updated_at"] = _utc_now()
        ckpt_file = self.checkpoint_path(str(state["cycle_id"]))
        _atomic_write_json(ckpt_file, state)
        return ckpt_file

    def get_cycle_status(self, cycle_id: str) -> Dict[str, Any]:
        ckpt = self.load_checkpoint(cycle_id)
        tasks = [t.to_dict() for t in self.task_queue.list_tasks(cycle_id=cycle_id)]
        hr_path = self.human_request_path(cycle_id)
        human_request = json.loads(hr_path.read_text(encoding="utf-8")) if hr_path.exists() else None
        return {
            "checkpoint": ckpt,
            "tasks": tasks,
            "human_request": human_request,
        }

    def list_cycles(self) -> List[Dict[str, Any]]:
        if not self.paths.checkpoints_dir.exists():
            return []
        cycles: List[Dict[str, Any]] = []
        for path in sorted(self.paths.checkpoints_dir.glob("*.json"), reverse=True):
            try:
                cycles.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return cycles

    def _build_initial_tasks(self, cycle_id: str) -> List[TaskRecord]:
        backend = "agy_cli" if self.mode == "agy-hybrid" else "local_deterministic"
        specs = [
            ("S1_PI_PLAN", "pi", "Define scientific plan and study matrix", [], 800),
            ("S2_LITERATURE", "literature", "Survey verifiable baseline sources", ["S1_PI_PLAN"], 700),
            ("S3_THEORY", "theory", "Derive mathematical formulation and hypotheses", ["S2_LITERATURE"], 600),
            ("S4_IMPLEMENTATION", "implementation", "Implement candidate optimizer in isolated workspace", ["S3_THEORY"], 500),
            ("S5_EXPERIMENT", "experiment", "Run comparative and ablation benchmarks", ["S4_IMPLEMENTATION"], 400),
            ("S6_ANALYSIS", "analysis", "Compute exact statistics and plots", ["S5_EXPERIMENT"], 300),
            ("S7_REVIEWER", "reviewer", "Perform independent provenance and budget audit", ["S6_ANALYSIS"], 200),
            ("S8_PI_SYNTHESIS", "pi", "Synthesize conclusions and log research round", ["S7_REVIEWER"], 100),
        ]
        tasks: List[TaskRecord] = []
        for stage, role, title, deps, priority in specs:
            tasks.append(
                TaskRecord(
                    task_id=stage,
                    cycle_id=cycle_id,
                    role=role,
                    stage=stage,
                    title=title,
                    dependencies=deps,
                    status="queued",
                    priority=priority,
                    attempt=0,
                    max_retries=self.budget.max_retries_per_task,
                    dispatch_backend=backend,
                )
            )
        return tasks

    def _sync_monitor(
        self,
        state: Dict[str, Any],
        *,
        active_role: Optional[str] = None,
        last_messages: Optional[Dict[str, str]] = None,
    ) -> None:
        cycle_id = str(state["cycle_id"])
        tasks = self.task_queue.list_tasks(cycle_id=cycle_id)
        runs = state.get("experiment_runs") or []
        latest_exp = str(runs[-1].get("run_id", "")) if runs else ""
        backend = "agy_cli" if state.get("mode") == "agy-hybrid" else "local_deterministic"
        self.monitor_sync.sync_all_roles(
            cycle_id,
            tasks,
            active_role=active_role,
            cycle_status=str(state.get("status", "running")),
            dispatch_backend=backend,
            last_messages=last_messages,
            experiment_id=latest_exp,
        )

    def _abort_budget(self, state: Dict[str, Any], reason: str) -> Dict[str, Any]:
        cycle_id = str(state["cycle_id"])
        state["status"] = "aborted_budget"
        state["breaker_reason"] = reason
        for task in self.task_queue.list_tasks(cycle_id=cycle_id):
            if task.status in {"pending", "queued", "running", "retry_scheduled", "waiting_review"}:
                self.task_queue.update_task(
                    task.task_id,
                    status="aborted",
                    clear_worker_pid=True,
                    error=reason,
                )
        self.message_bus.publish(
            cycle_id=cycle_id,
            from_role="orchestrator",
            to_role="pi",
            msg_type="human_escalation",
            task_id=str(state.get("active_task_id", "")),
            summary=f"Budget circuit breaker tripped: {reason}",
        )
        self.save_checkpoint(state)
        self._sync_monitor(state)
        return state

    def request_human_intervention(
        self,
        cycle_id: str,
        reason: str,
        *,
        stage: str = "",
        task_id: str = "",
    ) -> Dict[str, Any]:
        """Pause cycle in `waiting_human` and persist human request file."""
        req_payload: Dict[str, Any] = {
            "cycle_id": cycle_id,
            "status": "pending",
            "reason": reason,
            "stage": stage,
            "task_id": task_id,
            "options": ["approve", "retry_stage", "abort"],
            "requested_at": _utc_now(),
            "resolved_at": "",
            "decision": "",
            "note": "",
        }
        req_path = self.human_request_path(cycle_id)
        _atomic_write_json(req_path, req_payload)

        if self.checkpoint_path(cycle_id).exists():
            state = self.load_checkpoint(cycle_id)
            state["status"] = "waiting_human"
            state["human_request_path"] = str(req_path)
            if stage:
                state["current_stage"] = stage
            if task_id:
                state["active_task_id"] = task_id
            self.save_checkpoint(state)
            role = get_role_for_stage(stage) if stage else "pi"
            self._sync_monitor(state, active_role=role, last_messages={role: reason})

        self.message_bus.publish(
            cycle_id=cycle_id,
            from_role="orchestrator",
            to_role="human",
            msg_type="human_escalation",
            task_id=task_id or stage,
            summary=reason,
            artifact_refs=[str(req_path)],
        )
        return req_payload

    def resolve_human_intervention(
        self,
        cycle_id: str,
        decision: str,
        *,
        note: str = "",
    ) -> Dict[str, Any]:
        """Resolve pending human intervention with `approve`, `retry_stage`, or `abort`."""
        norm_decision = decision.strip().lower()
        if norm_decision not in VALID_HUMAN_DECISIONS:
            raise ValueError(
                f"Invalid decision '{decision}'. Expected one of {sorted(VALID_HUMAN_DECISIONS)}."
            )

        req_path = self.human_request_path(cycle_id)
        if not req_path.exists():
            raise FileNotFoundError(f"No human intervention request found for cycle '{cycle_id}'.")

        req_payload = json.loads(req_path.read_text(encoding="utf-8"))
        req_payload["status"] = "resolved"
        req_payload["decision"] = norm_decision
        req_payload["note"] = note
        req_payload["resolved_at"] = _utc_now()
        _atomic_write_json(req_path, req_payload)

        state = self.load_checkpoint(cycle_id)
        stage = str(req_payload.get("stage") or state.get("current_stage") or STAGE_SEQUENCE[0])
        active_task_id = str(
            req_payload.get("task_id")
            or state.get("active_task_ids", {}).get(stage)
            or stage
        )

        if norm_decision == "abort":
            state["status"] = "aborted_human"
            state["breaker_reason"] = f"Aborted by human intervention: {note or req_payload.get('reason', '')}"
            for t in self.task_queue.list_tasks(cycle_id=cycle_id):
                if t.status in {"pending", "queued", "running", "retry_scheduled", "waiting_review", "blocked_human"}:
                    self.task_queue.update_task(
                        t.task_id,
                        status="aborted",
                        clear_worker_pid=True,
                        error=state["breaker_reason"],
                    )
            self.save_checkpoint(state)
            self._sync_monitor(state)
            return req_payload

        if norm_decision == "approve":
            # Mark blocked/failed task at this stage completed & advance stage index
            try:
                task_rec = self.task_queue.get_task(active_task_id)
                if task_rec.status != "completed":
                    self.task_queue.complete_task(active_task_id)
            except Exception:
                pass
            base_stage = stage.split("_rev")[0]
            if base_stage not in state.get("completed_stages", []):
                state.setdefault("completed_stages", []).append(base_stage)
            if base_stage in STAGE_SEQUENCE:
                idx = STAGE_SEQUENCE.index(base_stage)
                state["current_stage_idx"] = min(len(STAGE_SEQUENCE), idx + 1)
                if state["current_stage_idx"] < len(STAGE_SEQUENCE):
                    state["current_stage"] = STAGE_SEQUENCE[state["current_stage_idx"]]
            state["human_gate_override"] = True
            state["status"] = "running"
            self.save_checkpoint(state)
            self._sync_monitor(state)
            return req_payload

        # norm_decision == "retry_stage"
        try:
            self.task_queue.update_task(
                active_task_id,
                status="queued",
                attempt=0,
                clear_worker_pid=True,
                error="",
            )
        except Exception:
            pass
        base_stage = stage.split("_rev")[0]
        if base_stage in state.get("completed_stages", []):
            state["completed_stages"] = [s for s in state["completed_stages"] if s != base_stage]
        if base_stage in STAGE_SEQUENCE:
            idx = STAGE_SEQUENCE.index(base_stage)
            state["current_stage_idx"] = idx
            state["current_stage"] = base_stage
        state["status"] = "running"
        self.save_checkpoint(state)
        self._sync_monitor(state)
        return req_payload

    def _check_gate_g1(self, state: Dict[str, Any]) -> Tuple[bool, str]:
        """Gate G1 (`gate_plan_theory`): provenance, falsifiable hypotheses, budget feasibility."""
        plan = state.get("plan")
        if not isinstance(plan, dict):
            # Allow lightweight test handlers that populate stage_outputs without full artifacts
            plan = state.get("stage_outputs", {}).get("S1_PI_PLAN", {})
        if isinstance(plan, dict) and plan.get("study_matrix"):
            matrix = plan["study_matrix"]
            eval_budget = int(matrix.get("evaluation_budget", 0))
            planned_runs = int(matrix.get("planned_total_runs", 0))
            if eval_budget > self.budget.max_iterations_per_exp:
                return False, f"Gate G1 budget breach: evaluation_budget {eval_budget} > {self.budget.max_iterations_per_exp}"
            if planned_runs > self.budget.max_exp_runs:
                return False, f"Gate G1 budget breach: planned_total_runs {planned_runs} > {self.budget.max_exp_runs}"

        lit = state.get("literature_survey") or state.get("stage_outputs", {}).get("S2_LITERATURE", {})
        citations = lit.get("citations", []) if isinstance(lit, dict) else []
        if not citations:
            return False, "Gate G1 failed: literature_survey has zero provenance-verified citations."
        for cit in citations:
            stype = cit.get("source_type")
            if stype == "local_file":
                if not cit.get("path") or not cit.get("sha256"):
                    return False, f"Gate G1 failed: local_file citation missing path/sha256: {cit}"
            elif stype == "web_verified":
                if not cit.get("url") or not cit.get("metadata_hash"):
                    return False, f"Gate G1 failed: web_verified citation missing url/metadata_hash: {cit}"
            else:
                return False, f"Gate G1 failed: invalid citation source_type '{stype}'"

        theory = state.get("theory_derivation") or state.get("stage_outputs", {}).get("S3_THEORY", {})
        hyps = theory.get("hypotheses", []) if isinstance(theory, dict) else []
        if not hyps:
            return False, "Gate G1 failed: theory_derivation has zero hypotheses."
        for h in hyps:
            if not h.get("falsification_criterion") or not h.get("null_hypothesis"):
                return False, f"Gate G1 failed: hypothesis lacks falsification_criterion/null_hypothesis: {h}"

        return True, "Gate G1 passed"

    def _check_gate_g2(self, state: Dict[str, Any], artifacts_dir: Path) -> Tuple[bool, str]:
        """Gate G2 (`gate_implementation`): isolated test check, diff conflict check, promote_workspace."""
        cycle_id = str(state["cycle_id"])
        impl = state.get("implementation_report") or state.get("stage_outputs", {}).get("S4_IMPLEMENTATION", {})
        if isinstance(impl, dict) and impl.get("unit_test_passed") is False:
            return False, "Gate G2 failed: isolated unit/smoke test did not pass."

        ws_id = str(state.get("workspace_id") or impl.get("workspace_id") or "")
        if not ws_id:
            return True, "Gate G2 passed (no workspace_id declared by handler)"

        target_dir_str = str(
            state.get("implementation_target_dir")
            or impl.get("target_dir")
            or self.paths.sphere_extension_dir
        )
        target_dir = Path(target_dir_str)
        try:
            diff = self.workspace_manager.compute_diff(ws_id, target_dir=target_dir)
            if diff.has_conflicts:
                return False, f"Gate G2 failed: workspace '{ws_id}' has base_manifest conflicts: {diff.base_conflicts}"
            promote_res = self.workspace_manager.promote_workspace(
                ws_id,
                target_dir=target_dir,
                gate_approved=True,
                archive_dir=artifacts_dir,
            )
            state["promote_result"] = asdict(promote_res)
            patch_path = Path(promote_res.patch_diff_path)
            if patch_path.exists():
                self.registry.register_artifact(
                    cycle_id,
                    "implementation",
                    "workspace_patch",
                    patch_path,
                    metadata={"workspace_id": ws_id},
                )
            self.workspace_manager.cleanup_workspace(ws_id)
            return True, f"Gate G2 passed: promoted workspace {ws_id}"
        except ConflictError as exc:
            return False, f"Gate G2 failed: {exc}"

    def _check_gate_g3(self, state: Dict[str, Any]) -> Tuple[bool, str]:
        """Gate G3 (`gate_experiment`): completeness, status==completed, zero NaN/Inf in metrics.jsonl."""
        exp_summary = state.get("experiment_summary") or state.get("stage_outputs", {}).get("S5_EXPERIMENT", {})
        runs = state.get("experiment_runs") or (
            exp_summary.get("runs", []) if isinstance(exp_summary, dict) else []
        )
        if not runs:
            return False, "Gate G3 failed: zero experiment runs recorded."

        if isinstance(exp_summary, dict):
            failed_runs = int(exp_summary.get("failed_runs", 0))
            if failed_runs > 0:
                return False, f"Gate G3 failed: {failed_runs} experiment run(s) failed."

        for run in runs:
            status = str(run.get("status", ""))
            if status != "completed":
                return False, f"Gate G3 failed: run '{run.get('run_id')}' status is '{status}', expected 'completed'."
            m_path_str = str(run.get("metrics_path", ""))
            if m_path_str and Path(m_path_str).exists():
                m_path = Path(m_path_str)
                rows = 0
                with m_path.open("r", encoding="utf-8") as f:
                    for raw_line in f:
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        row = json.loads(stripped)
                        rows += 1
                        for k in ("loss", "best_loss", "fitness", "best_fitness"):
                            if k in row and row[k] is not None:
                                val = float(row[k])
                                if not math.isfinite(val):
                                    return False, f"Gate G3 failed: non-finite {k} in {m_path}"
                if rows == 0:
                    return False, f"Gate G3 failed: empty metrics.jsonl at {m_path}"
                if rows > self.budget.max_iterations_per_exp:
                    return False, (
                        f"Gate G3 budget breach: {rows} iterations > max_iterations_per_exp "
                        f"({self.budget.max_iterations_per_exp})"
                    )
                expected_iters = run.get("max_iterations")
                if expected_iters is not None and rows != int(expected_iters):
                    return False, (
                        f"Gate G3 failed: run '{run.get('run_id')}' has {rows} rows, expected {expected_iters}"
                    )

        return True, f"Gate G3 passed ({len(runs)} runs verified)"

    def _schedule_revise_tasks(
        self,
        state: Dict[str, Any],
        target_stage: str,
        reason: str,
    ) -> int:
        cycle_id = str(state["cycle_id"])
        norm_target = _normalize_target_stage(target_stage)
        target_idx = STAGE_SEQUENCE.index(norm_target)
        reviewer_idx = STAGE_SEQUENCE.index("S7_REVIEWER")

        active_ids: Dict[str, str] = dict(state.get("active_task_ids", {}))
        prev_task_id = active_ids.get("S7_REVIEWER", "S7_REVIEWER")

        for idx in range(target_idx, reviewer_idx + 1):
            stage_name = STAGE_SEQUENCE[idx]
            base_task_id = active_ids.get(stage_name, stage_name)
            rev_task = self.task_queue.append_revision_task(
                base_task_id,
                dependencies=[prev_task_id],
                description=f"Revision after Gate G4 REVISE: {reason}",
            )
            active_ids[stage_name] = rev_task.task_id
            prev_task_id = rev_task.task_id

        # Update S8_PI_SYNTHESIS dependency to wait for latest reviewer revision
        s8_id = active_ids.get("S8_PI_SYNTHESIS", "S8_PI_SYNTHESIS")
        s8_task = self.task_queue.get_task(s8_id)
        if s8_task.status != "completed":
            # Update dependencies directly via queue JSON or append if needed
            with self.task_queue._locked():
                data = self.task_queue._read_unlocked()
                for t in data["tasks"]:
                    if t["task_id"] == s8_id:
                        t["dependencies"] = [prev_task_id]
                self.task_queue._write_unlocked(data)

        state["active_task_ids"] = active_ids
        state["current_stage_idx"] = target_idx
        state["current_stage"] = norm_target
        state["completed_stages"] = [
            s for s in state.get("completed_stages", []) if s not in STAGE_SEQUENCE[target_idx : reviewer_idx + 1]
        ]
        return target_idx

    def _run_loop(self, state: Dict[str, Any]) -> Dict[str, Any]:
        cycle_id = str(state["cycle_id"])
        artifacts_dir = self.paths.artifacts_dir / cycle_id
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        elapsed_offset = float(state.get("elapsed_seconds", 0.0))
        wall_start = time.monotonic()

        self._stop_requested = False
        is_main_thread = threading.current_thread() is threading.main_thread()
        prev_sigterm = None
        prev_sigint = None

        def _handle_signal(signum: int, _frame: Any) -> None:
            self._stop_requested = True
            state["elapsed_seconds"] = round(elapsed_offset + (time.monotonic() - wall_start), 4)
            state["last_signal"] = signum
            self.save_checkpoint(state)

        if is_main_thread:
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, _handle_signal)
            signal.signal(signal.SIGINT, _handle_signal)

        try:
            while int(state.get("current_stage_idx", 0)) < len(STAGE_SEQUENCE):
                if self._stop_requested:
                    state["elapsed_seconds"] = round(elapsed_offset + (time.monotonic() - wall_start), 4)
                    self.save_checkpoint(state)
                    return state

                elapsed_total = elapsed_offset + (time.monotonic() - wall_start)
                state["elapsed_seconds"] = round(elapsed_total, 4)

                # Budget circuit breakers checked before every transition
                if elapsed_total > self.budget.max_wall_time_seconds:
                    return self._abort_budget(
                        state,
                        f"Exceeded max_wall_time_seconds ({elapsed_total:.2f}s > {self.budget.max_wall_time_seconds}s)",
                    )
                if int(state.get("stage_transitions", 0)) >= self.budget.max_stage_transitions:
                    return self._abort_budget(
                        state,
                        f"Exceeded max_stage_transitions ({state.get('stage_transitions')} >= {self.budget.max_stage_transitions})",
                    )
                if int(state.get("revisions_used", 0)) > self.budget.max_stage_revisions:
                    return self._abort_budget(
                        state,
                        f"Exceeded max_stage_revisions ({state.get('revisions_used')} > {self.budget.max_stage_revisions})",
                    )
                if int(state.get("agy_calls", 0)) > self.budget.max_agy_calls:
                    return self._abort_budget(
                        state,
                        f"Exceeded max_agy_calls ({state.get('agy_calls')} > {self.budget.max_agy_calls})",
                    )
                if int(state.get("exp_runs", 0)) > self.budget.max_exp_runs:
                    return self._abort_budget(
                        state,
                        f"Exceeded max_exp_runs ({state.get('exp_runs')} > {self.budget.max_exp_runs})",
                    )

                idx = int(state["current_stage_idx"])
                stage_name = STAGE_SEQUENCE[idx]
                role = get_role_for_stage(stage_name)
                active_ids: Dict[str, str] = state.setdefault(
                    "active_task_ids", {s: s for s in STAGE_SEQUENCE}
                )
                task_id = active_ids.get(stage_name, stage_name)
                task_rec = self.task_queue.get_task(task_id)

                if task_rec.status == "completed":
                    if stage_name not in state.get("completed_stages", []):
                        state.setdefault("completed_stages", []).append(stage_name)
                    state["current_stage_idx"] = idx + 1
                    state["current_stage"] = (
                        STAGE_SEQUENCE[idx + 1] if (idx + 1) < len(STAGE_SEQUENCE) else "DONE"
                    )
                    self.save_checkpoint(state)
                    continue

                if task_rec.status == "blocked_human":
                    self.request_human_intervention(
                        cycle_id,
                        task_rec.error or f"Task {task_id} blocked waiting for human intervention.",
                        stage=stage_name,
                        task_id=task_id,
                    )
                    return self.load_checkpoint(cycle_id)

                state["stage_transitions"] = int(state.get("stage_transitions", 0)) + 1
                state["current_stage"] = stage_name
                state["active_task_id"] = task_id
                state["status"] = "running"

                backend = "agy_cli" if self.mode == "agy-hybrid" else "local_deterministic"
                started_task = self.task_queue.start_task(
                    task_id,
                    worker_pid=os.getpid(),
                    dispatch_backend=backend,
                )
                self.save_checkpoint(state)
                self._sync_monitor(state, active_role=role)

                remaining_wall = max(1.0, self.budget.max_wall_time_seconds - elapsed_total)
                agy_remaining = max(0, self.budget.max_agy_calls - int(state.get("agy_calls", 0)))

                ctx = RoleContext(
                    cycle_id=cycle_id,
                    stage=stage_name,
                    task=started_task,
                    paths=self.paths,
                    budget=self.budget,
                    mode=self.mode,
                    registry=self.registry,
                    message_bus=self.message_bus,
                    workspace_manager=self.workspace_manager,
                    monitor_sync=self.monitor_sync,
                    cycle_state=state,
                    artifacts_dir=artifacts_dir,
                    revisions_used=int(state.get("revisions_used", 0)),
                    agy_calls_remaining=agy_remaining,
                    remaining_wall_seconds=remaining_wall,
                )

                handler = self.stage_handlers[stage_name]
                try:
                    raw_res = handler(ctx)
                    if isinstance(raw_res, RoleExecutionResult):
                        res = raw_res
                    elif isinstance(raw_res, dict):
                        res = RoleExecutionResult(
                            ok=bool(raw_res.get("ok", True)),
                            summary=str(raw_res.get("summary", f"{stage_name} completed")),
                            artifacts_out=list(raw_res.get("artifacts_out", [])),
                            output_data=dict(raw_res.get("output_data", raw_res)),
                            dispatch_backend=str(raw_res.get("dispatch_backend", backend)),
                            agy_conversation_id=str(raw_res.get("agy_conversation_id", "")),
                            agy_calls_used=int(raw_res.get("agy_calls_used", 0)),
                            exp_runs_used=int(raw_res.get("exp_runs_used", 0)),
                            verdict=str(raw_res.get("verdict", "")),
                            target_stage=str(raw_res.get("target_stage", "")),
                            error=str(raw_res.get("error", "")),
                        )
                    else:
                        raise TypeError(f"Unsupported handler return type: {type(raw_res)}")
                except Exception as exc:
                    res = RoleExecutionResult(
                        ok=False,
                        summary=f"{stage_name} raised exception",
                        error=str(exc),
                    )

                state["agy_calls"] = int(state.get("agy_calls", 0)) + int(res.agy_calls_used)
                state["exp_runs"] = int(state.get("exp_runs", 0)) + int(res.exp_runs_used)
                state["elapsed_seconds"] = round(elapsed_offset + (time.monotonic() - wall_start), 4)

                if self._stop_requested:
                    self.save_checkpoint(state)
                    self._sync_monitor(state, active_role=role)
                    return state

                # Re-check hard resource circuit breakers immediately after execution
                if float(state["elapsed_seconds"]) > self.budget.max_wall_time_seconds:
                    return self._abort_budget(
                        state,
                        f"Exceeded max_wall_time_seconds ({state['elapsed_seconds']}s > {self.budget.max_wall_time_seconds}s)",
                    )
                if int(state["agy_calls"]) > self.budget.max_agy_calls:
                    return self._abort_budget(
                        state,
                        f"Exceeded max_agy_calls ({state['agy_calls']} > {self.budget.max_agy_calls})",
                    )
                if int(state["exp_runs"]) > self.budget.max_exp_runs:
                    return self._abort_budget(
                        state,
                        f"Exceeded max_exp_runs ({state['exp_runs']} > {self.budget.max_exp_runs})",
                    )

                if not res.ok:
                    err_msg = res.error or res.summary or f"{stage_name} failed"
                    updated_task = self.task_queue.schedule_retry_or_fail(task_id, err_msg)
                    if updated_task.status == "retry_scheduled":
                        self.message_bus.publish(
                            cycle_id=cycle_id,
                            from_role=role,
                            to_role="pi",
                            msg_type="retry_notice",
                            task_id=task_id,
                            agy_conversation_id=res.agy_conversation_id,
                            summary=f"Retry {updated_task.attempt}/{updated_task.max_retries}: {err_msg}",
                        )
                        self.save_checkpoint(state)
                        self._sync_monitor(state, active_role=role, last_messages={role: err_msg})
                        continue

                    # Retries exhausted -> escalate to waiting_human
                    self.request_human_intervention(
                        cycle_id,
                        f"Task '{task_id}' exhausted retries ({updated_task.attempt} > {updated_task.max_retries}): {err_msg}",
                        stage=stage_name,
                        task_id=task_id,
                    )
                    return self.load_checkpoint(cycle_id)

                # Stage succeeded
                state.setdefault("stage_outputs", {})[stage_name] = res.output_data
                self.task_queue.complete_task(
                    task_id,
                    artifacts_out=res.artifacts_out,
                    agy_conversation_id=res.agy_conversation_id,
                )
                if res.artifacts_out:
                    self.message_bus.publish(
                        cycle_id=cycle_id,
                        from_role=role,
                        to_role="pi",
                        msg_type="artifact_published",
                        task_id=task_id,
                        agy_conversation_id=res.agy_conversation_id,
                        summary=res.summary,
                        artifact_refs=res.artifacts_out,
                    )

                # Stage Gates
                if stage_name == "S3_THEORY":
                    gate_ok, gate_msg = self._check_gate_g1(state)
                    if not gate_ok:
                        if "budget breach" in gate_msg.lower():
                            return self._abort_budget(state, gate_msg)
                        self.request_human_intervention(cycle_id, gate_msg, stage=stage_name, task_id=task_id)
                        return self.load_checkpoint(cycle_id)

                elif stage_name == "S4_IMPLEMENTATION":
                    gate_ok, gate_msg = self._check_gate_g2(state, artifacts_dir)
                    if not gate_ok:
                        self.request_human_intervention(cycle_id, gate_msg, stage=stage_name, task_id=task_id)
                        return self.load_checkpoint(cycle_id)

                elif stage_name == "S5_EXPERIMENT":
                    gate_ok, gate_msg = self._check_gate_g3(state)
                    if not gate_ok:
                        if "budget breach" in gate_msg.lower():
                            return self._abort_budget(state, gate_msg)
                        self.request_human_intervention(cycle_id, gate_msg, stage=stage_name, task_id=task_id)
                        return self.load_checkpoint(cycle_id)

                elif stage_name == "S7_REVIEWER":
                    verdict = (res.verdict or str(res.output_data.get("verdict", "REJECT"))).upper()
                    self.message_bus.publish(
                        cycle_id=cycle_id,
                        from_role="reviewer",
                        to_role="pi",
                        msg_type="review_verdict",
                        task_id=task_id,
                        agy_conversation_id=res.agy_conversation_id,
                        summary=f"Verdict={verdict}: {res.summary}",
                        artifact_refs=res.artifacts_out,
                    )
                    if verdict == "REVISE":
                        if int(state.get("revisions_used", 0)) >= self.budget.max_stage_revisions:
                            return self._abort_budget(
                                state,
                                f"Exceeded max_stage_revisions ({state.get('revisions_used')} >= {self.budget.max_stage_revisions}) on REVISE",
                            )
                        state["revisions_used"] = int(state.get("revisions_used", 0)) + 1
                        target_stage = res.target_stage or str(res.output_data.get("target_stage") or "S4_IMPLEMENTATION")
                        self._schedule_revise_tasks(state, target_stage, res.summary)
                        self.save_checkpoint(state)
                        self._sync_monitor(state, active_role="reviewer", last_messages={"reviewer": res.summary})
                        continue
                    if verdict != "APPROVE":
                        self.request_human_intervention(
                            cycle_id,
                            f"Gate G4 rejected by Reviewer ({verdict}): {res.summary}",
                            stage=stage_name,
                            task_id=task_id,
                        )
                        return self.load_checkpoint(cycle_id)

                # Advance stage
                if stage_name not in state.get("completed_stages", []):
                    state.setdefault("completed_stages", []).append(stage_name)

                next_idx = idx + 1
                state["current_stage_idx"] = next_idx
                state["current_stage"] = STAGE_SEQUENCE[next_idx] if next_idx < len(STAGE_SEQUENCE) else "DONE"

                if next_idx < len(STAGE_SEQUENCE):
                    next_stage = STAGE_SEQUENCE[next_idx]
                    next_role = get_role_for_stage(next_stage)
                    self.message_bus.publish(
                        cycle_id=cycle_id,
                        from_role=role,
                        to_role=next_role,
                        msg_type="task_handoff",
                        task_id=active_ids.get(next_stage, next_stage),
                        agy_conversation_id=res.agy_conversation_id,
                        summary=f"Handing off from {stage_name} to {next_stage}",
                        artifact_refs=res.artifacts_out,
                    )

                self.save_checkpoint(state)
                self._sync_monitor(state, active_role=role, last_messages={role: res.summary})

            state["status"] = "completed"
            state["current_stage"] = "DONE"
            state["elapsed_seconds"] = round(elapsed_offset + (time.monotonic() - wall_start), 4)
            self.save_checkpoint(state)
            self._sync_monitor(state)
            return state
        finally:
            if is_main_thread and prev_sigterm is not None and prev_sigint is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)

    def run_cycle(
        self,
        *,
        cycle_id: Optional[str] = None,
        cycle_number: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Initialize and execute a single 7-role research cycle."""
        self.cycles_started += 1
        cid = cycle_id or f"cycle_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        effective_cycle_num, max_cycles_exceeded = self._register_or_check_cycle_budget(
            cid, cycle_number
        )

        tasks = self._build_initial_tasks(cid)
        self.task_queue.enqueue_many(tasks, overwrite=True)

        state: Dict[str, Any] = {
            "cycle_id": cid,
            "cycle_number": effective_cycle_num,
            "status": "initialized",
            "mode": self.mode,
            "started_at": _utc_now(),
            "updated_at": _utc_now(),
            "elapsed_seconds": 0.0,
            "current_stage_idx": 0,
            "current_stage": STAGE_SEQUENCE[0],
            "active_task_id": STAGE_SEQUENCE[0],
            "active_task_ids": {s: s for s in STAGE_SEQUENCE},
            "completed_stages": [],
            "stage_transitions": 0,
            "revisions_used": 0,
            "agy_calls": 0,
            "exp_runs": 0,
            "budget": self.budget.to_dict(),
            "breaker_reason": "",
            "human_request_path": "",
            "experiment_runs": [],
            "workspace_id": "",
            "promote_result": {},
            "reproduce_command": f"{self.paths.venv_python} -m research_system.cli run-cycle --mode {self.mode} --cycle-id {cid}",
            "role_conversations": {},
            "stage_outputs": {},
        }
        self.save_checkpoint(state)
        self._sync_monitor(state)

        if max_cycles_exceeded or effective_cycle_num > self.budget.max_cycles:
            return self._abort_budget(
                state,
                f"Exceeded max_cycles ({effective_cycle_num} > {self.budget.max_cycles})",
            )

        return self._run_loop(state)

    def resume_cycle(self, cycle_id: str) -> Dict[str, Any]:
        """Resume an interrupted or human-resolved cycle from atomic checkpoint."""
        state = self.load_checkpoint(cycle_id)
        status = str(state.get("status", ""))
        if status in TERMINAL_CYCLE_STATUSES:
            return state

        req_path = self.human_request_path(cycle_id)
        if req_path.exists():
            req_data = json.loads(req_path.read_text(encoding="utf-8"))
            if req_data.get("status") == "pending":
                state["status"] = "waiting_human"
                self.save_checkpoint(state)
                self._sync_monitor(state)
                return state

        recovered = self.task_queue.recover_orphaned_tasks(cycle_id=cycle_id)
        for rec in recovered:
            if rec.status == "blocked_human":
                self.request_human_intervention(
                    cycle_id,
                    f"Orphaned task '{rec.task_id}' exceeded max_retries on recovery.",
                    stage=rec.stage,
                    task_id=rec.task_id,
                )
                return self.load_checkpoint(cycle_id)
            base_stage = rec.stage.split("_rev")[0]
            if base_stage in STAGE_SEQUENCE:
                rec_idx = STAGE_SEQUENCE.index(base_stage)
                if rec_idx < int(state.get("current_stage_idx", 0)):
                    state["current_stage_idx"] = rec_idx
                    state["current_stage"] = base_stage
                if base_stage in state.get("completed_stages", []):
                    state["completed_stages"] = [s for s in state["completed_stages"] if s != base_stage]

        state["status"] = "running"
        self.save_checkpoint(state)
        return self._run_loop(state)
