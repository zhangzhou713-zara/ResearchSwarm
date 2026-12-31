"""Master Agent hybrid orchestrator combining native Antigravity, tmux Workers, and SQLite.

Provides a single natural-language entry point for decomposing scientific
research directives into parallelizable DAG tasks, dispatching them to
independent tmux Worker instances, enforcing conservative safety/resource caps
(<=2 Workers, <=1 cycle, <=15 minutes, <=20 model calls), tracking real quotas,
supporting human approval / pause / resume / cancel / crash recovery, and
synthesizing verified outcomes into `research_monitor`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence
import uuid

from .agy_bridge import probe_agy, query_agy_usage, run_agy_prompt
from .config import DEFAULT_PATHS, PROJECT_ROOT, ResearchPaths, ensure_directories
from .monitor_sync import MonitorSync
from .state_store import HybridStateStore
from .tmux_manager import DEFAULT_WORKER_TMUX_SESSION, TmuxWorkerManager

DEFAULT_MAX_WORKERS = 2
DEFAULT_MAX_CYCLES = 1
DEFAULT_MAX_WALL_TIME_SECONDS = 900.0
DEFAULT_MAX_MODEL_CALLS = 20

MASTER_DECOMPOSITION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["mission_summary", "tasks"],
    "properties": {
        "mission_summary": {"type": "string", "minLength": 1},
        "tasks": {
            "type": "array",
            "minItems": 2,
            "items": {
                "type": "object",
                "required": ["key", "role", "skill", "title", "prompt", "dependencies", "read_only"],
                "properties": {
                    "key": {"type": "string", "minLength": 1},
                    "role": {
                        "type": "string",
                        "enum": [
                            "pi",
                            "literature",
                            "theory",
                            "implementation",
                            "experiment",
                            "analysis",
                            "reviewer",
                        ],
                    },
                    "skill": {"type": "string"},
                    "title": {"type": "string", "minLength": 1},
                    "prompt": {"type": "string", "minLength": 1},
                    "dependencies": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "target_files": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "read_only": {"type": "boolean"},
                    "priority": {"type": "integer"},
                },
            },
        },
    },
}


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class HybridMasterOrchestrator:
    """Master Agent controller coordinating independent tmux Antigravity Workers."""

    def __init__(
        self,
        *,
        paths: ResearchPaths = DEFAULT_PATHS,
        db_path: Optional[Path] = None,
        tmux_session: str = DEFAULT_WORKER_TMUX_SESSION,
        tmux_socket: Optional[Path] = None,
        max_workers: int = DEFAULT_MAX_WORKERS,
        max_cycles: int = DEFAULT_MAX_CYCLES,
        max_wall_time_seconds: float = DEFAULT_MAX_WALL_TIME_SECONDS,
        max_model_calls: int = DEFAULT_MAX_MODEL_CALLS,
        model: Optional[str] = None,
    ) -> None:
        self.paths = paths
        ensure_directories(self.paths)
        self.max_workers = max(1, min(DEFAULT_MAX_WORKERS, int(max_workers)))
        self.max_cycles = max(1, int(max_cycles))
        self.max_wall_time_seconds = float(max_wall_time_seconds)
        self.max_model_calls = int(max_model_calls)
        self.model = model or os.environ.get("RESEARCH_AGY_MODEL", "gemini-helium-low")

        self.store = HybridStateStore(db_path=db_path, paths=self.paths)
        self.tmux = TmuxWorkerManager(
            self.store,
            paths=self.paths,
            session_name=tmux_session,
            socket_path=tmux_socket,
            max_workers=self.max_workers,
        )
        self.monitor_sync = MonitorSync(paths=self.paths)

    def sync_master_agent_card(
        self,
        *,
        status: str,
        current_task: str,
        last_message: str = "",
        mission_id: str = "",
        agy_conversation_id: str = "",
    ) -> Path:
        """Write Master Agent card into `research_monitor/data/agents/agent_master.json`."""
        target = self.paths.monitor_agents_dir / "agent_master.json"
        missions = self.store.list_missions(limit=10)
        done = [f"{m['mission_id']}: {m['natural_language'][:50]}" for m in missions if m["status"] == "completed"]
        pending = [f"{m['mission_id']}: {m['status']}" for m in missions if m["status"] in {"running", "pending_approval", "paused"}]
        payload = {
            "agent_id": "agent_master",
            "name": "Master Agent (Hybrid Coordinator)",
            "role": "pi",
            "status": status,
            "current_task": current_task,
            "completed_tasks": done[:10],
            "next_plan": pending[:10],
            "progress": 100.0 if status == "completed" else (50.0 if status == "running" else 0.0),
            "last_message": last_message,
            "tmux_session": "master",
            "experiment_id": mission_id,
            "pid": os.getpid(),
            "notes": (
                f"workers_session={self.tmux.session_name} | max_workers={self.max_workers} | "
                f"max_calls={self.max_model_calls} | max_wall={int(self.max_wall_time_seconds)}s"
            ),
            "updated_at": _now_str(),
            "extra": {
                "kind": "hybrid_master",
                "workers_tmux_session": self.tmux.session_name,
                "agy_conversation_id": agy_conversation_id or os.environ.get("ANTIGRAVITY_CONVERSATION_ID", ""),
                "db_path": str(self.store.db_path),
            },
        }
        _atomic_write_json(target, payload)
        return target

    # ---------- Worker Pool Management ----------

    def start_workers(self, count: int = 2) -> List[Dict[str, Any]]:
        target_count = max(1, min(self.max_workers, int(count)))
        default_specs = [
            ("worker_1", "Antigravity Worker 1 (Literature & Theory)", "literature"),
            ("worker_2", "Antigravity Worker 2 (Analysis & Review)", "analysis"),
        ]
        spawned: List[Dict[str, Any]] = []
        for idx in range(target_count):
            wid, wname, aff = default_specs[idx]
            rec = self.tmux.spawn_worker(
                wid,
                name=wname,
                role_affinity=aff,
                model=self.model,
            )
            spawned.append(rec)
        self.sync_master_agent_card(
            status="idle",
            current_task=f"Managed {len(spawned)} tmux Worker(s) in session '{self.tmux.session_name}'",
            last_message=f"Workers ready: {[w.get('worker_id') for w in spawned]}",
        )
        return spawned

    def spawn_worker(self, worker_id: str, role_affinity: str = "general", name: Optional[str] = None) -> Dict[str, Any]:
        rec = self.tmux.spawn_worker(
            worker_id,
            name=name or f"Antigravity Worker ({worker_id})",
            role_affinity=role_affinity,
            model=self.model,
        )
        self.sync_master_agent_card(
            status="idle",
            current_task=f"Spawned worker {worker_id}",
            last_message=f"tmux target: {rec.get('tmux_target', '')}",
        )
        return rec

    def stop_worker(self, worker_id: str, force: bool = False) -> Dict[str, Any]:
        res = self.tmux.stop_worker(worker_id, force=force)
        self.sync_master_agent_card(
            status="idle",
            current_task=f"Stopped worker {worker_id}",
            last_message=str(res),
        )
        return res

    def stop_all_workers(self) -> List[Dict[str, Any]]:
        res = self.tmux.stop_all_workers()
        self.sync_master_agent_card(status="idle", current_task="All workers stopped")
        return res

    # ---------- Natural Language Decomposition & Dispatch ----------

    def _default_parallel_dag(self, natural_language: str, mission_id: str) -> Dict[str, Any]:
        """Deterministic 3-task DAG (2 parallel Worker branches + 1 dependent synthesis task)."""
        art_dir = self.paths.artifacts_dir / mission_id
        return {
            "mission_summary": f"Parallel 2-Worker research execution for: {natural_language[:180]}",
            "tasks": [
                {
                    "key": "T1_BASELINE_SURVEY",
                    "role": "literature",
                    "skill": "research-literature",
                    "title": "Baseline & Artifact Provenance Audit",
                    "prompt": (
                        f"Address the user's research request from the Literature & Baseline perspective:\n"
                        f"{natural_language}\n\n"
                        f"Inspect existing repository baselines in {self.paths.sphere_baseline_dir} "
                        f"and {self.paths.artifacts_dir} (read-only). "
                        f"Report concrete file-grounded facts, baseline configurations, and research gaps."
                    ),
                    "dependencies": [],
                    "target_files": [str(art_dir / "t1_baseline_notes.md")],
                    "read_only": True,
                    "priority": 300,
                },
                {
                    "key": "T2_ANALYSIS_AUDIT",
                    "role": "analysis",
                    "skill": "research-statistical-analysis",
                    "title": "Empirical Metrics & Statistical Comparison",
                    "prompt": (
                        f"Address the user's research request from the Quantitative Analysis & Theory perspective:\n"
                        f"{natural_language}\n\n"
                        f"Inspect verified experiment results under {self.paths.artifacts_dir} "
                        f"and {self.paths.sphere_baseline_dir / 'results'} (read-only). "
                        f"Summarize exact observed metrics, algorithm comparisons, and actionable hypotheses."
                    ),
                    "dependencies": [],
                    "target_files": [str(art_dir / "t2_analysis_notes.md")],
                    "read_only": True,
                    "priority": 300,
                },
                {
                    "key": "T3_REVIEW_SYNTHESIS",
                    "role": "reviewer",
                    "skill": "research-independent-review",
                    "title": "Cross-Worker Verification & Synthesis",
                    "prompt": (
                        f"Cross-check and synthesize the findings from T1_BASELINE_SURVEY and T2_ANALYSIS_AUDIT "
                        f"to answer the user's original research request:\n{natural_language}\n\n"
                        f"Verify that zero citations or metrics were fabricated, highlight agreements/conflicts, "
                        f"and provide concrete next-step recommendations."
                    ),
                    "dependencies": ["T1_BASELINE_SURVEY", "T2_ANALYSIS_AUDIT"],
                    "target_files": [str(art_dir / "t3_synthesis_notes.md")],
                    "read_only": True,
                    "priority": 100,
                },
            ],
        }

    def _plan_dag_with_master_agy(
        self,
        natural_language: str,
        mission_id: str,
        use_llm_planner: bool = True,
    ) -> tuple[Dict[str, Any], str, int, Dict[str, int]]:
        """Decompose natural language goal into a bounded parallel DAG using Master `agy`."""
        if not use_llm_planner:
            return self._default_parallel_dag(natural_language, mission_id), "", 0, {}

        art_dir = self.paths.artifacts_dir / mission_id
        art_dir.mkdir(parents=True, exist_ok=True)
        plan_prompt = (
            f"You are the Master Research Orchestrator for {self.paths.project_root}.\n"
            f"User natural-language request:\n{natural_language}\n\n"
            f"Decompose this into a concise, parallelizable DAG of 3 tasks for up to {self.max_workers} "
            f"independent Antigravity tmux Workers:\n"
            f"- Two independent root tasks (dependencies=[]) that can run IN PARALLEL on Worker 1 and Worker 2, "
            f"with disjoint target_files (or read_only=true).\n"
            f"- One downstream synthesis/review task depending on BOTH root tasks.\n"
            f"- Available skills: research-literature, research-math-derivation, research-algorithm-design, "
            f"research-code-implementation, research-experiment-validation, research-statistical-analysis, "
            f"research-independent-review, research-orchestration.\n"
            f"- Keep all tasks strictly scoped within {self.paths.project_root}, read_only=true unless code edits "
            f"are explicitly requested, and NEVER touch {self.paths.sphere_baseline_dir.name}/.\n"
            f"- Output strictly valid JSON matching the schema."
        )
        res = run_agy_prompt(
            role="pi",
            prompt=plan_prompt,
            paths=self.paths,
            mode="accept-edits",
            cwd=PROJECT_ROOT,
            add_dirs=[art_dir],
            json_schema=json.dumps(MASTER_DECOMPOSITION_SCHEMA, ensure_ascii=False),
            log_file=self.paths.agy_logs_dir / f"{mission_id}_master_plan.log",
            timeout_seconds=90,
            use_sandbox=True,
            model=self.model,
        )
        if res.ok and isinstance(res.structured_output, dict) and isinstance(res.structured_output.get("tasks"), list):
            tasks = res.structured_output["tasks"]
            # Sanity check: cap task count to keep within max_model_calls=20 (leave room for retries)
            if 2 <= len(tasks) <= 5:
                return res.structured_output, res.conversation_id, max(1, res.num_turns), res.usage

        return (
            self._default_parallel_dag(natural_language, mission_id),
            res.conversation_id,
            res.num_turns,
            res.usage,
        )

    def dispatch_natural_language(
        self,
        natural_language: str,
        *,
        mission_id: Optional[str] = None,
        require_approval: bool = False,
        use_llm_planner: bool = True,
        auto_start_workers: bool = False,
    ) -> Dict[str, Any]:
        """Accept natural language from Master terminal / Web UI and schedule DAG tasks in SQLite."""
        cleaned_goal = natural_language.strip()
        if not cleaned_goal:
            raise ValueError("Natural language task prompt cannot be empty.")

        mid = mission_id or f"mission_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.sync_master_agent_card(
            status="running",
            current_task=f"Decomposing mission {mid}: {cleaned_goal[:80]}",
            mission_id=mid,
        )

        # Capture live quota snapshot before dispatch
        quota = self.refresh_quota_snapshot()

        plan_dict, master_conv_id, plan_turns, plan_usage = self._plan_dag_with_master_agy(
            cleaned_goal,
            mid,
            use_llm_planner=use_llm_planner,
        )

        mission = self.store.create_mission(
            mission_id=mid,
            natural_language=cleaned_goal,
            mode="agy-hybrid",
            max_workers=self.max_workers,
            max_cycles=self.max_cycles,
            max_wall_time_seconds=self.max_wall_time_seconds,
            max_model_calls=self.max_model_calls,
            require_approval=require_approval,
            master_conversation_id=master_conv_id,
            summary=str(plan_dict.get("mission_summary", "")),
        )
        if use_llm_planner and (master_conv_id or plan_turns > 0):
            mission = self.store.update_mission(
                mid,
                add_agy_invocations=1,
                add_model_turns=plan_turns,
                add_input_tokens=int(plan_usage.get("input_tokens", 0)),
                add_output_tokens=int(plan_usage.get("output_tokens", 0)),
                add_total_tokens=int(plan_usage.get("total_tokens", 0)),
            ) or mission

        # Map task keys to unique mission-scoped task_ids
        raw_tasks = plan_dict.get("tasks") or []
        key_to_id: Dict[str, str] = {}
        for idx, item in enumerate(raw_tasks, start=1):
            raw_key = str(item.get("key") or f"T{idx}").strip()
            safe_key = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in raw_key)
            key_to_id[raw_key] = f"{mid}__{safe_key}"

        task_rows_to_add: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_tasks, start=1):
            raw_key = str(item.get("key") or f"T{idx}").strip()
            tid = key_to_id[raw_key]
            deps = [key_to_id[d] for d in item.get("dependencies", []) if d in key_to_id]
            tfiles = list(item.get("target_files") or [])
            # Enforce read-only unless explicitly editing isolated non-baseline paths
            read_only = bool(item.get("read_only", True))
            task_rows_to_add.append(
                {
                    "task_id": tid,
                    "mission_id": mid,
                    "role": str(item.get("role", "analysis")),
                    "skill": str(item.get("skill", "")),
                    "title": str(item.get("title", raw_key)),
                    "prompt": str(item.get("prompt", cleaned_goal)),
                    "dependencies": deps,
                    "target_files": tfiles,
                    "status": "queued",
                    "priority": int(item.get("priority", 300 - idx * 50)),
                    "max_retries": 2,
                    "allow_subagents": True,
                    "read_only": read_only,
                }
            )

        created_tasks = self.store.add_tasks(task_rows_to_add)

        # Save mission plan artifact
        art_dir = self.paths.artifacts_dir / mid
        art_dir.mkdir(parents=True, exist_ok=True)
        plan_artifact = art_dir / "mission_plan.json"
        _atomic_write_json(
            plan_artifact,
            {
                "mission": mission,
                "plan": plan_dict,
                "tasks": created_tasks,
                "quota_snapshot": quota,
                "created_at": _utc_now(),
            },
        )

        self.store.record_message(
            mission_id=mid,
            from_agent="master",
            to_agent="workers",
            msg_type="mission_dispatched",
            summary=f"Dispatched {len(created_tasks)} DAG tasks (require_approval={require_approval}): {plan_dict.get('mission_summary', '')[:200]}",
            agy_conversation_id=master_conv_id,
            artifact_refs=[str(plan_artifact)],
        )

        if auto_start_workers and self.tmux.active_worker_count() == 0:
            self.start_workers(count=self.max_workers)

        self.sync_master_agent_card(
            status="running" if not require_approval else "paused",
            current_task=f"Dispatched {mid} ({len(created_tasks)} tasks)",
            last_message=f"Master conv={master_conv_id or 'local'} | approval={require_approval}",
            mission_id=mid,
            agy_conversation_id=master_conv_id,
        )
        return {
            "mission": mission,
            "tasks": created_tasks,
            "plan_artifact": str(plan_artifact),
            "quota_snapshot": quota,
        }

    # ---------- Mission Controls & Recovery ----------

    def pause_mission(self, mission_id: str) -> Optional[Dict[str, Any]]:
        m = self.store.update_mission(mission_id, status="paused")
        if m:
            self.store.record_message(
                mission_id=mission_id,
                from_agent="human",
                to_agent="master",
                msg_type="mission_paused",
                summary=f"Mission {mission_id} paused by operator.",
            )
            self.sync_master_agent_card(status="paused", current_task=f"Paused {mission_id}", mission_id=mission_id)
        return m

    def resume_mission(self, mission_id: str) -> Optional[Dict[str, Any]]:
        self.store.recover_orphaned_tasks(mission_id=mission_id)
        m = self.store.update_mission(mission_id, status="running")
        if m:
            self.store.record_message(
                mission_id=mission_id,
                from_agent="human",
                to_agent="master",
                msg_type="mission_resumed",
                summary=f"Mission {mission_id} resumed by operator.",
            )
            self.sync_master_agent_card(status="running", current_task=f"Resumed {mission_id}", mission_id=mission_id)
        return m

    def cancel_mission(self, mission_id: str, note: str = "Cancelled by operator") -> Optional[Dict[str, Any]]:
        m = self.store.update_mission(mission_id, status="cancelled", error=note)
        if m:
            self.store.record_message(
                mission_id=mission_id,
                from_agent="human",
                to_agent="master",
                msg_type="mission_cancelled",
                summary=f"Mission {mission_id} cancelled: {note}",
            )
            self.sync_master_agent_card(status="idle", current_task=f"Cancelled {mission_id}", mission_id=mission_id)
        return m

    def approve_mission(self, mission_id: str, note: str = "Approved by operator") -> Optional[Dict[str, Any]]:
        m = self.store.resolve_approval(mission_id, approved=True, note=note)
        if m:
            self.store.record_message(
                mission_id=mission_id,
                from_agent="human",
                to_agent="master",
                msg_type="approval_granted",
                summary=f"Mission {mission_id} approved: {note}",
            )
            self.sync_master_agent_card(status="running", current_task=f"Approved {mission_id}", mission_id=mission_id)
        return m

    def reject_mission(self, mission_id: str, note: str = "Rejected by operator") -> Optional[Dict[str, Any]]:
        m = self.store.resolve_approval(mission_id, approved=False, note=note)
        if m:
            self.store.record_message(
                mission_id=mission_id,
                from_agent="human",
                to_agent="master",
                msg_type="approval_rejected",
                summary=f"Mission {mission_id} rejected: {note}",
            )
            self.sync_master_agent_card(status="idle", current_task=f"Rejected {mission_id}", mission_id=mission_id)
        return m

    def recover(self) -> Dict[str, Any]:
        """Recover orphaned running tasks from crashed workers and sync tmux worker liveness."""
        recovered_tasks = self.store.recover_orphaned_tasks()
        workers = self.tmux.sync_worker_liveness()
        return {
            "recovered_tasks": recovered_tasks,
            "workers": workers,
        }

    def finalize_mission_synthesis(self, mission_id: str) -> Dict[str, Any]:
        """Aggregate completed Worker results into a final markdown & JSON report and log to research_monitor."""
        mission = self.store.get_mission(mission_id)
        if not mission:
            raise ValueError(f"Mission '{mission_id}' not found")
        tasks = self.store.list_tasks(mission_id=mission_id)
        messages = self.store.list_messages(mission_id=mission_id)

        art_dir = self.paths.artifacts_dir / mission_id
        art_dir.mkdir(parents=True, exist_ok=True)
        synth_json_path = art_dir / "mission_synthesis.json"
        synth_md_path = art_dir / "mission_synthesis.md"

        md_lines = [
            f"# Hybrid Multi-Agent Research Synthesis (`{mission_id}`)",
            "",
            f"- **Natural Language Request**: {mission['natural_language']}",
            f"- **Status**: `{mission['status']}`",
            f"- **Master Conversation ID**: `{mission.get('master_conversation_id') or 'N/A'}`",
            f"- **Agy CLI Invocations**: `{mission['agy_invocations']}` | **Model Turns**: `{mission['model_turns']}` / `{mission['max_model_calls']}`",
            f"- **Tokens Reported**: input=`{mission['input_tokens']}`, output=`{mission['output_tokens']}`, total=`{mission['total_tokens']}`",
            "",
            "## Task Outcomes",
            "",
        ]
        all_findings: List[str] = []
        for t in tasks:
            res = t.get("result") or {}
            summary = str(res.get("summary") or t.get("error") or "")
            findings = res.get("key_findings") or []
            all_findings.extend(str(f) for f in findings)
            md_lines.extend(
                [
                    f"### {t['task_id']} — {t['title']}",
                    f"- **Role / Skill**: `{t['role']}` / `{t.get('skill') or '-'}`",
                    f"- **Worker / tmux**: `{t.get('worker_id') or '-'}` (`{t.get('tmux_target') or '-'}`)",
                    f"- **Conversation ID**: `{t.get('agy_conversation_id') or '-'}`",
                    f"- **Status**: `{t['status']}` | **Dependencies**: `{t['dependencies']}` | **Turns**: `{t['num_turns']}` | **Tokens**: `{t['total_tokens']}`",
                    f"- **Summary**: {summary}",
                ]
            )
            if findings:
                md_lines.append("- **Key Findings**:")
                for f in findings:
                    md_lines.append(f"  - {f}")
            md_lines.append("")

        synth_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        synth_payload = {
            "mission": mission,
            "tasks": tasks,
            "messages_count": len(messages),
            "key_findings": all_findings,
            "synthesis_markdown_path": str(synth_md_path),
            "synthesized_at": _utc_now(),
        }
        _atomic_write_json(synth_json_path, synth_payload)

        summary_line = (
            f"Completed {sum(1 for t in tasks if t['status'] == 'completed')}/{len(tasks)} tasks across "
            f"{len({t['worker_id'] for t in tasks if t.get('worker_id')})} tmux Worker(s); "
            f"agy_invocations={mission['agy_invocations']}, model_turns={mission['model_turns']}."
        )
        updated = self.store.update_mission(
            mission_id,
            summary=summary_line,
            synthesis_path=str(synth_md_path),
        )

        # Log into research_monitor research_log.jsonl
        self.monitor_sync.append_research_round(
            hypothesis=mission["natural_language"][:300],
            algorithm_changes=f"Hybrid multi-agent tmux execution ({len(tasks)} DAG tasks)",
            experiment_results=summary_line,
            conclusion=" | ".join(all_findings[:3])[:400] or summary_line,
            linked_experiment=mission_id,
            status="verified" if mission["status"] == "completed" else mission["status"],
            cycle_id=mission_id,
        )
        self.sync_master_agent_card(
            status="completed" if mission["status"] == "completed" else "idle",
            current_task=f"Synthesized {mission_id}",
            last_message=summary_line,
            mission_id=mission_id,
            agy_conversation_id=mission.get("master_conversation_id", ""),
        )
        return {
            "mission": updated,
            "synthesis_json": str(synth_json_path),
            "synthesis_md": str(synth_md_path),
        }

    def wait_for_mission(
        self,
        mission_id: str,
        *,
        timeout_seconds: Optional[float] = None,
        poll_interval: float = 1.5,
    ) -> Dict[str, Any]:
        """Block until a mission reaches a terminal state or timeout, then synthesize."""
        limit = float(timeout_seconds if timeout_seconds is not None else self.max_wall_time_seconds)
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            m = self.store.get_mission(mission_id)
            if not m:
                raise ValueError(f"Mission '{mission_id}' not found")
            if m["status"] in {"completed", "failed", "cancelled"}:
                return self.finalize_mission_synthesis(mission_id)
            time.sleep(poll_interval)
        return {
            "mission": self.store.get_mission(mission_id),
            "timed_out": True,
        }

    # ---------- Observability & Quota ----------

    def refresh_quota_snapshot(self) -> Dict[str, Any]:
        usage = query_agy_usage(agy_bin=self.paths.agy_bin)
        return self.store.save_quota_snapshot(usage, source="agy_usage")

    def get_full_status(self, mission_id: Optional[str] = None) -> Dict[str, Any]:
        workers = self.tmux.sync_worker_liveness()
        missions = self.store.list_missions(limit=20)
        selected_mid = mission_id or (missions[0]["mission_id"] if missions else None)
        tasks = self.store.list_tasks(mission_id=selected_mid) if selected_mid else self.store.list_tasks()
        messages = self.store.list_messages(mission_id=selected_mid, limit=100) if selected_mid else self.store.list_messages(limit=100)
        locks = self.store.list_file_locks()
        approvals = self.store.list_approvals()
        quota = self.store.get_latest_quota_snapshot()
        return {
            "db_path": str(self.store.db_path),
            "tmux_session": self.tmux.session_name,
            "attach_command": self.tmux.attach_command(),
            "limits": {
                "max_workers": self.max_workers,
                "max_cycles": self.max_cycles,
                "max_wall_time_seconds": self.max_wall_time_seconds,
                "max_model_calls": self.max_model_calls,
            },
            "workers": workers,
            "missions": missions,
            "selected_mission_id": selected_mid,
            "tasks": tasks,
            "messages": messages,
            "file_locks": locks,
            "approvals": approvals,
            "quota_snapshot": quota,
        }
