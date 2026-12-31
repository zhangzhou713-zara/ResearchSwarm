"""Independent tmux Worker daemon running real Antigravity (`agy`) instances.

Each Worker executes inside its own dedicated tmux window so the user can
attach at any time and observe live task claiming, streaming `agy` output,
subagent delegation, artifact creation, and SQLite state updates.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from .agy_bridge import (
    _enrich_prompt_with_role_profile,
    build_agy_command,
    list_available_agy_agents,
    parse_stream_json_events,
)
from .config import DEFAULT_PATHS, PROJECT_ROOT, ResearchPaths, get_role_spec
from .messaging import MessageBus
from .state_store import HybridStateStore

WORKER_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["task_id", "status", "summary", "key_findings"],
    "properties": {
        "task_id": {"type": "string", "minLength": 1},
        "status": {"type": "string", "enum": ["completed", "needs_review", "blocked"]},
        "summary": {"type": "string", "minLength": 1},
        "key_findings": {
            "type": "array",
            "items": {"type": "string"},
        },
        "artifacts_written": {
            "type": "array",
            "items": {"type": "string"},
        },
        "subagents_used": {"type": "boolean"},
        "next_recommendations": {
            "type": "array",
            "items": {"type": "string"},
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


class WorkerDaemon:
    """Long-lived tmux Worker loop executing SQLite DAG tasks via live `agy` CLI."""

    def __init__(
        self,
        *,
        worker_id: str,
        name: str,
        role_affinity: str,
        store: HybridStateStore,
        paths: ResearchPaths,
        tmux_session: str,
        tmux_window: str,
        workspace_dir: Path,
        log_path: Path,
        model: str = "gemini-helium-low",
        poll_interval: float = 1.0,
    ) -> None:
        self.worker_id = worker_id
        self.name = name
        self.role_affinity = role_affinity
        self.store = store
        self.paths = paths
        self.tmux_session = tmux_session
        self.tmux_window = tmux_window
        self.tmux_target = f"{tmux_session}:{tmux_window}" if tmux_session else ""
        self.workspace_dir = workspace_dir.resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path.resolve()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.poll_interval = max(0.3, float(poll_interval))
        self.message_bus = MessageBus(paths=self.paths)
        self._stop = False
        self._active_proc: Optional[subprocess.Popen[str]] = None
        self._completed_titles: List[str] = []

    def _log(self, text: str) -> None:
        line = f"[{_now_str()}] [{self.worker_id}] {text}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def _sync_monitor_agent(
        self,
        *,
        status: str,
        current_task: str = "",
        next_plan: Optional[List[str]] = None,
        last_message: str = "",
        agy_conversation_id: str = "",
        mission_id: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        target = self.paths.monitor_agents_dir / f"{self.worker_id}.json"
        payload: Dict[str, Any] = {
            "agent_id": self.worker_id,
            "name": self.name,
            "role": self.role_affinity,
            "status": status,
            "current_task": current_task,
            "completed_tasks": list(self._completed_titles[-15:]),
            "next_plan": list(next_plan or []),
            "progress": 50.0 if status == "running" else (100.0 if status == "completed" else 0.0),
            "last_message": last_message,
            "tmux_session": self.tmux_target,
            "experiment_id": mission_id,
            "pid": os.getpid() if status != "stopped" else None,
            "notes": f"tmux={self.tmux_target} | model={self.model} | conv={agy_conversation_id or '-'}",
            "updated_at": _now_str(),
            "extra": {
                "kind": "hybrid_tmux_worker",
                "worker_id": self.worker_id,
                "role_affinity": self.role_affinity,
                "tmux_session": self.tmux_session,
                "tmux_window": self.tmux_window,
                "tmux_target": self.tmux_target,
                "agy_conversation_id": agy_conversation_id,
                "mission_id": mission_id,
                "model": self.model,
                "workspace_dir": str(self.workspace_dir),
                **(extra or {}),
            },
        }
        _atomic_write_json(target, payload)

    def _build_task_prompt(self, task: Dict[str, Any], mission: Dict[str, Any]) -> str:
        tid = task["task_id"]
        mid = task["mission_id"]
        role = task["role"]
        skill = task.get("skill") or ""
        deps = task.get("dependencies") or []
        target_files = task.get("target_files") or []

        # Collect upstream dependency summaries/artifacts from SQLite
        dep_context_lines: List[str] = []
        for dep_id in deps:
            dep_task = self.store.get_task(dep_id)
            if dep_task:
                dep_res = dep_task.get("result") or {}
                dep_context_lines.append(
                    f"- Upstream `{dep_id}` (worker={dep_task.get('worker_id')}, "
                    f"conv={dep_task.get('agy_conversation_id')}): "
                    f"summary={dep_res.get('summary', '')}; "
                    f"artifacts={dep_task.get('artifacts', [])}; "
                    f"findings={dep_res.get('key_findings', [])}"
                )

        skill_block = ""
        if skill:
            skill_file = PROJECT_ROOT / ".agents" / "skills" / skill / "SKILL.md"
            if skill_file.is_file():
                skill_block = (
                    f"\n[Assigned Scientific Skill: {skill}]\n"
                    f"Follow the procedure in {skill_file}.\n"
                )

        subagent_note = (
            "You may invoke Antigravity native subagents (`invoke_subagent`) if helpful to decompose "
            "independent read-only checks, while staying concise and within budget."
            if task.get("allow_subagents", True)
            else "Complete this task directly without spawning subagents."
        )

        file_scope_note = (
            f"Allowed write targets (exclusively locked for you): {target_files}"
            if target_files
            else (
                "Operate strictly read-only (--mode plan); do NOT modify repository files and do NOT call "
                "`run_command`/Bash (use only `read_file`, `list_dir`, `find_by_name`, `grep_search`)."
            )
        )

        parts = [
            f"You are independent Antigravity Worker `{self.worker_id}` running inside tmux `{self.tmux_target}`.",
            f"Mission ID: {mid}",
            f"Master Natural-Language Goal: {mission.get('natural_language', '')}",
            f"Task ID: {tid}",
            f"Role: {role}",
            f"Title: {task['title']}",
            skill_block,
            f"Task Instruction:\n{task['prompt']}",
            f"File Scope Policy: {file_scope_note}",
            f"Subagent Policy: {subagent_note}",
        ]
        if dep_context_lines:
            parts.append("Completed Upstream Dependencies:\n" + "\n".join(dep_context_lines))
        parts.append(
            f"Ground every statement strictly in real files/observations in {self.paths.project_root}. "
            "Never fabricate papers, DOIs, or metrics. "
            f"Return JSON matching the required schema with task_id='{tid}'."
        )
        return "\n\n".join(p for p in parts if p)

    def _run_streaming_agy(
        self,
        *,
        task: Dict[str, Any],
        mission: Dict[str, Any],
    ) -> Dict[str, Any]:
        role = task["role"]
        try:
            role_spec = get_role_spec(role)
        except ValueError:
            role_spec = get_role_spec("analysis" if task.get("read_only") else "experiment")

        prompt = self._build_task_prompt(task, mission)
        read_only = bool(task.get("read_only")) or role_spec.read_only
        mode = "plan" if read_only else role_spec.agy_mode

        task_ws_dir: Optional[Path] = None
        cwd = PROJECT_ROOT
        add_dirs: List[Path] = [self.paths.artifacts_dir / task["mission_id"]]
        add_dirs[0].mkdir(parents=True, exist_ok=True)

        if role_spec.requires_isolated_workspace:
            task_ws_dir = (self.workspace_dir / task["task_id"]).resolve()
            task_ws_dir.mkdir(parents=True, exist_ok=True)
            cwd = task_ws_dir
            add_dirs.append(task_ws_dir)

        avail_agents = list_available_agy_agents(agy_bin=self.paths.agy_bin)
        use_agent_flag = role_spec.agy_agent_name in avail_agents
        effective_prompt = prompt if use_agent_flag else _enrich_prompt_with_role_profile(role_spec, prompt)

        agy_log_file = (
            self.paths.agy_logs_dir
            / f"{task['mission_id']}_{task['task_id']}_{self.worker_id}.log"
        )
        agy_log_file.parent.mkdir(parents=True, exist_ok=True)

        timeout_sec = max(
            30,
            min(240, int(float(mission.get("max_wall_time_seconds", 900.0)))),
        )

        cmd, effective_cwd = build_agy_command(
            role=role_spec.role,
            prompt=effective_prompt,
            agy_bin=self.paths.agy_bin,
            mode=mode,
            cwd=cwd,
            isolated_workspace_dir=task_ws_dir,
            add_dirs=add_dirs,
            json_schema=json.dumps(WORKER_OUTPUT_SCHEMA, ensure_ascii=False),
            log_file=agy_log_file,
            timeout_seconds=timeout_sec,
            use_sandbox=True,
            model=self.model or None,
            include_agent_flag=use_agent_flag,
        )

        self._log(
            f"Launching real `agy` for task={task['task_id']} (role={role_spec.role}, mode={mode}, model={self.model})"
        )
        start_ts = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=str(effective_cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self._active_proc = proc

        stdout_lines: List[str] = []
        live_conv_id = ""
        timed_out = False
        cancelled = False

        try:
            assert proc.stdout is not None
            while True:
                if self._stop:
                    cancelled = True
                    break
                cur_m = self.store.get_mission(task["mission_id"])
                if cur_m and cur_m["status"] == "cancelled":
                    cancelled = True
                    break
                if (time.monotonic() - start_ts) > float(timeout_sec + 10):
                    timed_out = True
                    break

                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.05)
                    continue

                stdout_lines.append(line)
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    evt = json.loads(stripped)
                except json.JSONDecodeError:
                    self._log(f"[agy-raw] {stripped[:200]}")
                    continue

                if not isinstance(evt, dict):
                    continue
                ev_name = evt.get("event") or evt.get("type") or ""
                if ev_name == "init":
                    cid = str(evt.get("conversation_id") or "")
                    if cid:
                        live_conv_id = cid
                        self._log(f"[agy:init] conversation_id={cid} model={(evt.get('init') or {}).get('model', self.model)}")
                        self.store.upsert_worker(
                            worker_id=self.worker_id,
                            name=self.name,
                            role_affinity=self.role_affinity,
                            tmux_session=self.tmux_session,
                            tmux_window=self.tmux_window,
                            tmux_target=self.tmux_target,
                            pid=os.getpid(),
                            status="busy",
                            current_task_id=task["task_id"],
                            agy_conversation_id=cid,
                            workspace_dir=str(self.workspace_dir),
                            log_path=str(self.log_path),
                        )
                        self._sync_monitor_agent(
                            status="running",
                            current_task=f"{task['task_id']}: {task['title']}",
                            last_message=f"Streaming agy conversation {cid}",
                            agy_conversation_id=cid,
                            mission_id=task["mission_id"],
                        )
                elif ev_name == "step_update":
                    su = evt.get("step_update") or {}
                    stype = su.get("step_type", "")
                    state = su.get("state", "")
                    delta = su.get("text_delta", "")
                    if delta:
                        print(delta, end="", flush=True)
                        with self.log_path.open("a", encoding="utf-8") as lf:
                            lf.write(delta)
                    elif state == "DONE" and stype:
                        self._log(f"[agy:step] {stype} -> {state}")
                elif ev_name == "result":
                    res_obj = evt.get("result") or {}
                    if isinstance(res_obj, dict):
                        cid = str(res_obj.get("conversation_id") or live_conv_id)
                        if cid:
                            live_conv_id = cid
                        print("", flush=True)
                        self._log(
                            f"[agy:result] status={res_obj.get('status')} turns={res_obj.get('num_turns')} "
                            f"tokens={(res_obj.get('usage') or {}).get('total_tokens', 0)} conv={live_conv_id}"
                        )
        finally:
            if cancelled or timed_out:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            stderr_text = ""
            try:
                rem_out, stderr_text = proc.communicate(timeout=5.0)
                if rem_out:
                    stdout_lines.append(rem_out)
            except Exception:
                pass
            self._active_proc = None

        raw_stdout = "".join(stdout_lines)
        parsed = parse_stream_json_events(raw_stdout)
        duration = round(max(0.0, time.monotonic() - start_ts), 3)
        rc = -9 if (timed_out or cancelled) else int(proc.returncode or 0)
        has_real_output = bool(
            (isinstance(parsed.get("structured_output"), dict) and parsed["structured_output"])
            or (parsed.get("final_text") or "").strip()
        )
        ok = (not timed_out) and (not cancelled) and (rc == 0) and (not parsed["errors"]) and has_real_output

        err_msg = ""
        if cancelled:
            err_msg = "Cancelled by Master/human operator"
        elif timed_out:
            err_msg = f"Timed out after {timeout_sec}s"
        elif parsed["errors"]:
            err_msg = "; ".join(parsed["errors"])
        elif rc != 0:
            err_msg = stderr_text.strip() or f"agy exited with code {rc}"
        elif not has_real_output:
            err_msg = "agy returned empty output (likely tool permission denied in print mode)"

        conv_id = parsed["conversation_id"] or live_conv_id
        usage = parsed.get("usage") or {}
        num_turns = int(parsed.get("num_turns") or 0)
        structured = parsed.get("structured_output")
        if not isinstance(structured, dict):
            structured = {
                "task_id": task["task_id"],
                "status": "completed" if ok else "blocked",
                "summary": parsed.get("final_text", "")[:1000] or err_msg,
                "key_findings": [],
                "artifacts_written": [],
                "subagents_used": False,
                "next_recommendations": [],
            }

        # Persist structured task report artifact
        out_dir = self.paths.artifacts_dir / task["mission_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = out_dir / f"{task['task_id']}_{self.worker_id}_result.json"
        artifact_payload = {
            "mission_id": task["mission_id"],
            "task_id": task["task_id"],
            "worker_id": self.worker_id,
            "tmux_target": self.tmux_target,
            "role": role_spec.role,
            "skill": task.get("skill", ""),
            "agy_conversation_id": conv_id,
            "model": parsed.get("model") or self.model,
            "num_turns": num_turns,
            "usage": usage,
            "duration_seconds": duration,
            "ok": ok,
            "error": err_msg,
            "structured_output": structured,
            "agy_log_file": str(agy_log_file),
            "completed_at": _utc_now(),
        }
        _atomic_write_json(artifact_path, artifact_payload)

        return {
            "ok": ok,
            "cancelled": cancelled,
            "conversation_id": conv_id,
            "model": parsed.get("model") or self.model,
            "num_turns": num_turns,
            "usage": usage,
            "duration_seconds": duration,
            "structured_output": structured,
            "artifact_path": str(artifact_path),
            "error": err_msg,
        }

    def execute_one_task(self, task: Dict[str, Any]) -> None:
        tid = task["task_id"]
        mid = task["mission_id"]
        mission = self.store.get_mission(mid)
        if not mission:
            self.store.fail_or_retry_task(tid, worker_id=self.worker_id, error="Mission disappeared", count_agy_invocation=0)
            return

        self._log(f"=== CLAIMED TASK {tid} | mission={mid} | title={task['title']} ===")
        self._sync_monitor_agent(
            status="running",
            current_task=f"{tid}: {task['title']}",
            last_message=f"Claimed {tid} on {self.tmux_target}",
            mission_id=mid,
        )
        self.store.record_message(
            mission_id=mid,
            from_agent=self.worker_id,
            to_agent="master",
            msg_type="task_started",
            task_id=tid,
            summary=f"Worker {self.worker_id} ({self.tmux_target}) started task '{task['title']}'",
        )

        outcome = self._run_streaming_agy(task=task, mission=mission)
        usage = outcome["usage"]
        conv_id = outcome["conversation_id"]

        if outcome["cancelled"]:
            self._log(f"Task {tid} cancelled.")
            self.store.fail_or_retry_task(
                tid,
                worker_id=self.worker_id,
                error="Cancelled",
                agy_conversation_id=conv_id,
                num_turns=outcome["num_turns"],
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                total_tokens=int(usage.get("total_tokens", 0)),
                count_agy_invocation=1,
            )
            return

        if outcome["ok"]:
            summary_str = str((outcome["structured_output"] or {}).get("summary") or f"Completed {tid}")
            artifacts = [outcome["artifact_path"]]
            extra_arts = (outcome["structured_output"] or {}).get("artifacts_written") or []
            for a in extra_arts:
                if isinstance(a, str) and a.strip() and a not in artifacts:
                    artifacts.append(a.strip())

            self.store.complete_task(
                tid,
                worker_id=self.worker_id,
                agy_conversation_id=conv_id,
                model=outcome["model"],
                num_turns=outcome["num_turns"],
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                total_tokens=int(usage.get("total_tokens", 0)),
                artifacts=artifacts,
                result=outcome["structured_output"],
                count_agy_invocation=1,
            )
            self.store.record_message(
                mission_id=mid,
                from_agent=self.worker_id,
                to_agent="master",
                msg_type="task_completed",
                task_id=tid,
                agy_conversation_id=conv_id,
                summary=summary_str[:300],
                artifact_refs=artifacts,
            )
            # Mirror into research_system/data/messages.jsonl for existing dashboard compatibility
            try:
                role_for_bus = task["role"] if task["role"] in {"pi", "literature", "theory", "implementation", "experiment", "analysis", "reviewer"} else "experiment"
                self.message_bus.publish(
                    cycle_id=mid,
                    from_role=role_for_bus,
                    to_role="pi",
                    msg_type="artifact_published",
                    task_id=tid,
                    agy_conversation_id=conv_id,
                    summary=f"[{self.worker_id}@{self.tmux_target}] {summary_str[:240]}",
                    artifact_refs=artifacts,
                )
            except Exception:
                pass

            self._completed_titles.append(f"{tid}: {task['title']}")
            self._log(
                f"=== COMPLETED {tid} in {outcome['duration_seconds']}s | conv={conv_id} | "
                f"turns={outcome['num_turns']} | tokens={usage.get('total_tokens', 0)} ==="
            )
            self._sync_monitor_agent(
                status="idle",
                current_task=f"Idle (last completed: {tid})",
                last_message=summary_str[:240],
                agy_conversation_id=conv_id,
                mission_id=mid,
            )
        else:
            err = outcome["error"] or "Unknown agy failure"
            self._log(f"=== FAILED {tid}: {err} ===")
            updated = self.store.fail_or_retry_task(
                tid,
                worker_id=self.worker_id,
                error=err,
                agy_conversation_id=conv_id,
                num_turns=outcome["num_turns"],
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                total_tokens=int(usage.get("total_tokens", 0)),
                count_agy_invocation=1,
            )
            self.store.record_message(
                mission_id=mid,
                from_agent=self.worker_id,
                to_agent="master",
                msg_type="retry_notice" if (updated and updated["status"] == "retry_scheduled") else "task_failed",
                task_id=tid,
                agy_conversation_id=conv_id,
                summary=f"Worker {self.worker_id} error on {tid}: {err[:240]}",
            )
            self._sync_monitor_agent(
                status="idle",
                current_task=f"Idle (error on {tid})",
                last_message=err[:240],
                agy_conversation_id=conv_id,
                mission_id=mid,
            )

    def run_forever(self) -> int:
        def _handle_signal(signum: int, _frame: Any) -> None:
            self._stop = True
            self._log(f"Received signal {signum}; shutting down gracefully...")

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        self.store.upsert_worker(
            worker_id=self.worker_id,
            name=self.name,
            role_affinity=self.role_affinity,
            tmux_session=self.tmux_session,
            tmux_window=self.tmux_window,
            tmux_target=self.tmux_target,
            pid=os.getpid(),
            status="idle",
            workspace_dir=str(self.workspace_dir),
            log_path=str(self.log_path),
        )
        self._sync_monitor_agent(
            status="idle",
            current_task="Waiting for Master DAG tasks...",
            last_message=f"Worker online in tmux {self.tmux_target}",
        )
        self._log(
            f"Worker ONLINE | pid={os.getpid()} | tmux={self.tmux_target} | "
            f"role_affinity={self.role_affinity} | model={self.model} | db={self.store.db_path}"
        )

        last_hb = 0.0
        try:
            while not self._stop:
                w_rec = self.store.get_worker(self.worker_id)
                if w_rec and w_rec.get("status") in {"stopping", "stopped"}:
                    self._log("Stop flag observed in SQLite; exiting.")
                    break
                if w_rec and w_rec.get("status") == "paused":
                    if time.monotonic() - last_hb > 3.0:
                        self.store.heartbeat_worker(self.worker_id, status="paused", pid=os.getpid())
                        self._sync_monitor_agent(status="paused", current_task="Paused by operator")
                        last_hb = time.monotonic()
                    time.sleep(self.poll_interval)
                    continue

                if time.monotonic() - last_hb > 3.0:
                    self.store.heartbeat_worker(self.worker_id, status="idle", pid=os.getpid())
                    last_hb = time.monotonic()

                claimed = self.store.claim_next_ready_task(
                    worker_id=self.worker_id,
                    role_affinity=self.role_affinity,
                    worker_pid=os.getpid(),
                    tmux_target=self.tmux_target,
                )
                if claimed:
                    self.execute_one_task(claimed)
                else:
                    time.sleep(self.poll_interval)
        finally:
            self.store.set_worker_status(self.worker_id, "stopped")
            self._sync_monitor_agent(status="stopped", current_task="Worker stopped")
            self._log("Worker OFFLINE.")
        return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Independent Antigravity tmux Worker Daemon")
    p.add_argument("--worker-id", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--role-affinity", default="general")
    p.add_argument("--db-path", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_PATHS.data_dir)
    p.add_argument("--monitor-data-dir", type=Path, default=DEFAULT_PATHS.monitor_data_dir)
    p.add_argument("--tmux-session", default="ai_research_workers")
    p.add_argument("--tmux-window", default="")
    p.add_argument("--workspace-dir", type=Path, required=True)
    p.add_argument("--log-path", type=Path, required=True)
    p.add_argument("--model", default="gemini-helium-low")
    p.add_argument("--poll-interval", type=float, default=1.0)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    paths = ResearchPaths(
        project_root=PROJECT_ROOT,
        system_root=DEFAULT_PATHS.system_root,
        data_dir=args.data_dir.resolve(),
        monitor_data_dir=args.monitor_data_dir.resolve(),
        sphere_baseline_dir=DEFAULT_PATHS.sphere_baseline_dir,
        sphere_extension_dir=DEFAULT_PATHS.sphere_extension_dir,
        gemini_agents_dir=DEFAULT_PATHS.gemini_agents_dir,
        agy_bin=DEFAULT_PATHS.agy_bin,
        venv_python=DEFAULT_PATHS.venv_python,
    )
    store = HybridStateStore(db_path=args.db_path, paths=paths)
    daemon = WorkerDaemon(
        worker_id=args.worker_id,
        name=args.name or f"Antigravity Worker ({args.worker_id})",
        role_affinity=args.role_affinity,
        store=store,
        paths=paths,
        tmux_session=args.tmux_session,
        tmux_window=args.tmux_window or args.worker_id,
        workspace_dir=args.workspace_dir,
        log_path=args.log_path,
        model=args.model,
        poll_interval=args.poll_interval,
    )
    return daemon.run_forever()


if __name__ == "__main__":
    raise SystemExit(main())
