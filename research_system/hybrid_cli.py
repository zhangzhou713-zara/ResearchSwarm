"""Command-line interface for the Master Agent + tmux Worker hybrid scheduler.

Provides a single natural-language entry point from the Master terminal as well
as structured controls for dynamic tmux Workers, mission DAGs, human approval,
pause/resume/cancel, breakpoint recovery, and live quota inspection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DEFAULT_PATHS, ResearchPaths
from .hybrid_master import (
    DEFAULT_MAX_CYCLES,
    DEFAULT_MAX_MODEL_CALLS,
    DEFAULT_MAX_WALL_TIME_SECONDS,
    DEFAULT_MAX_WORKERS,
    HybridMasterOrchestrator,
)
from .tmux_manager import DEFAULT_WORKER_TMUX_SESSION


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m research_system.hybrid_cli",
        description="Hybrid Multi-Agent Scientific Research CLI (Master + tmux Antigravity Workers)",
    )
    p.add_argument("--data-dir", type=Path, default=None, help="Optional isolated base dir (for testing).")
    p.add_argument("--db-path", type=Path, default=None, help="Optional explicit SQLite DB path.")
    p.add_argument("--tmux-session", default=DEFAULT_WORKER_TMUX_SESSION, help="tmux session name for Workers.")
    p.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    p.add_argument("--max-cycles", type=int, default=DEFAULT_MAX_CYCLES)
    p.add_argument("--max-wall-seconds", type=float, default=DEFAULT_MAX_WALL_TIME_SECONDS)
    p.add_argument("--max-model-calls", type=int, default=DEFAULT_MAX_MODEL_CALLS)
    p.add_argument("--model", default=None, help="Model ID for Antigravity calls (default: gemini-helium-low).")

    sub = p.add_subparsers(dest="command", required=True)

    sw = sub.add_parser("start-workers", help="Start up to max_workers independent tmux Workers.")
    sw.add_argument("--count", type=int, default=2, help="Number of workers to spawn (1-2).")

    sp = sub.add_parser("spawn-worker", help="Dynamically spawn a named tmux Worker.")
    sp.add_argument("--worker-id", required=True)
    sp.add_argument("--role-affinity", default="general")
    sp.add_argument("--name", default=None)

    st = sub.add_parser("stop-worker", help="Gracefully stop a named tmux Worker.")
    st.add_argument("--worker-id", required=True)
    st.add_argument("--force", action="store_true")

    sub.add_parser("stop-all", help="Stop all managed tmux Workers and close their session.")

    dp = sub.add_parser("dispatch", help="Dispatch a natural-language research goal to Workers.")
    dp.add_argument("prompt", help="Natural language research instruction.")
    dp.add_argument("--mission-id", default=None)
    dp.add_argument("--require-approval", action="store_true", help="Hold mission in pending_approval until approved.")
    dp.add_argument("--no-llm-planner", action="store_true", help="Use deterministic 3-task parallel DAG without Master LLM call.")
    dp.add_argument("--auto-start-workers", action="store_true", help="Automatically spawn tmux Workers if none active.")
    dp.add_argument("--wait", action="store_true", help="Wait until mission completes and print synthesis.")
    dp.add_argument("--wait-timeout", type=float, default=None)

    wt = sub.add_parser("wait", help="Wait for an existing mission to finish and synthesize results.")
    wt.add_argument("--mission-id", required=True)
    wt.add_argument("--timeout", type=float, default=None)

    sy = sub.add_parser("synthesize", help="Generate/refresh synthesis report for a mission.")
    sy.add_argument("--mission-id", required=True)

    ps = sub.add_parser("pause", help="Pause a running mission.")
    ps.add_argument("--mission-id", required=True)

    rs = sub.add_parser("resume", help="Resume a paused mission (and recover orphaned tasks).")
    rs.add_argument("--mission-id", required=True)

    cn = sub.add_parser("cancel", help="Cancel a mission and release all locks.")
    cn.add_argument("--mission-id", required=True)
    cn.add_argument("--note", default="Cancelled via hybrid_cli")

    ap = sub.add_parser("approve", help="Approve a pending mission.")
    ap.add_argument("--mission-id", required=True)
    ap.add_argument("--note", default="Approved via hybrid_cli")

    rj = sub.add_parser("reject", help="Reject a pending mission.")
    rj.add_argument("--mission-id", required=True)
    rj.add_argument("--note", default="Rejected via hybrid_cli")

    sub.add_parser("recover", help="Recover orphaned tasks from dead workers and sync tmux liveness.")

    sta = sub.add_parser("status", help="Show Master, Workers, DAG tasks, messages, file locks, and quota.")
    sta.add_argument("--mission-id", default=None)

    sub.add_parser("quota", help="Refresh and print live Antigravity quota via `agy usage --json`.")

    lg = sub.add_parser("logs", help="Capture live tmux pane output (or log file) for a Worker.")
    lg.add_argument("--worker-id", required=True)
    lg.add_argument("--lines", type=int, default=80)

    return p


def _resolve_paths(data_dir: Optional[Path]) -> ResearchPaths:
    if data_dir is not None:
        return ResearchPaths.for_testing(data_dir)
    return DEFAULT_PATHS


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = _resolve_paths(args.data_dir)
    orch = HybridMasterOrchestrator(
        paths=paths,
        db_path=args.db_path,
        tmux_session=args.tmux_session,
        max_workers=args.max_workers,
        max_cycles=args.max_cycles,
        max_wall_time_seconds=args.max_wall_seconds,
        max_model_calls=args.max_model_calls,
        model=args.model,
    )

    if args.command == "start-workers":
        workers = orch.start_workers(count=args.count)
        _print_json({"workers": workers, "attach_command": orch.tmux.attach_command()})
        return 0

    if args.command == "spawn-worker":
        w = orch.spawn_worker(args.worker_id, role_affinity=args.role_affinity, name=args.name)
        _print_json({"worker": w, "attach_command": orch.tmux.attach_command(args.worker_id)})
        return 0

    if args.command == "stop-worker":
        _print_json(orch.stop_worker(args.worker_id, force=args.force))
        return 0

    if args.command == "stop-all":
        _print_json({"stopped": orch.stop_all_workers()})
        return 0

    if args.command == "dispatch":
        out = orch.dispatch_natural_language(
            args.prompt,
            mission_id=args.mission_id,
            require_approval=args.require_approval,
            use_llm_planner=not args.no_llm_planner,
            auto_start_workers=args.auto_start_workers,
        )
        if args.wait and not args.require_approval:
            wait_res = orch.wait_for_mission(
                out["mission"]["mission_id"],
                timeout_seconds=args.wait_timeout,
            )
            out["wait_result"] = wait_res
        _print_json(out)
        return 0

    if args.command == "wait":
        _print_json(orch.wait_for_mission(args.mission_id, timeout_seconds=args.timeout))
        return 0

    if args.command == "synthesize":
        _print_json(orch.finalize_mission_synthesis(args.mission_id))
        return 0

    if args.command == "pause":
        _print_json({"mission": orch.pause_mission(args.mission_id)})
        return 0

    if args.command == "resume":
        _print_json({"mission": orch.resume_mission(args.mission_id)})
        return 0

    if args.command == "cancel":
        _print_json({"mission": orch.cancel_mission(args.mission_id, note=args.note)})
        return 0

    if args.command == "approve":
        _print_json({"mission": orch.approve_mission(args.mission_id, note=args.note)})
        return 0

    if args.command == "reject":
        _print_json({"mission": orch.reject_mission(args.mission_id, note=args.note)})
        return 0

    if args.command == "recover":
        _print_json(orch.recover())
        return 0

    if args.command == "status":
        _print_json(orch.get_full_status(mission_id=args.mission_id))
        return 0

    if args.command == "quota":
        _print_json(orch.refresh_quota_snapshot())
        return 0

    if args.command == "logs":
        res = orch.tmux.capture_worker_output(args.worker_id, lines=args.lines)
        _print_json(res)
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
