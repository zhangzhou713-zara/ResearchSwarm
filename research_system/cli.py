"""Command-line interface for research_system."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agy_bridge import probe_agy
from .config import DEFAULT_BUDGET, DEFAULT_PATHS, ResearchPaths
from .workflow import WorkflowOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m research_system.cli",
        description="Multi-agent scientific research workflow CLI",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional override base directory (uses ResearchPaths.for_testing when provided).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify-agy", help="Probe native Antigravity (`agy`) CLI and ConversationService.")

    run_p = sub.add_parser("run-cycle", help="Run one complete 7-role scientific cycle.")
    run_p.add_argument(
        "--mode",
        choices=["deterministic", "agy-hybrid"],
        default="deterministic",
        help="Execution backend mode.",
    )
    run_p.add_argument("--cycle-id", default=None, help="Optional explicit cycle ID.")

    res_p = sub.add_parser("resume", help="Resume a cycle from its atomic checkpoint.")
    res_p.add_argument("--cycle-id", required=True, help="Cycle ID to resume.")
    res_p.add_argument(
        "--mode",
        choices=["deterministic", "agy-hybrid"],
        default=None,
        help="Optional mode override (defaults to checkpoint mode).",
    )

    stat_p = sub.add_parser("status", help="Inspect cycle checkpoint, tasks, and human requests.")
    stat_p.add_argument("--cycle-id", default=None, help="Cycle ID to inspect (lists all if omitted).")

    int_p = sub.add_parser("intervene", help="Resolve a pending human intervention request.")
    int_p.add_argument("--cycle-id", required=True, help="Cycle ID with pending intervention.")
    int_p.add_argument(
        "--decision",
        required=True,
        choices=["approve", "retry_stage", "abort"],
        help="Intervention decision.",
    )
    int_p.add_argument("--note", default="", help="Optional operator note.")
    int_p.add_argument(
        "--resume",
        action="store_true",
        help="Immediately call resume_cycle after resolving intervention.",
    )

    return parser


def _resolve_paths(data_dir: Optional[Path]) -> ResearchPaths:
    if data_dir is not None:
        return ResearchPaths.for_testing(data_dir)
    return DEFAULT_PATHS


def _print_json(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = _resolve_paths(args.data_dir)

    if args.command == "verify-agy":
        probe = probe_agy(agy_bin=paths.agy_bin)
        _print_json(probe.to_dict())
        return 0

    if args.command == "run-cycle":
        orch = WorkflowOrchestrator(paths=paths, budget=DEFAULT_BUDGET, mode=args.mode)
        state = orch.run_cycle(cycle_id=args.cycle_id)
        _print_json(
            {
                "cycle_id": state["cycle_id"],
                "status": state["status"],
                "mode": state["mode"],
                "current_stage": state["current_stage"],
                "completed_stages": state["completed_stages"],
                "elapsed_seconds": state["elapsed_seconds"],
                "exp_runs": state["exp_runs"],
                "agy_calls": state["agy_calls"],
                "revisions_used": state["revisions_used"],
                "breaker_reason": state.get("breaker_reason", ""),
                "reproduce_command": state.get("reproduce_command", ""),
            }
        )
        return 0 if state["status"] == "completed" else 1

    if args.command == "resume":
        base_orch = WorkflowOrchestrator(paths=paths, budget=DEFAULT_BUDGET)
        ckpt = base_orch.load_checkpoint(args.cycle_id)
        effective_mode = args.mode or ckpt.get("mode", "deterministic")
        orch = WorkflowOrchestrator(paths=paths, budget=DEFAULT_BUDGET, mode=effective_mode)
        state = orch.resume_cycle(args.cycle_id)
        _print_json(
            {
                "cycle_id": state["cycle_id"],
                "status": state["status"],
                "mode": state["mode"],
                "current_stage": state["current_stage"],
                "completed_stages": state["completed_stages"],
                "elapsed_seconds": state["elapsed_seconds"],
                "breaker_reason": state.get("breaker_reason", ""),
            }
        )
        return 0 if state["status"] == "completed" else 1

    if args.command == "status":
        orch = WorkflowOrchestrator(paths=paths, budget=DEFAULT_BUDGET)
        if args.cycle_id:
            _print_json(orch.get_cycle_status(args.cycle_id))
        else:
            _print_json({"cycles": orch.list_cycles()})
        return 0

    if args.command == "intervene":
        base_orch = WorkflowOrchestrator(paths=paths, budget=DEFAULT_BUDGET)
        resolved = base_orch.resolve_human_intervention(
            args.cycle_id,
            args.decision,
            note=args.note,
        )
        out: Dict[str, Any] = {"intervention": resolved}
        if args.resume and args.decision in {"approve", "retry_stage"}:
            ckpt = base_orch.load_checkpoint(args.cycle_id)
            orch = WorkflowOrchestrator(
                paths=paths,
                budget=DEFAULT_BUDGET,
                mode=ckpt.get("mode", "deterministic"),
            )
            state = orch.resume_cycle(args.cycle_id)
            out["cycle_status"] = state["status"]
            out["current_stage"] = state["current_stage"]
        _print_json(out)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
