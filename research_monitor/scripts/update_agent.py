#!/usr/bin/env python3
"""CLI helper for external AI Agents or tmux scripts to report structured task status."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

MONITOR_ROOT = Path(__file__).resolve().parent.parent
if str(MONITOR_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITOR_ROOT))

from monitor.agent_registry import save_agent_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Update structured AI Agent status for the monitor.")
    parser.add_argument("--id", required=True, dest="agent_id", help="Unique Agent ID")
    parser.add_argument("--name", default="", help="Display name")
    parser.add_argument("--status", default="running", help="running | idle | paused | completed | blocked")
    parser.add_argument("--task", default="", help="Current task description")
    parser.add_argument("--done", action="append", default=[], help="Completed task item (repeatable)")
    parser.add_argument("--next", action="append", default=[], dest="next_plan", help="Next plan item (repeatable)")
    parser.add_argument("--tmux", default="", help="Associated tmux session name")
    parser.add_argument("--exp", default="", help="Associated experiment ID")
    parser.add_argument("--pid", type=int, default=None, help="Associated OS PID")
    parser.add_argument("--notes", default="", help="Additional notes")
    args = parser.parse_args()

    out = save_agent_state(
        agent_id=args.agent_id,
        name=args.name or args.agent_id,
        status=args.status,
        current_task=args.task,
        completed_tasks=args.done,
        next_plan=args.next_plan,
        tmux_session=args.tmux,
        experiment_id=args.exp,
        pid=args.pid,
        notes=args.notes,
    )
    print(f"Updated agent status: {out}")


if __name__ == "__main__":
    main()
