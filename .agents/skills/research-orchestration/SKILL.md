---
name: research-orchestration
description: >-
  Orchestrate hybrid multi-agent scientific research workflows from a single
  Master terminal across independent tmux Workers running Antigravity CLI
  instances with SQLite persistence, dependency DAG scheduling, file-lock
  conflict avoidance, and budget enforcement. Use when dispatching natural
  language research goals, managing tmux workers, handling approvals, or
  recovering interrupted workflows.
---

# Hybrid Multi-Agent Research Orchestration (`research-orchestration`)

## Objective
Coordinate a Master Agent and up to 2 independent tmux Workers running live Antigravity (`agy`) instances so the user can submit natural-language research directives from one terminal (or `localhost:8501`) and observe parallel execution, inter-agent communication, and verified synthesis.

## Safety & Resource Defaults
- Maximum Workers: `2`
- Maximum Research Cycles: `1`
- Maximum Wall Time: `15 minutes` (`900s`)
- Maximum Model Calls: `20` (tracked via exact `agy` CLI invocations & reported `num_turns`, plus live quota snapshots from `agy usage --json`)
- Never use `--dangerously-skip-permissions`.
- Never allow two Workers to modify the same file concurrently (enforced via SQLite `file_locks` + isolated workspaces).

## Procedure
1. Ensure the tmux Worker pool is active (up to 2 independent Worker windows):
   `.venv/bin/python -m research_system.hybrid_cli start-workers --count 2`
2. Dispatch a natural-language research directive from the Master terminal:
   `.venv/bin/python -m research_system.hybrid_cli dispatch "<natural language goal>"`
3. Monitor Workers, task dependencies, messages, live tmux output, and quotas via CLI (`status`, `quota`) or Web UI (`http://localhost:8501`).
4. Inspect any Worker terminal live via `tmux attach -t ai_research_workers` (switch windows with `Ctrl-b n` / `Ctrl-b p`).
5. Use `pause`, `resume`, `approve`, `cancel`, and `recover` for human-in-the-loop control and crash recovery.

## Verification
- Confirm real `agy_conversation_id`s, real tmux pane targets, parallel Worker task completion, non-overlapping file locks, and final synthesized report saved in SQLite and `research_monitor/data/notes/research_log.jsonl`.
