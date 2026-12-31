# ResearchSwarm Architecture

## 1. High-Level Hybrid Multi-Agent Topology

```mermaid
flowchart TD
    User["Researcher (Master Terminal / Web UI :8501)"] --> Master["Master Agent Orchestrator (hybrid_master.py)"]
    Master -->|Decomposes NL Goal via agy| SQLite["SQLite WAL State Store (missions, tasks, workers, messages, file_locks, approvals, quotas)"]
    Master -->|Dynamic Lifecycle| Tmux["tmux Session: ai_research_workers (max_workers <= 2)"]
    Tmux --> W1["Window worker_1 (worker_daemon.py -> live agy CLI + subagents)"]
    Tmux --> W2["Window worker_2 (worker_daemon.py -> live agy CLI + subagents)"]
    W1 <-->|Atomic Claim / File Locks / Artifacts| SQLite
    W2 <-->|Atomic Claim / File Locks / Artifacts| SQLite
    SQLite --> Monitor["Streamlit Real-Time Monitor (127.0.0.1:8501)"]
    Tmux -->|capture-pane live output| Monitor
    AgyUsage["agy usage --json"] --> Monitor
```

## 2. Core Subsystems

### 2.1 Hybrid Master + SQLite + tmux Scheduler (`research_system/`)
- **`state_store.py`**: SQLite WAL database (`hybrid_orchestrator.db`) with `BEGIN IMMEDIATE` atomic transactions. Enforces:
  - **DAG dependency checks**: a task is claimable only when all upstream `dependencies` are `completed`.
  - **Exclusive file locks (`file_locks`)**: prevents any two Workers from concurrently editing the same file.
  - **Budget circuit breakers**: halts missions when `elapsed > max_wall_time_seconds (900s)` or `max(agy_invocations, model_turns) >= max_model_calls (20)`.
  - **Crash / orphan recovery**: uses `psutil` to detect dead `worker_pid`s, release stale locks, and reschedule interrupted tasks.
- **`tmux_manager.py`**: Dynamically creates and closes dedicated Worker windows inside `ai_research_workers`, tracks PIDs/liveness, captures live terminal panes, and prints ready-to-use `tmux attach` commands.
- **`worker_daemon.py`**: Runs inside each tmux window, streams real `agy -p --output-format stream-json` events directly to the terminal and worker log file, extracts real `conversation_id`, `num_turns`, `usage` tokens, and `structured_output`, and records inter-agent handoff messages.

### 2.2 Structured 7-Role Scientific Cycle Engine (`workflow.py`, `roles/`, `reviewer/`)
Provides a formal reproducible scientific loop with 4 Stage Gates:
1. `S1_PI_PLAN` -> `S2_LITERATURE` -> `S3_THEORY` (**Gate G1**: citation SHA-256 provenance, falsifiable hypotheses, budget feasibility)
2. `S4_IMPLEMENTATION` (**Gate G2**: isolated workspace via `WorkspaceManager`, unit smoke test, `base_manifest.json` conflict check, atomic promotion)
3. `S5_EXPERIMENT` (**Gate G3**: controlled multi-seed subprocess runs, exact iteration count, zero `NaN`/`Inf`)
4. `S6_ANALYSIS` -> `S7_REVIEWER` (**Gate G4**: independent metric recomputation within `1e-6`, matched-budget fairness, bounded revision loop) -> `S8_PI_SYNTHESIS`

### 2.3 Guarded Antigravity Bridge (`agy_bridge.py`)
- Rejects `--dangerously-skip-permissions` unconditionally (`AgySecurityError`).
- Enforces `--mode plan` for read-only roles (`literature`, `theory`, `analysis`, `reviewer`).
- Enforces `cwd == isolated_workspace_dir` for code-editing roles (`implementation`), refusing canonical baseline directories.
- Parses real `agy 1.6.7` NDJSON envelopes (`init`, `step_update`, `result`) and `agy usage --json` account quotas without fabrication.

### 2.4 Reusable Scientific Skills (`.agents/skills/`)
All 8 skills follow the Antigravity Workspace Skill specification (`SKILL.md` with YAML frontmatter `name` & `description`):
`research-literature`, `research-math-derivation`, `research-algorithm-design`, `research-code-implementation`, `research-experiment-validation`, `research-statistical-analysis`, `research-independent-review`, and `research-orchestration`.

### 2.5 Real-Time Web Monitor (`research_monitor/`)
Streamlit application bound strictly to `127.0.0.1:8501`, reading live state from SQLite, tmux panes, `agy usage --json`, `ConversationService`, and experiment `metrics.jsonl` streams.
