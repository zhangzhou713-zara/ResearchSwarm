# ResearchSwarm

**Hybrid Multi-Agent Autonomous Scientific Research Framework**  
*Google Antigravity Native Multi-Agent + tmux Worker Terminals + SQLite DAG Scheduler + Reusable Scientific Skills + Localhost Real-Time Web Monitor*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](./pyproject.toml)

> [中文文档 (README_CN.md)](./README_CN.md) · [Architecture](./docs/ARCHITECTURE.md) · [Getting Started](./docs/GETTING_STARTED.md) · [License & Compliance Audit](./docs/LICENSE_AND_COMPLIANCE_AUDIT.md)

---

## Overview

**ResearchSwarm** lets a researcher drive multiple independent **Antigravity (`agy`)** AI agents from **a single Master terminal** (or local web dashboard) using natural language. Each Worker runs inside its own inspectable `tmux` window, executes structured headless `agy` sessions (with native subagent support), coordinates via an atomic SQLite WAL DAG scheduler with exclusive file locking, and streams real-time progress, inter-agent messages, live terminal output, quotas, and experimental curves to `http://localhost:8501`.

### Key Capabilities

- **Single-Terminal Natural Language Control**: Submit a natural-language research goal from the Master CLI or Web UI; Master decomposes it into a dependency-aware parallel DAG and synthesizes verified findings.
- **Independent `tmux` Antigravity Workers**: Dynamically spawn and stop up to `N` (default `2`) independent tmux Worker windows (`tmux attach -t ai_research_workers`) so you can inspect any agent live at any time.
- **Two Complementary Execution Engines**:
  1. **Hybrid Master + tmux Worker DAG Scheduler** (`research_system/hybrid_cli.py`, `state_store.py`): SQLite WAL persistence, parallel execution, exclusive `file_locks` conflict avoidance, retry & dead-PID crash recovery, human approval, pause/resume/cancel.
  2. **7-Role, 8-Stage Scientific Cycle State Machine** (`research_system/cli.py`, `workflow.py`): Structured `PI -> Literature -> Theory -> Implementation (Isolated Workspace + Gate 2) -> Experiment -> Statistical Analysis -> Independent Reviewer -> PI Synthesis` pipeline with SHA-256 provenance checks and both `deterministic` (zero-quota) and live `agy-hybrid` modes.
- **8 Reusable Scientific Skills** (`.agents/skills/`): Literature survey, mathematical derivation, algorithm design, isolated code implementation, controlled experiment validation, statistical analysis, independent peer review, and hybrid orchestration.
- **Real-Time Local Web Dashboard (`localhost:8501`)**: Master & Worker status, tmux session/window mapping, live terminal output, DAG dependencies, inter-agent messages, natural-language dispatch, human approval/pause/resume/cancel, model call & live `agy usage` quota tracking, convergence charts, and research logs.
- **Safety-First Guardrails**: Never uses `--dangerously-skip-permissions`, locks read-only roles to `--mode plan`, isolates code edits, binds Web UI strictly to `127.0.0.1`, and enforces conservative defaults (`max_workers=2`, `max_cycles=1`, `max_wall_time=15m`, `max_model_calls=20`).

---

## Quick Start

### 1. Prerequisites
- **Python 3.10+**
- **tmux** (`brew install tmux` on macOS, `sudo apt install tmux` on Ubuntu/Debian)
- **Google Antigravity CLI (`agy`)** authenticated with **your own account** (`agy login`) for live multi-agent runs *(optional for deterministic mode & tests)*

### 2. One-Click Installation

```bash
git clone https://github.com/zhangzhou713-zara/ResearchSwarm.git
cd ResearchSwarm
bash scripts/install.sh
```

### 3. Run the Reproducible Optimization Example (Zero Quota Needed)

Run the full 7-role scientific cycle comparing **Rechenberg 1/5th-rule `(1+1)-ES` with stagnation restart** against **RandomSearch** and **GaussianHillClimb** ablations across 5D Sphere & 5D Rastrigin (30 controlled multi-seed runs, exact Welch t-test & Mann-Whitney U test, independent Reviewer audit):

```bash
bash scripts/run_example.sh deterministic
```

To run the same study with live Antigravity agents using your own `agy login` account:

```bash
agy login
bash scripts/run_example.sh agy-hybrid
```

### 4. One-Click Launch (Web Monitor + 2 Independent tmux Workers)

```bash
bash scripts/start.sh
```

Then:
- Open **`http://localhost:8501`** (navigate to **🎛️ 混合多 Agent 指挥台 / Hybrid Command Center**)
- Or dispatch natural-language research goals directly from your Master terminal:

```bash
.venv/bin/python -m research_system.hybrid_cli dispatch \
  "Inspect the baseline protocol in examples/sphere_optimization/README.md and verify statistical results, then propose falsifiable next-round optimization hypotheses." \
  --wait
```

- Attach to live Worker terminals at any time:

```bash
tmux attach -t ai_research_workers
# Switch windows: Ctrl-b n / Ctrl-b p | Detach: Ctrl-b d
```

---

## Project Structure

```text
ResearchSwarm/
├── .agents/skills/               # 8 reusable scientific Antigravity skills
├── .gemini/agents/               # 7 specialized research agent role profiles
├── docs/                         # Architecture (EN/CN), Getting Started, License & Audit
├── examples/sphere_optimization/ # Clean baseline benchmark (5D Sphere)
├── research_system/              # Core scheduler, SQLite store, tmux manager, 7-role engine
├── research_monitor/             # Streamlit real-time monitoring dashboard (localhost:8501)
├── scripts/                      # One-click install.sh, start.sh, run_example.sh
├── tests/                        # Automated unit, E2E, fault-tolerance & UI smoke tests
├── pyproject.toml                # PEP 621 metadata & minimal dependencies
└── requirements.txt              # Minimal permissive runtime dependencies
```

---

## Automated Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/test_monitor_smoke.py
```

---

## License & Antigravity Notice

- Released under the **[Apache License 2.0](./LICENSE)**.
- **Non-Affiliation & Terms Notice**: ResearchSwarm is an independent open-source project and is not affiliated with or endorsed by Google. It invokes only the unmodified official Antigravity CLI (`agy`) via documented headless and extension interfaces. Each user must install `agy` and authenticate with their own account under the Google Antigravity Terms of Service. See [docs/LICENSE_AND_COMPLIANCE_AUDIT.md](./docs/LICENSE_AND_COMPLIANCE_AUDIT.md) for details.
