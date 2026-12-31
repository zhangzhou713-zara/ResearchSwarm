# Getting Started with ResearchSwarm (Multi-User Portable Setup)

This guide explains how any user can clone **ResearchSwarm** onto their own macOS or Linux machine and run it with **their own Google Antigravity account**.

---

## 1. Install Prerequisites

1. **Python 3.10+** (`python3 --version`)
2. **tmux**:
   - macOS: `brew install tmux`
   - Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y tmux`
3. **Antigravity CLI (`agy`)**:
   - Install `agy` following the official Google Antigravity documentation.
   - Sign in with **your own** Google account:
     ```bash
     agy login
     agy usage --json
     ```
   - Verify ResearchSwarm can see your `agy` CLI:
     ```bash
     .venv/bin/python -m research_system.cli verify-agy
     ```

---

## 2. Clone & Install ResearchSwarm

```bash
git clone https://github.com/zhangzhou713-zara/ResearchSwarm.git
cd ResearchSwarm
bash scripts/install.sh
```

No global Python packages are modified; everything installs into `./.venv/`.

### Optional Environment Overrides
Copy `.env.example` or export variables in your shell if needed:
- `AGY_BIN`: custom path to `agy` (auto-detected via `PATH` or `~/.local/bin/agy`)
- `RESEARCH_AGY_MODEL`: default model for Workers (default: `gemini-helium-low`)
- `RESEARCH_SWARM_ROOT`: custom workspace root (auto-detected from repository location)

---

## 3. Reproducible Optimization Algorithm Example

ResearchSwarm ships with a clean, reproducible multi-agent optimization study in `examples/sphere_optimization/` and `research_system/studies/sphere_extension/`:

- **Baseline**: Uniform `RandomSearch` on 5D Sphere (`[-5.12, 5.12]^5`)
- **Proposed Candidate**: Rechenberg 1/5th-rule `(1+1)-ES` with stagnation restart (`OnePlusOneES_1FifthRestart`)
- **Ablations**: `GaussianHillClimb_LinearDecay` & `GaussianHillClimb_FixedSigma`
- **Multimodal Generalization**: 5D `Rastrigin`
- **Matched Budget**: `T = 1000` evaluations × `5` seeds (`42..46`) = `30` controlled runs

### Run Deterministic Mode (Works Offline, Zero Model Quota)
```bash
bash scripts/run_example.sh deterministic
```

### Run Live Antigravity Hybrid Mode (Uses Your Own `agy` Account)
```bash
bash scripts/run_example.sh agy-hybrid example_sphere_agy_001
```

Inspect generated outputs under `research_system/data/artifacts/<cycle_id>/`:
- `analysis_report.md` — Descriptive stats, Welch t-test, exact Mann-Whitney U test, 95% bootstrap CIs
- `reviewer_audit.json` — Independent 7-check provenance & statistical audit
- `convergence_chart.svg` — Multi-algorithm convergence curves

---

## 4. Launch Master + 2 Independent tmux Workers + Web Monitor

```bash
bash scripts/start.sh
```

1. Open **`http://localhost:8501`** in your browser.
2. Open the **🎛️ 混合多 Agent 指挥台** tab to:
   - Dispatch natural-language research goals (optionally requiring human approval);
   - Watch Master and Workers execute in parallel;
   - Inspect live tmux terminal output, DAG dependencies, inter-agent messages, file locks, and live `agy usage` quotas;
   - Pause, resume, cancel, approve/reject, or dynamically spawn/stop Workers.
3. Attach directly to the Worker terminals anytime:
   ```bash
   tmux attach -t ai_research_workers
   ```
4. Stop all Workers when finished:
   ```bash
   .venv/bin/python -m research_system.hybrid_cli stop-all
   ```
