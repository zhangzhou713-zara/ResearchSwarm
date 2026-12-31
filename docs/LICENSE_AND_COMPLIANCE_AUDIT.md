# License, Antigravity Terms & Security Audit Report

This document summarizes the open-source licensing analysis, Google Antigravity Terms of Service review, and pre-release security/secret audit performed before publishing **ResearchSwarm**.

---

## 1. Third-Party Dependency License Audit

All minimal runtime dependencies declared in `requirements.txt` and `pyproject.toml` use permissive OSI-approved licenses with **zero copyleft (GPL/AGPL)** obligations:

| Package / Tool | Version Tested | License | Compatibility with Apache-2.0 / MIT |
|---|---|---|---|
| `streamlit` | 1.69.0 | Apache-2.0 | Fully compatible |
| `altair` | 6.4.0 | BSD-3-Clause | Fully compatible |
| `pandas` | 3.1.2 | BSD-3-Clause | Fully compatible |
| `numpy` | 2.5.4 | BSD-3-Clause (with 0BSD / MIT / Zlib / CC0 components) | Fully compatible |
| `psutil` | 7.2.2 | BSD-3-Clause | Fully compatible |
| `jsonschema` | 4.26.0 | MIT | Fully compatible |
| `tmux` (external CLI) | 3.8b | ISC | Invoked as external OS process |
| Python stdlib (`sqlite3`, etc.) | 3.10–3.13 | PSF-2.0 | Fully compatible |

### Recommended Open-Source License: **Apache License 2.0 (`Apache-2.0`)**

Why **Apache-2.0** is recommended (and selected in `LICENSE`):
1. **Ecosystem Alignment**: Matches both `streamlit` (`Apache-2.0`) and Google's official open-source Antigravity Python SDK (`Apache-2.0`).
2. **Patent & Trademark Clarity**: Includes an explicit patent license grant and explicit trademark non-grant clause (Section 6), protecting contributors and making clear that ResearchSwarm does not claim Google/Antigravity trademark rights.
3. **Permissive Adoption**: Commercial and academic researchers can freely use, modify, and redistribute ResearchSwarm.

*(Alternative: **MIT License** is also 100% compatible with all dependencies if you prefer a shorter permissive license without an explicit patent clause.)*

---

## 2. Google Antigravity Terms of Service Compliance Check

Use of the Antigravity CLI (`agy`) is governed by the Google Terms of Service and Google Antigravity Additional Terms of Service:

- **Permitted Integration (What ResearchSwarm Does)**:
  - Invokes ONLY the **unmodified official `agy` binary** via official headless mode (`agy -p --output-format stream-json`), `agy usage --json`, `ConversationService`, and official `.agents/skills/` extensions.
  - Every user runs `agy login` with their **own** Google Antigravity account.
- **Prohibited Practices (Strictly Avoided by ResearchSwarm)**:
  - Never extracts, stores, shares, pools, or resells OAuth tokens or Antigravity entitlements.
  - Never modifies or bypasses the Antigravity runtime to act as a raw model proxy for an external inference backend.
  - Never passes `--dangerously-skip-permissions` (hard-blocked by `AgySecurityError`).

---

## 3. Secret, Privacy & Git History Audit Summary

### 3.1 Pre-Sanitization Findings in the Original Private Workspace
Auditing the original local workspace identified items that **must never be published**:
- Hardcoded machine paths (`/Users/<local_user>/...`) across configs, scripts, agent profiles, skills, and tests.
- Local runtime artifacts containing private `agy` conversation UUIDs, `agy_logs/`, SQLite databases (`hybrid_orchestrator.db`), experiment outputs, and checkpoints.
- Existing parent repository Git history containing local author email and historical runtime files.

### 3.2 Remediation Applied in `ResearchSwarm/`
1. **Clean Independent Repository**: `ResearchSwarm/` is assembled in an isolated directory and initialized with a **brand-new Git history** (`git init`) containing zero commits from the private workspace.
2. **Zero Hardcoded Paths or Accounts**: All paths resolve dynamically from `Path(__file__).resolve()` or environment variables (`RESEARCH_SWARM_ROOT`, `AGY_BIN`, `RESEARCH_SWARM_PYTHON`).
3. **Zero Runtime Data or Credentials**: `research_system/data/`, `research_monitor/data/`, `*.db`, `*.log`, `.venv/`, `.env`, and private transcripts are completely absent and blocked via `.gitignore`.
4. **Automated Secret & Path Scan**: Verified zero matches for API key patterns (`AIza`, `sk-`, `ghp_`, `gho_`, `Bearer`), private tokens, personal usernames/emails, or `/Users/` absolute paths across the entire `ResearchSwarm/` repository and its Git commit history.
