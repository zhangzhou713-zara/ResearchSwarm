# Security Policy

## Security Boundaries & Design Principles

ResearchSwarm enforces strict local-only execution and permission boundaries:

1. **No Permission Bypass**: Passing `--dangerously-skip-permissions` to `agy` raises `AgySecurityError` in both command construction and execution.
2. **Read-Only Role Enforcement**: Literature, Theory, Analysis, and Reviewer roles are locked to `--mode plan`.
3. **Workspace Isolation & File Locks**: Code-editing roles operate inside isolated workspaces (`WorkspaceManager`) with SHA-256 `base_manifest.json` conflict checks and SQLite `file_locks` preventing concurrent edits to the same file. Canonical benchmark baselines (`examples/sphere_optimization/`) are protected from direct mutation.
4. **Localhost-Only Web UI**: `research_monitor` binds strictly to `127.0.0.1` with Streamlit usage stats disabled.
5. **Conservative Resource Circuit Breakers**: Default limits are `max_workers=2`, `max_cycles=1`, `max_wall_time_seconds=900`, `max_model_calls=20`, `max_exp_runs=35`, and `max_iterations_per_exp=5000`.
6. **Own-Account Authentication**: Users authenticate with their own Google Antigravity account (`agy login`). ResearchSwarm never stores, shares, extracts, or proxies OAuth credentials or API keys.

## Secret Hygiene

- Never commit `research_system/data/`, `research_monitor/data/`, `*.db`, `*.log`, `.env`, or personal conversation transcripts.
- All runtime state paths are excluded via `.gitignore`.

## Reporting a Vulnerability

If you discover a security issue in ResearchSwarm (such as a sandbox escape, path traversal, or permission-guard bypass), please report it privately via GitHub Security Advisories rather than opening a public issue.
