# Contributing to ResearchSwarm

Thank you for your interest in contributing to **ResearchSwarm**!

## Development Setup

```bash
git clone https://github.com/zhangzhou713-zara/ResearchSwarm.git
cd ResearchSwarm
bash scripts/install.sh
```

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/test_monitor_smoke.py
```

## Contribution Guidelines

1. Keep all paths relative to the repository root (`research_system.config.PROJECT_ROOT`); never commit machine-specific paths.
2. Never commit runtime data (`research_system/data/`, `research_monitor/data/`), SQLite databases, logs, or credentials.
3. Preserve all security guards in `research_system/agy_bridge.py` and `research_system/workspace_isolation.py`.
4. Add or update unit tests in `tests/` for any new scheduler, skill, or monitor feature.
5. Contributions are licensed under the [Apache License 2.0](./LICENSE).
