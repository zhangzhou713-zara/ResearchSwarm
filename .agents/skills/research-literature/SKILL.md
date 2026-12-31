---
name: research-literature
description: >-
  Conduct provenance-verified literature and baseline codebase surveys for AI
  research tasks. Use when an agent needs to inspect existing repository
  baselines, verify local artifacts with SHA-256 hashes, or gather strictly
  verified external citations without fabricating papers, DOIs, or URLs.
---

# Research Literature Survey (`research-literature`)

## Objective
Produce a verifiable literature and baseline survey anchored to real local repository files (path, line range, SHA-256) and, when network access is available, verified external sources with archived metadata hashes.

## Rules
- **Zero Fabrication**: Never invent paper titles, authors, venues, DOIs, URLs, or numeric results.
- **Read-Only Discipline**: Operate in `--mode plan` / read-only mode; do not modify baseline code.
- **Local Provenance**: For every local file cited, record absolute path, line range, and SHA-256 checksum.
- **Offline Honesty**: If external search is unavailable, explicitly set `web_search_status: "unavailable_offline"` and rely strictly on verified repository artifacts.

## Procedure
1. Inspect target baseline directories (e.g., `sphere_random_search/`, `research_system/studies/`, `research_monitor/data/notes/research_log.jsonl`).
2. Compute SHA-256 checksums for cited files (snapshot mutable log files into the mission artifact directory before hashing).
3. Extract exact baseline problem definitions, hyperparameters, evaluation budgets, and prior observed metrics.
4. Output structured JSON containing `citations[]` (`citation_id`, `source_type`, `title`, `path`/`url`, `sha256`/`metadata_hash`, `summary`) and research gaps.

## Verification
- Confirm every cited `local_file` path exists and matches its recorded SHA-256 checksum.
- Confirm zero unverified external claims appear in the output artifact.
