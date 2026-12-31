---
name: research-code-implementation
description: >-
  Implement research algorithms and experiment code strictly inside isolated
  workspaces with unit tests, diff inspection, and conflict-checked promotion.
  Use when writing or modifying scientific code in research_system without
  touching canonical baseline directories directly.
---

# Isolated Code Implementation (`research-code-implementation`)

## Objective
Implement designed algorithms safely inside an isolated workspace (`WorkspaceManager`), verify correctness and determinism via unit/smoke tests, and submit clean diffs for Stage Gate 2 promotion.

## Safety & Isolation Rules
- **Never edit `sphere_random_search/` directly.**
- **Isolated Workspace Only**: Execute edits only within an isolated workspace directory assigned to the task (`cwd == isolated_workspace_dir`), with explicit file locks in SQLite (`file_locks`) preventing concurrent edits to the same file.
- **Permission Discipline**: Never use `--dangerously-skip-permissions`.

## Procedure
1. Acquire target file lock and initialize an isolated workspace via `research_system.workspace_isolation.WorkspaceManager`.
2. Implement the algorithm following the mathematical specification and interface contract.
3. Run isolated smoke & determinism tests (same seed produces bit-identical `best_loss`, finite outputs, bounds respected, exact evaluation count).
4. Compute unified diff and verify zero `base_manifest` conflicts before requesting Gate 2 promotion.

## Verification
- Isolated smoke test exits with code `0`.
- `WorkspaceManager.compute_diff()` confirms `has_conflicts == False`.
- No files outside the isolated workspace were modified prior to promotion.
