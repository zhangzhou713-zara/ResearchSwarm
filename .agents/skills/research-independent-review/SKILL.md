---
name: research-independent-review
description: >-
  Perform independent adversarial peer review and provenance auditing of
  multi-agent research artifacts, citations, raw metrics, statistical tests,
  workspace diffs, and budget compliance. Use when auditing a completed
  research cycle or mission before accepting conclusions.
---

# Independent Scientific Review (`research-independent-review`)

## Objective
Independently audit every claim, citation, metric, statistical test, code diff, and budget record produced by upstream agents, issuing a grounded verdict (`APPROVE`, `REVISE`, or `REJECT`).

## Audit Checklist
1. **Role & Process Provenance**: Verify all expected tasks, agent records, and real `agy_conversation_id`s (when in hybrid/live mode).
2. **Citation Integrity**: Re-hash every `local_file` citation and verify zero fabricated DOIs, URLs, or unverified external claims.
3. **Metric & Statistical Re-verification**: Independently re-read raw `metrics.jsonl` files, recompute means, medians, and p-values, and flag any discrepancy > `1e-6`.
4. **Matched-Budget Fairness**: Confirm baseline and candidate algorithms ran with identical evaluation budgets and seed sets.
5. **Workspace Cleanliness**: Confirm `sphere_random_search/` was untouched and changes were promoted cleanly via Gate 2.
6. **Budget Compliance**: Confirm wall time, experiment runs, model calls, and worker count remained within configured limits.

## Verification
- Output structured `reviewer_audit.json` and `reviewer_audit.md` listing every check's pass/fail status and evidence.
- Never override a failed deterministic integrity check to `APPROVE`.
