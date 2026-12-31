"""Deterministic regression tests for defects uncovered during Gate 2 review."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research_system.agy_bridge import AgySecurityError, build_agy_command
from research_system.config import DEFAULT_BUDGET, ResearchBudgetConfig, ResearchPaths
from research_system.reviewer.audit import _check_citation_provenance, run_reviewer_audit
from research_system.workflow import WorkflowOrchestrator


class TestGate2Regressions(unittest.TestCase):
    def test_read_only_role_rejects_mode_override_via_extra_args(self) -> None:
        for bad_extra in (
            ["--mode", "accept-edits"],
            ["--mode=accept-edits"],
            ["--mode", "auto"],
            ["--mode=auto"],
        ):
            with self.assertRaises(AgySecurityError, msg=f"Failed to reject extra_args={bad_extra}"):
                build_agy_command("reviewer", "Audit cycle", extra_args=bad_extra)

    def test_reviewer_catches_tampered_median_and_pvalue_in_analysis_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            orch = WorkflowOrchestrator(paths=paths, budget=DEFAULT_BUDGET, mode="deterministic")
            state = orch.run_cycle(cycle_id="reg_tamper")
            self.assertEqual(state["status"], "completed")

            art_dir = paths.artifacts_dir / "reg_tamper"
            rep_path = art_dir / "analysis_report.json"
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            rep["summary_table"][0]["median_best_loss"] = 999999.0
            rep["pairwise_tests"][0]["welch_t"]["p_value"] = 0.0
            rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

            audit = run_reviewer_audit(
                paths=paths,
                cycle_id="reg_tamper",
                budget=DEFAULT_BUDGET,
                cycle_state=state,
                artifacts_dir=art_dir,
            )
            self.assertNotEqual(
                audit["verdict"],
                "APPROVE",
                "Reviewer approved analysis_report.json with tampered median_best_loss and welch_t.p_value",
            )

    def test_max_cycles_persisted_across_separate_orchestrators(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            o1 = WorkflowOrchestrator(paths=paths, budget=ResearchBudgetConfig(max_cycles=1))
            s1 = o1.run_cycle(cycle_id="c1")
            self.assertEqual(s1["status"], "completed")

            o2 = WorkflowOrchestrator(paths=paths, budget=ResearchBudgetConfig(max_cycles=1))
            s2 = o2.run_cycle(cycle_id="c2")
            self.assertEqual(s2["status"], "aborted_budget")
            self.assertIn("max_cycles", s2.get("breaker_reason", ""))

    def test_citation_provenance_remains_valid_after_s8_appends_research_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            # Seed a prior research_log.jsonl entry (just like production monitor_notes_path)
            paths.monitor_notes_path.parent.mkdir(parents=True, exist_ok=True)
            paths.monitor_notes_path.write_text(
                json.dumps({"round_id": "R000", "hypothesis": "seed"}) + "\n",
                encoding="utf-8",
            )
            orch = WorkflowOrchestrator(
                paths=paths,
                budget=ResearchBudgetConfig(max_cycles=2),
                mode="deterministic",
            )
            state = orch.run_cycle(cycle_id="c_lit_post_s8")
            self.assertEqual(state["status"], "completed")

            art_dir = paths.artifacts_dir / "c_lit_post_s8"
            check = _check_citation_provenance(paths, art_dir)
            self.assertTrue(
                check["passed"],
                msg=f"Citation provenance invalidated after S8 appended research_log.jsonl: {check}",
            )


if __name__ == "__main__":
    unittest.main()
