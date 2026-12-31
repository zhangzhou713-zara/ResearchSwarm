"""End-to-end tests for M3: 30-run study, exact analysis, Reviewer audit, and research_monitor UI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MONITOR_ROOT = PROJECT_ROOT / "research_monitor"
for p in (PROJECT_ROOT, MONITOR_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from monitor.experiment_store import _load_managed_experiment
from monitor.research_system_bridge import load_research_system_state
from research_system.analysis.stats_and_plots import (
    mann_whitney_u_test,
    regularized_incomplete_beta,
    welch_t_test,
)
from research_system.config import DEFAULT_BUDGET, ROLE_ORDER, ROLES, ResearchBudgetConfig, ResearchPaths
from research_system.experiment_registry import ExperimentRegistry
from research_system.experiments.sphere_study import BudgetExceededError, run_sphere_study
from research_system.messaging import MessageBus
from research_system.reviewer.audit import run_reviewer_audit
from research_system.task_queue import TaskQueue
from research_system.workflow import STAGE_SEQUENCE, WorkflowOrchestrator


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class TestSingleCycleE2E(unittest.TestCase):
    def test_full_7_role_cycle_on_isolated_workspace(self) -> None:
        baseline_file = PROJECT_ROOT / "examples" / "sphere_optimization" / "src" / "random_search.py"
        baseline_sha_before = _sha256(baseline_file)

        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            orch = WorkflowOrchestrator(paths=paths, budget=DEFAULT_BUDGET, mode="deterministic")
            state = orch.run_cycle(cycle_id="e2e_cycle_001")

            self.assertEqual(state["status"], "completed", msg=state.get("breaker_reason"))
            self.assertEqual(state["completed_stages"], list(STAGE_SEQUENCE))
            self.assertEqual(state["exp_runs"], 30)
            self.assertEqual(state["revisions_used"], 0)
            self.assertEqual(len(state["experiment_runs"]), 30)

            # Verify Gate 2 promotion created real implementation in isolated sphere_extension_dir
            promoted_opt = paths.sphere_extension_dir / "candidate_optimizers.py"
            self.assertTrue(promoted_opt.is_file())
            self.assertNotIn("is a baseline scaffold placeholder", promoted_opt.read_text(encoding="utf-8"))
            self.assertTrue(state.get("promote_result", {}).get("patch_diff_path"))
            self.assertEqual(_sha256(baseline_file), baseline_sha_before)

            # Verify all 30 runs compatible with research_monitor/monitor/experiment_store.py
            for run in state["experiment_runs"]:
                exp_dir = Path(run["exp_dir"])
                meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
                st = json.loads((exp_dir / "state.json").read_text(encoding="utf-8"))
                self.assertIsNone(meta.get("pid"))
                self.assertIsNone(st.get("pid"))
                self.assertEqual(st.get("status"), "completed")

                loaded = _load_managed_experiment(exp_dir)
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded["status"], "completed")
                self.assertIsNone(loaded["pid"])
                self.assertEqual(loaded["current_iteration"], 1000)

            # Verify task queue & message bus & artifact integrity
            tq = TaskQueue(paths=paths)
            tasks = tq.list_tasks(cycle_id="e2e_cycle_001")
            self.assertEqual(len(tasks), 8)
            self.assertTrue(all(t.status == "completed" for t in tasks))

            bus = MessageBus(paths=paths)
            msgs = bus.list_messages(cycle_id="e2e_cycle_001")
            self.assertGreaterEqual(len(msgs), 8)

            registry = ExperimentRegistry(paths=paths)
            self.assertEqual(len(registry.list_experiment_runs("e2e_cycle_001")), 30)
            integrity = registry.verify_artifact_integrity("e2e_cycle_001")
            self.assertTrue(integrity["ok"], msg=integrity)

            # Verify all 7 monitor agent JSON files and monitor notes/archives
            for role in ROLE_ORDER:
                agent_file = paths.monitor_agents_dir / f"{ROLES[role].monitor_agent_id}.json"
                self.assertTrue(agent_file.is_file(), f"Missing {agent_file}")
                adata = json.loads(agent_file.read_text(encoding="utf-8"))
                self.assertEqual(adata["status"], "completed")
            self.assertTrue(paths.monitor_notes_path.is_file())
            self.assertTrue(list(paths.monitor_log_archives_dir.glob("*.log")))

            # Verify analysis report, SVG, Vega-Lite spec, and scientific results
            artifacts_dir = paths.artifacts_dir / "e2e_cycle_001"
            analysis_report = json.loads((artifacts_dir / "analysis_report.json").read_text(encoding="utf-8"))
            self.assertTrue((artifacts_dir / "analysis_report.md").is_file())
            svg_text = (artifacts_dir / "convergence_chart.svg").read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            vega = json.loads((artifacts_dir / "convergence_vega_spec.json").read_text(encoding="utf-8"))
            self.assertIn("vega-lite", vega.get("$schema", ""))

            by_group = {
                (r["problem"], r["algorithm"]): r
                for r in analysis_report["summary_table"]
            }
            self.assertLess(
                by_group[("Sphere", "OnePlusOneES_1FifthRestart")]["mean_best_loss"],
                by_group[("Sphere", "RandomSearch")]["mean_best_loss"],
            )
            self.assertLess(
                by_group[("Sphere", "OnePlusOneES_1FifthRestart")]["mean_best_loss"],
                by_group[("Sphere", "GaussianHillClimb_FixedSigma")]["mean_best_loss"],
            )
            self.assertLess(
                by_group[("Rastrigin", "OnePlusOneES_1FifthRestart")]["mean_best_loss"],
                by_group[("Rastrigin", "RandomSearch")]["mean_best_loss"],
            )

            # Verify Reviewer APPROVE
            audit = json.loads((artifacts_dir / "reviewer_audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["verdict"], "APPROVE")
            self.assertEqual(audit["passed_count"], audit["total_checks"])
            self.assertEqual(audit["total_checks"], 7)

            # Verify read-only research_system_bridge on populated data_dir
            bridge_state = load_research_system_state(paths.data_dir)
            self.assertTrue(bridge_state["active"])
            self.assertEqual(bridge_state["latest_cycle"]["cycle_id"], "e2e_cycle_001")
            self.assertEqual(len(bridge_state["tasks"]), 8)
            self.assertEqual(bridge_state["latest_reviewer_audit"]["verdict"], "APPROVE")

            # Verify adversarial Reviewer catches tampered metrics -> REVISE
            tampered_report = dict(analysis_report)
            tampered_summary = [dict(row) for row in analysis_report["summary_table"]]
            tampered_summary[0]["mean_best_loss"] = 999.123456
            tampered_report["summary_table"] = tampered_summary
            (artifacts_dir / "analysis_report.json").write_text(
                json.dumps(tampered_report, indent=2), encoding="utf-8"
            )
            revise_audit = run_reviewer_audit(
                paths=paths,
                cycle_id="e2e_cycle_001",
                budget=DEFAULT_BUDGET,
                cycle_state=state,
                artifacts_dir=artifacts_dir,
            )
            self.assertEqual(revise_audit["verdict"], "REVISE")
            self.assertEqual(revise_audit["target_stage"], "S6_ANALYSIS")

            # Verify adversarial Reviewer catches unverified citation -> REJECT
            survey_path = artifacts_dir / "literature_survey.json"
            survey = json.loads(survey_path.read_text(encoding="utf-8"))
            survey["citations"].append(
                {
                    "citation_id": "LIT-FAKE",
                    "source_type": "unverified",
                    "title": "Fabricated Paper",
                    "summary": "Should be rejected",
                }
            )
            survey_path.write_text(json.dumps(survey, indent=2), encoding="utf-8")
            reject_audit = run_reviewer_audit(
                paths=paths,
                cycle_id="e2e_cycle_001",
                budget=DEFAULT_BUDGET,
                cycle_state=state,
                artifacts_dir=artifacts_dir,
            )
            self.assertEqual(reject_audit["verdict"], "REJECT")

    def test_sphere_study_enforces_budget_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            tight_runs_budget = ResearchBudgetConfig(max_exp_runs=10)
            with self.assertRaises(BudgetExceededError):
                run_sphere_study(
                    paths=paths,
                    cycle_id="budget_test",
                    registry=None,
                    budget=tight_runs_budget,
                    study_dir=PROJECT_ROOT / "research_system" / "studies" / "sphere_extension",
                )

            tight_iter_budget = ResearchBudgetConfig(max_iterations_per_exp=500)
            with self.assertRaises(BudgetExceededError):
                run_sphere_study(
                    paths=paths,
                    cycle_id="budget_test_iter",
                    registry=None,
                    budget=tight_iter_budget,
                    study_dir=PROJECT_ROOT / "research_system" / "studies" / "sphere_extension",
                )

    def test_exact_pure_python_statistics_and_bridge_defaults(self) -> None:
        # Exact incomplete beta / Welch t-test / Mann-Whitney U
        p_cauchy = regularized_incomplete_beta(0.5, 0.5, 0.5)
        self.assertAlmostEqual(p_cauchy, 0.5, places=12)

        wt = welch_t_test([0.1, 0.2, 0.15, 0.12, 0.18], [5.0, 5.2, 4.9, 5.1, 5.3])
        self.assertLess(wt["p_value"], 1e-6)

        mwu = mann_whitney_u_test([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
        self.assertEqual(mwu["method"], "exact_permutation")
        self.assertAlmostEqual(mwu["p_value"], 2.0 / 252.0, places=12)

        # Bridge clean inactive defaults when data_dir does not exist
        with tempfile.TemporaryDirectory() as tmp:
            empty_state = load_research_system_state(Path(tmp) / "does_not_exist")
            self.assertFalse(empty_state["active"])
            self.assertEqual(empty_state["tasks"], [])
            self.assertEqual(empty_state["messages"], [])
            self.assertIsNone(empty_state["latest_reviewer_audit"])

    def test_research_monitor_apptest_renders_with_zero_exceptions(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(MONITOR_ROOT / "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, msg=f"AppTest exceptions: {at.exception}")


if __name__ == "__main__":
    unittest.main()
