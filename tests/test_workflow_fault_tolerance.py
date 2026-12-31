"""Comprehensive M2 tests for experiment registry, monitor sync, 7-role workflow, gates, retry, checkpoint/resume, human intervention, and budget circuit breakers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SYSTEM_PARENT = Path(__file__).resolve().parent.parent
if str(SYSTEM_PARENT) not in sys.path:
    sys.path.insert(0, str(SYSTEM_PARENT))

from research_system.cli import main as cli_main
from research_system.config import ResearchBudgetConfig, ResearchPaths
from research_system.experiment_registry import ExperimentRegistry, compute_sha256
from research_system.monitor_sync import MonitorSync
from research_system.roles.base import RoleContext, RoleExecutionResult
from research_system.roles.handlers import (
    handle_s1_pi_plan,
    handle_s2_literature,
    handle_s3_theory,
    handle_s4_implementation,
)
from research_system.workflow import STAGE_SEQUENCE, WorkflowOrchestrator


def _seed_placeholder_sphere_extension(target_dir: Path) -> None:
    """Seed target_dir inside tmp_path with a NotImplementedError placeholder for OnePlusOneES1FifthRestart."""
    from research_system.config import SPHERE_EXTENSION_DIR

    target_dir.mkdir(parents=True, exist_ok=True)
    for item in SPHERE_EXTENSION_DIR.iterdir():
        if item.name in {"__pycache__", ".pytest_cache"}:
            continue
        if item.is_file():
            shutil.copy2(item, target_dir / item.name)

    cand_path = target_dir / "candidate_optimizers.py"
    src = cand_path.read_text(encoding="utf-8")
    start_marker = "class OnePlusOneES1FifthRestart(BaseOptimizer):"
    end_marker = "OPTIMIZER_REGISTRY: Dict[str, Type[BaseOptimizer]]"
    start_idx = src.find(start_marker)
    end_idx = src.find(end_marker)
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        stub = (
            "class OnePlusOneES1FifthRestart(BaseOptimizer):\n"
            '    """Placeholder for S4_IMPLEMENTATION: 1/5th-success-rule (1+1)-ES with stagnation restart."""\n\n'
            '    algorithm_name = "OnePlusOneES_1FifthRestart"\n\n'
            "    def run(self, step_callback: Optional[StepCallback] = None) -> OptimizationSummary:\n"
            '        raise NotImplementedError("Placeholder for S4_IMPLEMENTATION")\n\n\n'
        )
        cand_path.write_text(src[:start_idx] + stub + src[end_idx:], encoding="utf-8")


def _make_valid_handlers(
    *,
    overrides: dict | None = None,
    call_log: list[str] | None = None,
) -> dict:
    """Create fast deterministic stage handlers covering all 8 stages."""

    def _rec(stage: str) -> None:
        if call_log is not None:
            call_log.append(stage)

    def s1(ctx: RoleContext) -> RoleExecutionResult:
        _rec("S1_PI_PLAN")
        plan = {
            "cycle_id": ctx.cycle_id,
            "objective": "Test objective",
            "study_matrix": {"evaluation_budget": 100, "planned_total_runs": 2},
            "summary": "Planned 2 runs",
        }
        p = ctx.artifacts_dir / "cycle_plan.json"
        p.write_text(json.dumps(plan), encoding="utf-8")
        ctx.cycle_state["plan"] = plan
        return RoleExecutionResult(ok=True, summary="S1 ok", artifacts_out=[str(p)], output_data=plan)

    def s2(ctx: RoleContext) -> RoleExecutionResult:
        _rec("S2_LITERATURE")
        readme = ctx.paths.sphere_baseline_dir / "README.md"
        lit = {
            "cycle_id": ctx.cycle_id,
            "web_search_status": "unavailable_offline",
            "citations": [
                {
                    "citation_id": "LIT-001",
                    "source_type": "local_file",
                    "title": "Sphere README",
                    "path": str(readme),
                    "sha256": compute_sha256(readme),
                    "summary": "Baseline spec",
                }
            ],
        }
        p = ctx.artifacts_dir / "literature_survey.json"
        p.write_text(json.dumps(lit), encoding="utf-8")
        ctx.cycle_state["literature_survey"] = lit
        return RoleExecutionResult(ok=True, summary="S2 ok", artifacts_out=[str(p)], output_data=lit)

    def s3(ctx: RoleContext) -> RoleExecutionResult:
        _rec("S3_THEORY")
        theory = {
            "cycle_id": ctx.cycle_id,
            "mathematical_derivation": {
                "algorithm": "OnePlusOneES_1FifthRestart",
                "update_rule": "1/5th rule",
                "stagnation_restart_rule": "restart on stagnation",
                "bounds_handling": "clip",
            },
            "hypotheses": [
                {
                    "hypothesis_id": "H1",
                    "statement": "ES beats RS",
                    "metric": "best_loss",
                    "null_hypothesis": "ES >= RS",
                    "expected_direction": "lower",
                    "falsification_criterion": "p >= 0.05",
                }
            ],
        }
        p = ctx.artifacts_dir / "theory_derivation.json"
        p.write_text(json.dumps(theory), encoding="utf-8")
        ctx.cycle_state["theory_derivation"] = theory
        return RoleExecutionResult(ok=True, summary="S3 ok", artifacts_out=[str(p)], output_data=theory)

    def s4(ctx: RoleContext) -> RoleExecutionResult:
        _rec("S4_IMPLEMENTATION")
        impl = {
            "cycle_id": ctx.cycle_id,
            "workspace_id": "",
            "algorithm": "OnePlusOneES_1FifthRestart",
            "unit_test_passed": True,
            "diff_summary": {"modified": ["candidate_optimizers.py"]},
        }
        ctx.cycle_state["implementation_report"] = impl
        return RoleExecutionResult(ok=True, summary="S4 ok", output_data=impl)

    def s5(ctx: RoleContext) -> RoleExecutionResult:
        _rec("S5_EXPERIMENT")
        run_dir = ctx.paths.monitor_experiments_dir / f"exp_test_{ctx.cycle_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        m_path = run_dir / "metrics.jsonl"
        m_path.write_text(
            json.dumps({"iteration": 1, "loss": 1.0, "best_loss": 1.0, "fitness": -1.0, "best_fitness": -1.0}) + "\n",
            encoding="utf-8",
        )
        run_rec = ctx.registry.record_experiment_run(
            run_id=run_dir.name,
            cycle_id=ctx.cycle_id,
            role="experiment",
            problem="Sphere",
            algorithm="OnePlusOneES_1FifthRestart",
            dimension=5,
            seed=42,
            status="completed",
            run_dir=run_dir,
            extra={"max_iterations": 1},
        )
        runs = [run_rec]
        summary = {"cycle_id": ctx.cycle_id, "runs": runs, "total_runs": 1, "completed_runs": 1, "failed_runs": 0}
        ctx.cycle_state["experiment_runs"] = runs
        ctx.cycle_state["experiment_summary"] = summary
        return RoleExecutionResult(ok=True, summary="S5 ok", output_data=summary, exp_runs_used=1)

    def s6(ctx: RoleContext) -> RoleExecutionResult:
        _rec("S6_ANALYSIS")
        rep = {"report_path": str(ctx.artifacts_dir / "analysis_report.json"), "summary_table": [], "pairwise_tests": []}
        Path(rep["report_path"]).write_text(json.dumps(rep), encoding="utf-8")
        ctx.cycle_state["analysis_report"] = rep
        return RoleExecutionResult(ok=True, summary="S6 ok", artifacts_out=[rep["report_path"]], output_data=rep)

    def s7(ctx: RoleContext) -> RoleExecutionResult:
        _rec("S7_REVIEWER")
        audit = {"verdict": "APPROVE", "target_stage": None, "checks": [{"name": "all", "ok": True}], "summary": "Approved", "issues": []}
        p = ctx.artifacts_dir / "reviewer_audit.json"
        p.write_text(json.dumps(audit), encoding="utf-8")
        ctx.cycle_state["reviewer_audit"] = audit
        return RoleExecutionResult(ok=True, summary="Approved", artifacts_out=[str(p)], output_data=audit, verdict="APPROVE")

    def s8(ctx: RoleContext) -> RoleExecutionResult:
        _rec("S8_PI_SYNTHESIS")
        synth = {"cycle_id": ctx.cycle_id, "objective": "Test", "study_matrix": {}, "summary": "Done"}
        ctx.monitor_sync.append_research_round(
            hypothesis="Test hyp",
            algorithm_changes="Test change",
            experiment_results="1 run ok",
            conclusion="Verified",
            linked_experiment="exp_test",
            cycle_id=ctx.cycle_id,
        )
        ctx.monitor_sync.archive_cycle_log(ctx.cycle_id, "cycle completed")
        return RoleExecutionResult(ok=True, summary="S8 ok", output_data=synth)

    handlers = {
        "S1_PI_PLAN": s1,
        "S2_LITERATURE": s2,
        "S3_THEORY": s3,
        "S4_IMPLEMENTATION": s4,
        "S5_EXPERIMENT": s5,
        "S6_ANALYSIS": s6,
        "S7_REVIEWER": s7,
        "S8_PI_SYNTHESIS": s8,
    }
    if overrides:
        handlers.update(overrides)
    return handlers


class TestExperimentRegistryAndMonitorSync(unittest.TestCase):
    def test_experiment_registry_and_integrity_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            paths = ResearchPaths.for_testing(tmp_path)
            reg = ExperimentRegistry(paths=paths)

            run_dir = paths.monitor_experiments_dir / "run_001"
            run_dir.mkdir(parents=True)
            (run_dir / "metrics.jsonl").write_text('{"iteration": 1, "loss": 0.5}\n', encoding="utf-8")
            (run_dir / "run.log").write_text("ok\n", encoding="utf-8")

            rec = reg.record_experiment_run(
                run_id="run_001",
                cycle_id="cycle_a",
                role="experiment",
                problem="Sphere",
                algorithm="RandomSearch",
                dimension=5,
                seed=42,
                status="completed",
                run_dir=run_dir,
            )
            self.assertEqual(rec["metrics_sha256"], compute_sha256(run_dir / "metrics.jsonl"))
            self.assertEqual(len(reg.list_experiment_runs("cycle_a")), 1)
            self.assertEqual(len(reg.list_experiment_runs("cycle_b")), 0)

            art_file = paths.artifacts_dir / "cycle_a" / "report.json"
            art_file.parent.mkdir(parents=True, exist_ok=True)
            art_file.write_text('{"ok": true}\n', encoding="utf-8")

            reg.register_artifact("cycle_a", "analysis", "report", art_file, {"note": "v1"})
            self.assertEqual(len(reg.list_artifacts("cycle_a")), 1)
            check_ok = reg.verify_artifact_integrity("cycle_a")
            self.assertTrue(check_ok["ok"])
            self.assertEqual(check_ok["verified"], 1)

            # Tamper detection
            art_file.write_text('{"ok": false}\n', encoding="utf-8")
            check_bad = reg.verify_artifact_integrity("cycle_a")
            self.assertFalse(check_bad["ok"])
            self.assertEqual(len(check_bad["mismatches"]), 1)

            # Outside workspace root rejected
            outside_file = Path("/etc/hosts")
            if outside_file.exists():
                with self.assertRaises(ValueError):
                    reg.register_artifact("cycle_a", "analysis", "bad", outside_file)

    def test_monitor_sync_all_seven_roles_and_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            orch = WorkflowOrchestrator(paths=paths, stage_handlers=_make_valid_handlers())
            state = orch.run_cycle(cycle_id="cycle_sync")
            self.assertEqual(state["status"], "completed")

            expected_files = [
                "agent_pi.json",
                "agent_literature.json",
                "agent_theory.json",
                "agent_implementation.json",
                "agent_experiment.json",
                "agent_analysis.json",
                "agent_reviewer.json",
            ]
            for fname in expected_files:
                fpath = paths.monitor_agents_dir / fname
                self.assertTrue(fpath.exists(), f"Missing {fname}")
                payload = json.loads(fpath.read_text(encoding="utf-8"))
                for key in ("agent_id", "role", "status", "current_task", "progress", "last_message", "updated_at", "pid", "extra"):
                    self.assertIn(key, payload)
                self.assertEqual(payload["status"], "completed")
                self.assertEqual(payload["extra"]["cycle_id"], "cycle_sync")
                self.assertEqual(payload["extra"]["dispatch_backend"], "local_deterministic")

            self.assertTrue(paths.monitor_notes_path.exists())
            notes_lines = [l for l in paths.monitor_notes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(notes_lines), 1)
            note = json.loads(notes_lines[0])
            self.assertEqual(note["round_id"], "R001")
            self.assertEqual(note["cycle_id"], "cycle_sync")
            self.assertTrue(any(paths.monitor_log_archives_dir.glob("*cycle_sync*.log")))


class TestWorkflowGatesRetryAndRecovery(unittest.TestCase):
    def test_stage_gates_g1_g2_g3_g4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # G1 failure: fabricated citation source_type
            paths_g1 = ResearchPaths.for_testing(tmp_path / "g1")
            def bad_s2(ctx: RoleContext) -> RoleExecutionResult:
                ctx.cycle_state["literature_survey"] = {"citations": [{"source_type": "invented"}]}
                return RoleExecutionResult(ok=True, summary="bad lit", output_data=ctx.cycle_state["literature_survey"])
            orch_g1 = WorkflowOrchestrator(paths=paths_g1, stage_handlers=_make_valid_handlers(overrides={"S2_LITERATURE": bad_s2}))
            st_g1 = orch_g1.run_cycle(cycle_id="c_g1")
            self.assertEqual(st_g1["status"], "waiting_human")
            self.assertEqual(st_g1["current_stage"], "S3_THEORY")

            # G2 real isolated workspace promotion + S1..S4 handlers
            paths_g2 = ResearchPaths.for_testing(tmp_path / "g2")
            _seed_placeholder_sphere_extension(paths_g2.sphere_extension_dir)
            orch_g2 = WorkflowOrchestrator(
                paths=paths_g2,
                stage_handlers=_make_valid_handlers(
                    overrides={
                        "S1_PI_PLAN": handle_s1_pi_plan,
                        "S2_LITERATURE": handle_s2_literature,
                        "S3_THEORY": handle_s3_theory,
                        "S4_IMPLEMENTATION": handle_s4_implementation,
                    }
                ),
            )
            st_g2 = orch_g2.run_cycle(cycle_id="c_g2")
            self.assertEqual(st_g2["status"], "completed")
            self.assertIn("candidate_optimizers.py", st_g2["promote_result"]["modified"])
            promoted_code = (paths_g2.sphere_extension_dir / "candidate_optimizers.py").read_text(encoding="utf-8")
            es_section = promoted_code.split("class OnePlusOneES1FifthRestart", 1)[1]
            self.assertNotIn("NotImplementedError", es_section)

            # G2 conflict escalation -> waiting_human
            paths_g2c = ResearchPaths.for_testing(tmp_path / "g2_conflict")
            _seed_placeholder_sphere_extension(paths_g2c.sphere_extension_dir)
            def conflict_s4(ctx: RoleContext) -> RoleExecutionResult:
                res = handle_s4_implementation(ctx)
                # Mutate canonical target file after S4 created workspace to simulate concurrent edit
                cand = ctx.paths.sphere_extension_dir / "candidate_optimizers.py"
                cand.write_text(cand.read_text(encoding="utf-8") + "\n# concurrent edit\n", encoding="utf-8")
                return res
            orch_g2c = WorkflowOrchestrator(
                paths=paths_g2c,
                stage_handlers=_make_valid_handlers(
                    overrides={
                        "S1_PI_PLAN": handle_s1_pi_plan,
                        "S2_LITERATURE": handle_s2_literature,
                        "S3_THEORY": handle_s3_theory,
                        "S4_IMPLEMENTATION": conflict_s4,
                    }
                ),
            )
            st_g2c = orch_g2c.run_cycle(cycle_id="c_g2c")
            self.assertEqual(st_g2c["status"], "waiting_human")
            self.assertEqual(st_g2c["current_stage"], "S4_IMPLEMENTATION")

            # G3 failure: NaN in metrics.jsonl
            paths_g3 = ResearchPaths.for_testing(tmp_path / "g3")
            def bad_s5(ctx: RoleContext) -> RoleExecutionResult:
                rdir = ctx.paths.monitor_experiments_dir / "bad_run"
                rdir.mkdir(parents=True, exist_ok=True)
                mp = rdir / "metrics.jsonl"
                mp.write_text('{"iteration": 1, "loss": NaN, "best_loss": 1.0}\n', encoding="utf-8")
                ctx.cycle_state["experiment_runs"] = [{"run_id": "bad_run", "status": "completed", "metrics_path": str(mp)}]
                return RoleExecutionResult(ok=True, summary="nan", output_data={"runs": ctx.cycle_state["experiment_runs"]})
            orch_g3 = WorkflowOrchestrator(paths=paths_g3, stage_handlers=_make_valid_handlers(overrides={"S5_EXPERIMENT": bad_s5}))
            st_g3 = orch_g3.run_cycle(cycle_id="c_g3")
            self.assertEqual(st_g3["status"], "waiting_human")
            self.assertEqual(st_g3["current_stage"], "S5_EXPERIMENT")

            # G4 REJECT -> waiting_human
            paths_g4 = ResearchPaths.for_testing(tmp_path / "g4")
            def reject_s7(ctx: RoleContext) -> RoleExecutionResult:
                return RoleExecutionResult(ok=True, summary="Integrity violation", verdict="REJECT", output_data={"verdict": "REJECT"})
            orch_g4 = WorkflowOrchestrator(paths=paths_g4, stage_handlers=_make_valid_handlers(overrides={"S7_REVIEWER": reject_s7}))
            st_g4 = orch_g4.run_cycle(cycle_id="c_g4")
            self.assertEqual(st_g4["status"], "waiting_human")
            self.assertEqual(st_g4["current_stage"], "S7_REVIEWER")

    def test_failure_retry_and_exhaustion_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Succeeds on 3rd attempt (2 retries used == max_retries_per_task=2)
            paths_ok = ResearchPaths.for_testing(tmp_path / "retry_ok")
            attempts = {"n": 0}
            def flaky_s2(ctx: RoleContext) -> RoleExecutionResult:
                attempts["n"] += 1
                if attempts["n"] <= 2:
                    return RoleExecutionResult(ok=False, summary="transient failure", error="network blip")
                return _make_valid_handlers()["S2_LITERATURE"](ctx)

            orch_ok = WorkflowOrchestrator(
                paths=paths_ok,
                budget=ResearchBudgetConfig(max_retries_per_task=2),
                stage_handlers=_make_valid_handlers(overrides={"S2_LITERATURE": flaky_s2}),
            )
            st_ok = orch_ok.run_cycle(cycle_id="c_retry_ok")
            self.assertEqual(st_ok["status"], "completed")
            self.assertEqual(attempts["n"], 3)
            self.assertEqual(orch_ok.task_queue.get_task("S2_LITERATURE").attempt, 2)

            # Exhausts retries -> blocked_human & waiting_human
            paths_fail = ResearchPaths.for_testing(tmp_path / "retry_fail")
            def always_fail_s2(ctx: RoleContext) -> RoleExecutionResult:
                return RoleExecutionResult(ok=False, summary="hard failure", error="boom")

            orch_fail = WorkflowOrchestrator(
                paths=paths_fail,
                budget=ResearchBudgetConfig(max_retries_per_task=2),
                stage_handlers=_make_valid_handlers(overrides={"S2_LITERATURE": always_fail_s2}),
            )
            st_fail = orch_fail.run_cycle(cycle_id="c_retry_fail")
            self.assertEqual(st_fail["status"], "waiting_human")
            self.assertEqual(orch_fail.task_queue.get_task("S2_LITERATURE").status, "blocked_human")
            hr_file = paths_fail.human_requests_dir / "c_retry_fail.json"
            self.assertTrue(hr_file.exists())
            self.assertEqual(json.loads(hr_file.read_text(encoding="utf-8"))["status"], "pending")

    def test_checkpoint_resume_and_dead_pid_orphan_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            calls: list[str] = []

            # Simulate interruption during S4 via SIGTERM
            def interrupt_s4(ctx: RoleContext) -> RoleExecutionResult:
                calls.append("S4_INTERRUPT")
                os.kill(os.getpid(), signal.SIGTERM)
                return RoleExecutionResult(ok=True, summary="interrupted")

            orch1 = WorkflowOrchestrator(
                paths=paths,
                stage_handlers=_make_valid_handlers(overrides={"S4_IMPLEMENTATION": interrupt_s4}, call_log=calls),
            )
            st1 = orch1.run_cycle(cycle_id="c_resume")
            self.assertEqual(st1["current_stage"], "S4_IMPLEMENTATION")
            self.assertEqual(st1["completed_stages"], ["S1_PI_PLAN", "S2_LITERATURE", "S3_THEORY"])

            # Simulate crashed worker by replacing worker_pid on S4 task with a dead PID
            dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
            dead_proc.wait()
            orch1.task_queue.update_task("S4_IMPLEMENTATION", status="running", worker_pid=dead_proc.pid)

            resumed_calls: list[str] = []
            orch2 = WorkflowOrchestrator(
                paths=paths,
                stage_handlers=_make_valid_handlers(call_log=resumed_calls),
            )
            st2 = orch2.resume_cycle("c_resume")
            self.assertEqual(st2["status"], "completed")
            # S1..S3 MUST NOT re-execute on resume
            self.assertEqual(
                resumed_calls,
                ["S4_IMPLEMENTATION", "S5_EXPERIMENT", "S6_ANALYSIS", "S7_REVIEWER", "S8_PI_SYNTHESIS"],
            )
            self.assertEqual(orch2.task_queue.get_task("S4_IMPLEMENTATION").attempt, 1)

    def test_revise_bounded_rework_appends_revisioned_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            calls: list[str] = []
            rev_calls = {"n": 0}

            def revise_then_approve(ctx: RoleContext) -> RoleExecutionResult:
                calls.append(ctx.task.task_id)
                rev_calls["n"] += 1
                if rev_calls["n"] == 1:
                    return RoleExecutionResult(
                        ok=True,
                        summary="Need parameter tweak",
                        verdict="REVISE",
                        target_stage="S4_IMPLEMENTATION",
                        output_data={"verdict": "REVISE", "target_stage": "S4_IMPLEMENTATION"},
                    )
                return RoleExecutionResult(
                    ok=True,
                    summary="Looks good now",
                    verdict="APPROVE",
                    output_data={"verdict": "APPROVE"},
                )

            orch = WorkflowOrchestrator(
                paths=paths,
                budget=ResearchBudgetConfig(max_stage_revisions=2),
                stage_handlers=_make_valid_handlers(overrides={"S7_REVIEWER": revise_then_approve}, call_log=calls),
            )
            st = orch.run_cycle(cycle_id="c_revise")
            self.assertEqual(st["status"], "completed")
            self.assertEqual(st["revisions_used"], 1)

            tasks = {t.task_id: t for t in orch.task_queue.list_tasks("c_revise")}
            for expected_id in (
                "S4_IMPLEMENTATION",
                "S4_IMPLEMENTATION_rev1",
                "S5_EXPERIMENT_rev1",
                "S6_ANALYSIS_rev1",
                "S7_REVIEWER_rev1",
                "S8_PI_SYNTHESIS",
            ):
                self.assertIn(expected_id, tasks)
                self.assertEqual(tasks[expected_id].status, "completed")

    def test_human_intervention_approve_retry_stage_and_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. approve resolution advances past blocked stage
            paths_app = ResearchPaths.for_testing(tmp_path / "approve")
            def fail_s4(ctx: RoleContext) -> RoleExecutionResult:
                return RoleExecutionResult(ok=False, summary="fail", error="blocked")
            orch_app = WorkflowOrchestrator(
                paths=paths_app,
                budget=ResearchBudgetConfig(max_retries_per_task=0),
                stage_handlers=_make_valid_handlers(overrides={"S4_IMPLEMENTATION": fail_s4}),
            )
            st = orch_app.run_cycle(cycle_id="c_app")
            self.assertEqual(st["status"], "waiting_human")
            orch_app.resolve_human_intervention("c_app", "approve", note="Manual fix applied")
            st_resumed = WorkflowOrchestrator(paths=paths_app, stage_handlers=_make_valid_handlers()).resume_cycle("c_app")
            self.assertEqual(st_resumed["status"], "completed")

            # 2. retry_stage resolution re-runs the blocked stage
            paths_ret = ResearchPaths.for_testing(tmp_path / "retry_stage")
            orch_ret = WorkflowOrchestrator(
                paths=paths_ret,
                budget=ResearchBudgetConfig(max_retries_per_task=0),
                stage_handlers=_make_valid_handlers(overrides={"S4_IMPLEMENTATION": fail_s4}),
            )
            st_r = orch_ret.run_cycle(cycle_id="c_ret")
            self.assertEqual(st_r["status"], "waiting_human")
            orch_ret.resolve_human_intervention("c_ret", "retry_stage", note="Retry with fixed handler")
            calls: list[str] = []
            st_r2 = WorkflowOrchestrator(
                paths=paths_ret,
                stage_handlers=_make_valid_handlers(call_log=calls),
            ).resume_cycle("c_ret")
            self.assertEqual(st_r2["status"], "completed")
            self.assertIn("S4_IMPLEMENTATION", calls)

            # 2b. repeated retry_stage on real handle_s4_implementation never collides on ws_id
            paths_ws_retry = ResearchPaths.for_testing(tmp_path / "retry_stage_ws")
            _seed_placeholder_sphere_extension(paths_ws_retry.sphere_extension_dir)
            s4_attempts = {"n": 0}
            def real_s4_then_fail_s5(ctx: RoleContext) -> RoleExecutionResult:
                res = handle_s4_implementation(ctx)
                return res
            def fail_once_s5(ctx: RoleContext) -> RoleExecutionResult:
                s4_attempts["n"] += 1
                if s4_attempts["n"] == 1:
                    return RoleExecutionResult(ok=False, summary="s5 fail", error="s5 err")
                return _make_valid_handlers()["S5_EXPERIMENT"](ctx)
            orch_ws = WorkflowOrchestrator(
                paths=paths_ws_retry,
                budget=ResearchBudgetConfig(max_retries_per_task=0),
                stage_handlers=_make_valid_handlers(
                    overrides={"S4_IMPLEMENTATION": real_s4_then_fail_s5, "S5_EXPERIMENT": fail_once_s5}
                ),
            )
            st_ws1 = orch_ws.run_cycle(cycle_id="c_ws_ret")
            self.assertEqual(st_ws1["status"], "waiting_human")
            # Manually roll back to S4 via retry_stage twice to verify unique workspace IDs
            orch_ws.resolve_human_intervention("c_ws_ret", "abort", note="reset")
            # Test direct handle_s4_implementation call twice on same cycle_id & task.attempt
            from research_system.roles.base import RoleContext as _RC
            from research_system.task_queue import TaskRecord as _TR
            t_dummy = _TR(task_id="S4_IMPLEMENTATION", cycle_id="c_ws_dup", role="implementation", stage="S4_IMPLEMENTATION", title="Impl", attempt=0)
            for _ in range(3):
                c_dup = _RC(
                    cycle_id="c_ws_dup",
                    stage="S4_IMPLEMENTATION",
                    task=t_dummy,
                    paths=paths_ws_retry,
                    budget=ResearchBudgetConfig(),
                    mode="deterministic",
                    registry=orch_ws.registry,
                    message_bus=orch_ws.message_bus,
                    workspace_manager=orch_ws.workspace_manager,
                    monitor_sync=orch_ws.monitor_sync,
                    cycle_state={},
                    artifacts_dir=paths_ws_retry.artifacts_dir / "c_ws_dup",
                )
                r_dup = handle_s4_implementation(c_dup)
                self.assertTrue(r_dup.ok, r_dup.error)
            self.assertTrue((paths_ws_retry.workspaces_dir / "ws_c_ws_dup_S4_IMPLEMENTATION").exists())
            self.assertTrue((paths_ws_retry.workspaces_dir / "ws_c_ws_dup_S4_IMPLEMENTATION_a0").exists())
            self.assertTrue((paths_ws_retry.workspaces_dir / "ws_c_ws_dup_S4_IMPLEMENTATION_a0_1").exists())

            # 3. abort resolution transitions to aborted_human
            paths_ab = ResearchPaths.for_testing(tmp_path / "abort")
            orch_ab = WorkflowOrchestrator(
                paths=paths_ab,
                budget=ResearchBudgetConfig(max_retries_per_task=0),
                stage_handlers=_make_valid_handlers(overrides={"S4_IMPLEMENTATION": fail_s4}),
            )
            orch_ab.run_cycle(cycle_id="c_ab")
            orch_ab.resolve_human_intervention("c_ab", "abort", note="Cancel cycle")
            ckpt_ab = orch_ab.load_checkpoint("c_ab")
            self.assertEqual(ckpt_ab["status"], "aborted_human")

    def test_all_budget_circuit_breakers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. max_cycles
            paths_cyc = ResearchPaths.for_testing(tmp_path / "b_cycles")
            orch_cyc = WorkflowOrchestrator(
                paths=paths_cyc,
                budget=ResearchBudgetConfig(max_cycles=1),
                stage_handlers=_make_valid_handlers(),
            )
            self.assertEqual(orch_cyc.run_cycle(cycle_id="c1")["status"], "completed")
            c2 = orch_cyc.run_cycle(cycle_id="c2")
            self.assertEqual(c2["status"], "aborted_budget")
            self.assertIn("max_cycles", c2["breaker_reason"])

            # 2. max_stage_transitions
            paths_tr = ResearchPaths.for_testing(tmp_path / "b_trans")
            orch_tr = WorkflowOrchestrator(
                paths=paths_tr,
                budget=ResearchBudgetConfig(max_stage_transitions=3),
                stage_handlers=_make_valid_handlers(),
            )
            st_tr = orch_tr.run_cycle(cycle_id="c_tr")
            self.assertEqual(st_tr["status"], "aborted_budget")
            self.assertIn("max_stage_transitions", st_tr["breaker_reason"])

            # 3. max_stage_revisions
            paths_rev = ResearchPaths.for_testing(tmp_path / "b_rev")
            def always_revise(ctx: RoleContext) -> RoleExecutionResult:
                return RoleExecutionResult(ok=True, summary="revise", verdict="REVISE", target_stage="S6_ANALYSIS", output_data={"verdict": "REVISE"})
            orch_rev = WorkflowOrchestrator(
                paths=paths_rev,
                budget=ResearchBudgetConfig(max_stage_revisions=1),
                stage_handlers=_make_valid_handlers(overrides={"S7_REVIEWER": always_revise}),
            )
            st_rev = orch_rev.run_cycle(cycle_id="c_rev")
            self.assertEqual(st_rev["status"], "aborted_budget")
            self.assertIn("max_stage_revisions", st_rev["breaker_reason"])

            # 4. max_wall_time_seconds
            paths_wt = ResearchPaths.for_testing(tmp_path / "b_wall")
            def slow_s2(ctx: RoleContext) -> RoleExecutionResult:
                time.sleep(0.15)
                return _make_valid_handlers()["S2_LITERATURE"](ctx)
            orch_wt = WorkflowOrchestrator(
                paths=paths_wt,
                budget=ResearchBudgetConfig(max_wall_time_seconds=0.05),
                stage_handlers=_make_valid_handlers(overrides={"S2_LITERATURE": slow_s2}),
            )
            st_wt = orch_wt.run_cycle(cycle_id="c_wt")
            self.assertEqual(st_wt["status"], "aborted_budget")
            self.assertIn("max_wall_time_seconds", st_wt["breaker_reason"])

            # 5. max_agy_calls
            paths_agy = ResearchPaths.for_testing(tmp_path / "b_agy")
            def agy_s1(ctx: RoleContext) -> RoleExecutionResult:
                res = _make_valid_handlers()["S1_PI_PLAN"](ctx)
                res.agy_calls_used = 3
                return res
            orch_agy = WorkflowOrchestrator(
                paths=paths_agy,
                budget=ResearchBudgetConfig(max_agy_calls=2),
                stage_handlers=_make_valid_handlers(overrides={"S1_PI_PLAN": agy_s1}),
            )
            st_agy = orch_agy.run_cycle(cycle_id="c_agy")
            self.assertEqual(st_agy["status"], "aborted_budget")
            self.assertIn("max_agy_calls", st_agy["breaker_reason"])

            # 6. max_exp_runs
            paths_exp = ResearchPaths.for_testing(tmp_path / "b_exp")
            def many_runs_s5(ctx: RoleContext) -> RoleExecutionResult:
                res = _make_valid_handlers()["S5_EXPERIMENT"](ctx)
                res.exp_runs_used = 5
                return res
            orch_exp = WorkflowOrchestrator(
                paths=paths_exp,
                budget=ResearchBudgetConfig(max_exp_runs=3),
                stage_handlers=_make_valid_handlers(overrides={"S5_EXPERIMENT": many_runs_s5}),
            )
            st_exp = orch_exp.run_cycle(cycle_id="c_exp")
            self.assertEqual(st_exp["status"], "aborted_budget")
            self.assertIn("max_exp_runs", st_exp["breaker_reason"])

            # 7. max_iterations_per_exp
            paths_it = ResearchPaths.for_testing(tmp_path / "b_iter")
            def small_plan_s1(ctx: RoleContext) -> RoleExecutionResult:
                plan = {
                    "cycle_id": ctx.cycle_id,
                    "objective": "Test objective",
                    "study_matrix": {"evaluation_budget": 2, "planned_total_runs": 1},
                    "summary": "Planned 1 run",
                }
                ctx.cycle_state["plan"] = plan
                return RoleExecutionResult(ok=True, summary="S1 ok", output_data=plan)
            def too_many_iters_s5(ctx: RoleContext) -> RoleExecutionResult:
                rdir = ctx.paths.monitor_experiments_dir / "too_long"
                rdir.mkdir(parents=True, exist_ok=True)
                mp = rdir / "metrics.jsonl"
                mp.write_text(
                    "\n".join(json.dumps({"iteration": i, "loss": 1.0, "best_loss": 1.0}) for i in range(1, 12)) + "\n",
                    encoding="utf-8",
                )
                ctx.cycle_state["experiment_runs"] = [{"run_id": "too_long", "status": "completed", "metrics_path": str(mp)}]
                return RoleExecutionResult(ok=True, summary="11 iters", output_data={"runs": ctx.cycle_state["experiment_runs"]}, exp_runs_used=1)
            orch_it = WorkflowOrchestrator(
                paths=paths_it,
                budget=ResearchBudgetConfig(max_iterations_per_exp=5),
                stage_handlers=_make_valid_handlers(overrides={"S1_PI_PLAN": small_plan_s1, "S5_EXPERIMENT": too_many_iters_s5}),
            )
            st_it = orch_it.run_cycle(cycle_id="c_it")
            self.assertEqual(st_it["status"], "aborted_budget")
            self.assertIn("max_iterations_per_exp", st_it["breaker_reason"])

    def test_cli_verify_agy_status_and_intervene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            self.assertEqual(cli_main(["--data-dir", str(data_dir), "verify-agy"]), 0)

            paths = ResearchPaths.for_testing(data_dir)
            orch = WorkflowOrchestrator(
                paths=paths,
                budget=ResearchBudgetConfig(max_retries_per_task=0),
                stage_handlers=_make_valid_handlers(
                    overrides={"S2_LITERATURE": lambda ctx: RoleExecutionResult(ok=False, summary="fail", error="err")}
                ),
            )
            st = orch.run_cycle(cycle_id="cli_cycle")
            self.assertEqual(st["status"], "waiting_human")

            self.assertEqual(cli_main(["--data-dir", str(data_dir), "status", "--cycle-id", "cli_cycle"]), 0)
            self.assertEqual(
                cli_main(["--data-dir", str(data_dir), "intervene", "--cycle-id", "cli_cycle", "--decision", "abort", "--note", "stop"]),
                0,
            )
            self.assertEqual(orch.load_checkpoint("cli_cycle")["status"], "aborted_human")

    def test_agy_hybrid_mode_dispatches_and_records_conversation_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            fake_conv_counter = {"n": 0}

            def fake_run_agy_prompt(role: str, prompt: str, **kwargs):
                from research_system.agy_bridge import AgyRunResult

                fake_conv_counter["n"] += 1
                cid = f"conv_{role}_{fake_conv_counter['n']}"
                return AgyRunResult(
                    ok=True,
                    returncode=0,
                    command=["agy", "-p", "--agent", f"{role}_agent"],
                    cwd=str(kwargs.get("cwd") or paths.project_root),
                    log_file=str(kwargs.get("log_file") or ""),
                    conversation_id=kwargs.get("resume_conversation_id") or cid,
                    structured_output=None,
                    final_text=f"ok from {role}",
                    events=[],
                    tools_initialized=[],
                    stdout="",
                    stderr="",
                    timed_out=False,
                    duration_seconds=0.01,
                    error="",
                )

            def mock_s5(ctx: RoleContext) -> RoleExecutionResult:
                from research_system.roles.handlers import handle_s5_experiment

                def runner(**rkwargs):
                    rdir = ctx.paths.monitor_experiments_dir / "exp_hyb"
                    rdir.mkdir(parents=True, exist_ok=True)
                    mp = rdir / "metrics.jsonl"
                    mp.write_text('{"iteration": 1, "loss": 0.1, "best_loss": 0.1}\n', encoding="utf-8")
                    rec = ctx.registry.record_experiment_run(
                        run_id="exp_hyb",
                        cycle_id=ctx.cycle_id,
                        role="experiment",
                        problem="Sphere",
                        algorithm="OnePlusOneES_1FifthRestart",
                        dimension=5,
                        seed=42,
                        status="completed",
                        run_dir=rdir,
                        extra={"max_iterations": 1},
                    )
                    return {"cycle_id": ctx.cycle_id, "runs": [rec], "total_runs": 1, "completed_runs": 1, "failed_runs": 0}

                return handle_s5_experiment(ctx, runner_fn=runner)

            def mock_s6(ctx: RoleContext) -> RoleExecutionResult:
                from research_system.roles.handlers import handle_s6_analysis

                def analyzer(**akwargs):
                    rep = Path(akwargs["output_dir"]) / "analysis_report.json"
                    rep.write_text(json.dumps({"ok": True}), encoding="utf-8")
                    return {"report_path": str(rep), "summary_table": [], "pairwise_tests": []}

                return handle_s6_analysis(ctx, analysis_fn=analyzer)

            def mock_s7(ctx: RoleContext) -> RoleExecutionResult:
                from research_system.roles.handlers import handle_s7_reviewer

                def auditor(**rkwargs):
                    ap = Path(rkwargs["artifacts_dir"]) / "reviewer_audit.json"
                    payload = {"verdict": "APPROVE", "target_stage": None, "audit_path": str(ap), "checks": [{"name": "ok", "ok": True}], "summary": "ok", "issues": []}
                    ap.write_text(json.dumps(payload), encoding="utf-8")
                    return payload

                return handle_s7_reviewer(ctx, reviewer_fn=auditor)

            with mock.patch("research_system.roles.base.run_agy_prompt", side_effect=fake_run_agy_prompt):
                orch = WorkflowOrchestrator(
                    paths=paths,
                    mode="agy-hybrid",
                    stage_handlers={
                        "S1_PI_PLAN": handle_s1_pi_plan,
                        "S2_LITERATURE": handle_s2_literature,
                        "S3_THEORY": handle_s3_theory,
                        "S4_IMPLEMENTATION": handle_s4_implementation,
                        "S5_EXPERIMENT": mock_s5,
                        "S6_ANALYSIS": mock_s6,
                        "S7_REVIEWER": mock_s7,
                        "S8_PI_SYNTHESIS": _make_valid_handlers()["S8_PI_SYNTHESIS"],
                    },
                )
                # Use real S8 handler as well
                from research_system.roles.handlers import handle_s8_pi_synthesis
                orch.stage_handlers["S8_PI_SYNTHESIS"] = handle_s8_pi_synthesis

                st = orch.run_cycle(cycle_id="c_hybrid")
                self.assertEqual(st["status"], "completed")
                self.assertEqual(st["agy_calls"], 8)
                self.assertEqual(len(st["role_conversations"]), 7)
                for role in ("pi", "literature", "theory", "implementation", "experiment", "analysis", "reviewer"):
                    self.assertIn(role, st["role_conversations"])
                    ag_file = paths.monitor_agents_dir / f"agent_{role}.json"
                    self.assertTrue(ag_file.exists())
                    ag_data = json.loads(ag_file.read_text(encoding="utf-8"))
                    self.assertEqual(ag_data["extra"]["dispatch_backend"], "agy_cli")
                    self.assertTrue(ag_data["extra"]["agy_conversation_id"])


if __name__ == "__main__":
    unittest.main()
