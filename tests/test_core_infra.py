"""Comprehensive M1 unit and integration tests for research_system core infra."""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SYSTEM_PARENT = Path(__file__).resolve().parent.parent
if str(SYSTEM_PARENT) not in sys.path:
    sys.path.insert(0, str(SYSTEM_PARENT))

from research_system.agy_bridge import (
    AgySecurityError,
    build_agy_command,
    parse_stream_json_events,
    probe_agy,
    query_conversation_service,
    run_agy_prompt,
)
from research_system.config import (
    DEFAULT_BUDGET,
    GEMINI_AGENTS_DIR,
    PROJECT_ROOT,
    ROLE_ORDER,
    ROLES,
    SPHERE_BASELINE_DIR,
    ResearchBudgetConfig,
    ResearchPaths,
    ensure_directories,
)
from research_system.messaging import MessageBus
from research_system.studies.sphere_extension import (
    create_optimizer,
    evaluate_problem,
)
from research_system.studies.sphere_extension.candidate_optimizers import BaseOptimizer
from research_system.task_queue import (
    DependencyNotSatisfiedError,
    TaskQueue,
    TaskRecord,
)
from research_system.workspace_isolation import (
    ConflictError,
    WorkspaceManager,
)


def _parse_frontmatter(md_text: str) -> dict[str, str]:
    lines = md_text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return {}
    out: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


class TestConfigAndProfiles(unittest.TestCase):
    def test_seven_roles_and_native_agent_profiles(self) -> None:
        self.assertEqual(
            ROLE_ORDER,
            ("pi", "literature", "theory", "implementation", "experiment", "analysis", "reviewer"),
        )
        self.assertEqual(set(ROLES.keys()), set(ROLE_ORDER))
        for role, spec in ROLES.items():
            self.assertTrue(spec.agent_profile_path.exists(), f"Missing profile: {spec.agent_profile_path}")
            self.assertEqual(spec.agent_profile_path.parent, GEMINI_AGENTS_DIR)
            fm = _parse_frontmatter(spec.agent_profile_path.read_text(encoding="utf-8"))
            self.assertEqual(fm.get("name"), spec.agy_agent_name)
            self.assertEqual(fm.get("role"), role)
            if spec.read_only:
                self.assertEqual(spec.agy_mode, "plan")

    def test_conservative_budget_defaults_and_validation(self) -> None:
        self.assertEqual(DEFAULT_BUDGET.max_cycles, 1)
        self.assertEqual(DEFAULT_BUDGET.max_stage_transitions, 20)
        self.assertEqual(DEFAULT_BUDGET.max_stage_revisions, 2)
        self.assertEqual(DEFAULT_BUDGET.max_retries_per_task, 2)
        self.assertEqual(DEFAULT_BUDGET.max_wall_time_seconds, 900.0)
        self.assertEqual(DEFAULT_BUDGET.max_agy_calls, 20)
        self.assertEqual(DEFAULT_BUDGET.max_exp_runs, 35)
        self.assertEqual(DEFAULT_BUDGET.max_iterations_per_exp, 5000)

        with self.assertRaises(ValueError):
            ResearchBudgetConfig(max_cycles=0)
        with self.assertRaises(ValueError):
            ResearchBudgetConfig(max_wall_time_seconds=0)

    def test_ensure_directories_in_temp_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            ensure_directories(paths)
            self.assertTrue(paths.data_dir.is_dir())
            self.assertTrue(paths.checkpoints_dir.is_dir())
            self.assertTrue(paths.workspaces_dir.is_dir())
            self.assertTrue(paths.monitor_agents_dir.is_dir())


class TestAgyBridge(unittest.TestCase):
    def test_build_command_and_safety_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = Path(tmp) / "ws_impl"
            ws_dir.mkdir(parents=True)
            log_file = Path(tmp) / "impl.log"

            cmd, cwd = build_agy_command(
                role="implementation",
                prompt="Implement optimizer",
                cwd=ws_dir,
                isolated_workspace_dir=ws_dir,
                json_schema='{"type":"object"}',
                log_file=log_file,
                resume_conversation_id="conv-123",
                timeout_seconds=90,
            )
            self.assertEqual(cwd, ws_dir.resolve())
            self.assertIn("--agent", cmd)
            self.assertIn("implementation_agent", cmd)
            self.assertIn("--output-format", cmd)
            self.assertIn("stream-json", cmd)
            self.assertIn("--json-schema", cmd)
            self.assertIn("--add-dir", cmd)
            self.assertIn(str(ws_dir.resolve()), cmd)
            self.assertIn("--log-file", cmd)
            self.assertIn("--resume", cmd)
            self.assertIn("conv-123", cmd)
            self.assertIn("--print-timeout", cmd)
            self.assertIn("90s", cmd)
            self.assertNotIn("--dangerously-skip-permissions", cmd)

            # Read-only role MUST use --mode plan
            with self.assertRaises(AgySecurityError):
                build_agy_command(role="reviewer", prompt="Review", mode="accept-edits")

            # Forbidden flag and security-flag overrides via extra_args rejected
            for bad_extra in (
                ["--dangerously-skip-permissions"],
                ["--mode", "accept-edits"],
                ["--mode=auto"],
                ["--cwd", "/tmp"],
                ["--sandbox=false"],
                ["--no-sandbox"],
            ):
                with self.assertRaises(AgySecurityError):
                    build_agy_command(
                        role="reviewer",
                        prompt="Audit",
                        extra_args=bad_extra,
                    )

            # Implementation role requires isolated workspace cwd != canonical dirs
            with self.assertRaises(AgySecurityError):
                build_agy_command(role="implementation", prompt="Edit", cwd=ws_dir)

            with self.assertRaises(AgySecurityError):
                build_agy_command(
                    role="implementation",
                    prompt="Edit",
                    cwd=PROJECT_ROOT,
                    isolated_workspace_dir=PROJECT_ROOT,
                )

            with self.assertRaises(AgySecurityError):
                build_agy_command(
                    role="implementation",
                    prompt="Edit",
                    cwd=SPHERE_BASELINE_DIR,
                    isolated_workspace_dir=SPHERE_BASELINE_DIR,
                )

            # Non-positive timeout rejected
            with self.assertRaises(AgySecurityError):
                build_agy_command(role="literature", prompt="Survey", timeout_seconds=0)

    def test_parse_stream_json_events(self) -> None:
        raw = "\n".join(
            [
                json.dumps({"type": "init", "conversation_id": "conv-abc", "tools": ["read_file", "edit_file"]}),
                json.dumps({"type": "assistant", "text": "Working on it"}),
                json.dumps({"type": "result", "result": json.dumps({"status": "ok", "count": 3})}),
            ]
        )
        parsed = parse_stream_json_events(raw)
        self.assertEqual(parsed["conversation_id"], "conv-abc")
        self.assertEqual(parsed["tools_initialized"], ["read_file", "edit_file"])
        self.assertEqual(parsed["structured_output"], {"status": "ok", "count": 3})
        self.assertEqual(parsed["errors"], [])

    def test_probe_agy_distinguishes_backends_honestly(self) -> None:
        # 1. Probe real environment (never fails, honestly reflects sandbox/auth state)
        real_probe = probe_agy()
        self.assertIn(real_probe.recommended_backend, ("agy_cli", "agy_in_session", "local_deterministic"))

        # 2. Fake executable returning success for --version, server status, conversations list
        with tempfile.TemporaryDirectory() as tmp:
            fake_agy = Path(tmp) / "agy"
            fake_agy.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"--version\" ]; then echo '1.6.7'; exit 0; fi\n"
                "if [ \"$1\" = \"server\" ]; then echo 'Status: running'; exit 0; fi\n"
                "if [ \"$1\" = \"conversations\" ]; then echo 'conv-1'; exit 0; fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IEXEC)

            probe_cli = probe_agy(agy_bin=fake_agy, env={})
            self.assertTrue(probe_cli.cli_installed)
            self.assertTrue(probe_cli.cli_usable)
            self.assertEqual(probe_cli.recommended_backend, "agy_cli")

            # 3. Missing CLI + active in-session ConversationService -> agy_in_session
            mock_resp = mock.MagicMock()
            mock_resp.read.return_value = json.dumps(
                {"conversations": [{"id": "c1", "state": {"runState": "IDLE"}}]}
            ).encode("utf-8")
            mock_resp.__enter__.return_value = mock_resp
            with mock.patch("urllib.request.urlopen", return_value=mock_resp):
                probe_sess = probe_agy(
                    agy_bin=Path(tmp) / "nonexistent_agy",
                    env={
                        "ANTIGRAVITY_AGENT": "1",
                        "ANTIGRAVITY_CONVERSATION_ID": "c1",
                        "ANTIGRAVITY_LS_ADDRESS": "localhost:51174",
                        "ANTIGRAVITY_CSRF_TOKEN": "tok",
                    },
                )
                self.assertTrue(probe_sess.service_usable)
                self.assertTrue(probe_sess.in_session)
                self.assertEqual(probe_sess.recommended_backend, "agy_in_session")

                svc = query_conversation_service(
                    env={
                        "ANTIGRAVITY_LS_ADDRESS": "localhost:51174",
                        "ANTIGRAVITY_CSRF_TOKEN": "tok",
                    }
                )
                self.assertTrue(svc["available"])
                self.assertEqual(svc["conversations"][0]["id"], "c1")

            # 4. Neither CLI usable nor service usable -> local_deterministic
            probe_offline = probe_agy(agy_bin=Path(tmp) / "nonexistent_agy", env={})
            self.assertEqual(probe_offline.recommended_backend, "local_deterministic")

    def test_run_agy_prompt_success_and_killpg_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            paths = ResearchPaths.for_testing(tmp_path)
            ws_dir = tmp_path / "isolated_ws"
            ws_dir.mkdir(parents=True)

            # Success wrapper
            ok_agy = tmp_path / "fake_agy_ok.py"
            ok_agy.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "print(json.dumps({'type': 'init', 'conversation_id': 'conv-live-99', 'tools': ['edit_file']}))\n"
                "print(json.dumps({'type': 'result', 'result': json.dumps({'cwd': os.getcwd(), 'ok': True})}))\n",
                encoding="utf-8",
            )
            ok_agy.chmod(ok_agy.stat().st_mode | stat.S_IEXEC)

            paths_ok = ResearchPaths(
                project_root=paths.project_root,
                system_root=paths.system_root,
                data_dir=paths.data_dir,
                monitor_data_dir=paths.monitor_data_dir,
                sphere_baseline_dir=paths.sphere_baseline_dir,
                sphere_extension_dir=paths.sphere_extension_dir,
                gemini_agents_dir=paths.gemini_agents_dir,
                agy_bin=ok_agy,
                venv_python=paths.venv_python,
            )

            res = run_agy_prompt(
                role="implementation",
                prompt="Run test",
                paths=paths_ok,
                cwd=ws_dir,
                isolated_workspace_dir=ws_dir,
                timeout_seconds=10,
            )
            self.assertTrue(res.ok, res.error)
            self.assertEqual(res.conversation_id, "conv-live-99")
            self.assertEqual(Path(res.structured_output["cwd"]).resolve(), ws_dir.resolve())

            # Timeout wrapper verifying os.killpg kills spawned child too
            child_pid_file = tmp_path / "child.pid"
            hang_agy = tmp_path / "fake_agy_hang.py"
            hang_agy.write_text(
                f"#!{sys.executable}\n"
                "import subprocess, time, pathlib\n"
                f"p = subprocess.Popen(['{sys.executable}', '-c', 'import time; time.sleep(60)'])\n"
                f"pathlib.Path('{child_pid_file}').write_text(str(p.pid))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            hang_agy.chmod(hang_agy.stat().st_mode | stat.S_IEXEC)

            paths_hang = ResearchPaths(
                project_root=paths.project_root,
                system_root=paths.system_root,
                data_dir=paths.data_dir,
                monitor_data_dir=paths.monitor_data_dir,
                sphere_baseline_dir=paths.sphere_baseline_dir,
                sphere_extension_dir=paths.sphere_extension_dir,
                gemini_agents_dir=paths.gemini_agents_dir,
                agy_bin=hang_agy,
                venv_python=paths.venv_python,
            )

            # Real process-group kill test (no mock): timeout_seconds=1 -> kills process group after 6s
            res_to = run_agy_prompt(
                role="literature",
                prompt="Hang",
                paths=paths_hang,
                timeout_seconds=1,
            )
            self.assertFalse(res_to.ok)
            self.assertTrue(res_to.timed_out)
            if child_pid_file.exists():
                child_pid = int(child_pid_file.read_text().strip())
                time.sleep(0.1)
                import psutil
                self.assertFalse(psutil.pid_exists(child_pid))


class TestTaskQueue(unittest.TestCase):
    def test_dependency_enforcement_revisions_and_orphan_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            q_path = Path(tmp) / "task_queue.json"
            queue = TaskQueue(queue_path=q_path)

            t1 = TaskRecord(
                task_id="S1_PI_PLAN",
                cycle_id="cycle_001",
                role="pi",
                stage="S1_PI_PLAN",
                title="Plan cycle",
                priority=200,
            )
            t2 = TaskRecord(
                task_id="S2_LITERATURE",
                cycle_id="cycle_001",
                role="literature",
                stage="S2_LITERATURE",
                title="Survey literature",
                dependencies=["S1_PI_PLAN"],
                priority=100,
            )
            queue.enqueue_many([t1, t2])

            with self.assertRaises(DependencyNotSatisfiedError):
                queue.start_task("S2_LITERATURE")

            claimed = queue.claim_next_task(cycle_id="cycle_001", dispatch_backend="local_deterministic")
            self.assertIsNotNone(claimed)
            self.assertEqual(claimed.task_id, "S1_PI_PLAN")
            self.assertEqual(claimed.status, "running")
            self.assertEqual(claimed.worker_pid, os.getpid())

            # While S1 is running, S2 cannot be claimed
            self.assertIsNone(queue.claim_next_task(cycle_id="cycle_001"))

            queue.complete_task("S1_PI_PLAN", artifacts_out=["plan.json"], agy_conversation_id="conv-1")
            reloaded = TaskQueue(queue_path=q_path).get_task("S1_PI_PLAN")
            self.assertEqual(reloaded.status, "completed")
            self.assertIsNone(reloaded.worker_pid)
            self.assertEqual(reloaded.agy_conversation_id, "conv-1")

            # Revisioned append preserves completed S2 after completing S2
            claimed2 = queue.claim_next_task(cycle_id="cycle_001")
            self.assertEqual(claimed2.task_id, "S2_LITERATURE")
            queue.complete_task("S2_LITERATURE")

            rev1 = queue.append_revision_task("S2_LITERATURE", description="Expand survey")
            self.assertEqual(rev1.task_id, "S2_LITERATURE_rev1")
            rev2 = queue.append_revision_task("S2_LITERATURE_rev1", description="Expand again")
            self.assertEqual(rev2.task_id, "S2_LITERATURE_rev2")
            self.assertEqual(queue.get_task("S2_LITERATURE").status, "completed")

            # Orphan dead-PID recovery
            dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
            dead_proc.wait()
            dead_pid = dead_proc.pid

            t_orphan = TaskRecord(
                task_id="S4_IMPLEMENTATION",
                cycle_id="cycle_001",
                role="implementation",
                stage="S4_IMPLEMENTATION",
                title="Implement",
                max_retries=2,
            )
            t_alive = TaskRecord(
                task_id="S5_EXPERIMENT",
                cycle_id="cycle_001",
                role="experiment",
                stage="S5_EXPERIMENT",
                title="Experiment",
            )
            queue.enqueue_many([t_orphan, t_alive])
            queue.start_task("S4_IMPLEMENTATION", worker_pid=dead_pid)
            queue.start_task("S5_EXPERIMENT", worker_pid=os.getpid())

            recovered = queue.recover_orphaned_tasks(cycle_id="cycle_001")
            self.assertEqual([t.task_id for t in recovered], ["S4_IMPLEMENTATION"])
            orphan_after = queue.get_task("S4_IMPLEMENTATION")
            self.assertEqual(orphan_after.status, "retry_scheduled")
            self.assertEqual(orphan_after.attempt, 1)
            self.assertIsNone(orphan_after.worker_pid)
            self.assertEqual(queue.get_task("S5_EXPERIMENT").status, "running")

            # Exhausting retries leads to blocked_human
            queue.schedule_retry_or_fail("S4_IMPLEMENTATION", "err1")  # attempt=2 -> retry_scheduled
            exhausted = queue.schedule_retry_or_fail("S4_IMPLEMENTATION", "err2")  # attempt=3 > max_retries(2)
            self.assertEqual(exhausted.status, "blocked_human")

    def test_concurrent_claims_are_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = TaskQueue(queue_path=Path(tmp) / "task_queue.json")
            tasks = [
                TaskRecord(
                    task_id=f"T_{i:02d}",
                    cycle_id="cycle_conc",
                    role="experiment",
                    stage="S5",
                    title=f"Run {i}",
                )
                for i in range(20)
            ]
            queue.enqueue_many(tasks)

            def worker(_idx: int) -> list[str]:
                claimed_ids: list[str] = []
                while True:
                    t = queue.claim_next_task(cycle_id="cycle_conc")
                    if t is None:
                        break
                    claimed_ids.append(t.task_id)
                return claimed_ids

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(worker, range(6)))

            all_claimed = [tid for sub in results for tid in sub]
            self.assertEqual(len(all_claimed), 20)
            self.assertEqual(len(set(all_claimed)), 20)


class TestMessaging(unittest.TestCase):
    def test_append_and_filter_messages_and_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bus = MessageBus(messages_path=Path(tmp) / "messages.jsonl")
            bus.publish(
                cycle_id="cycle_1",
                from_role="pi",
                to_role="literature",
                msg_type="task_handoff",
                task_id="S2",
                agy_conversation_id="conv-pi",
                summary="Begin survey",
                artifact_refs=["plan.json"],
            )
            bus.publish(
                cycle_id="cycle_1",
                from_role="reviewer",
                to_role="pi",
                msg_type="review_verdict",
                task_id="S7",
                summary="Approved",
            )

            self.assertEqual(len(bus.list_messages(cycle_id="cycle_1")), 2)
            self.assertEqual(len(bus.list_messages(to_role="literature")), 1)
            self.assertEqual(len(bus.list_messages(msg_type="review_verdict")), 1)

            with self.assertRaises(ValueError):
                bus.publish(
                    cycle_id="cycle_1",
                    from_role="pi",
                    to_role="reviewer",
                    msg_type="invalid_type",
                    task_id="S7",
                    summary="Bad",
                )

            def spam(idx: int) -> None:
                bus.publish(
                    cycle_id="cycle_conc",
                    from_role="experiment",
                    to_role="analysis",
                    msg_type="artifact_published",
                    task_id=f"T_{idx}",
                    summary=f"Done {idx}",
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(spam, range(30)))

            self.assertEqual(len(bus.list_messages(cycle_id="cycle_conc")), 30)


class TestWorkspaceIsolation(unittest.TestCase):
    def _init_sample_dir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "keep.py").write_text("VALUE = 1\n", encoding="utf-8")
        (path / "to_modify.py").write_text("def f():\n    return 10\n", encoding="utf-8")
        (path / "to_delete.py").write_text("OLD = True\n", encoding="utf-8")

    def test_snapshot_diff_gate_promote_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target_dir = tmp_path / "canonical_target"
            self._init_sample_dir(target_dir)
            mgr = WorkspaceManager(workspaces_dir=tmp_path / "workspaces")
            archive_dir = tmp_path / "archive"

            handle = mgr.create_workspace("ws_1", "implementation", target_dir, backend="isolated_snapshot")
            ws_dir = Path(handle.workspace_dir)
            (ws_dir / "added.py").write_text("NEW = 42\n", encoding="utf-8")
            (ws_dir / "to_modify.py").write_text("def f():\n    return 99\n", encoding="utf-8")
            (ws_dir / "to_delete.py").unlink()

            diff = mgr.compute_diff("ws_1")
            self.assertEqual(diff.added, ["added.py"])
            self.assertEqual(diff.modified, ["to_modify.py"])
            self.assertEqual(diff.deleted, ["to_delete.py"])
            self.assertFalse(diff.has_conflicts)

            # Unapproved promotion MUST fail
            with self.assertRaises(ConflictError):
                mgr.promote_workspace("ws_1", target_dir, gate_approved=False)

            res = mgr.promote_workspace("ws_1", target_dir, gate_approved=True, archive_dir=archive_dir)
            self.assertTrue((target_dir / "added.py").exists())
            self.assertIn("return 99", (target_dir / "to_modify.py").read_text(encoding="utf-8"))
            self.assertFalse((target_dir / "to_delete.py").exists())
            self.assertTrue(Path(res.patch_diff_path).exists())
            self.assertTrue((archive_dir / "ws_1_patch.diff").exists())

            mgr.cleanup_workspace("ws_1")
            self.assertFalse(ws_dir.exists())
            self.assertTrue(Path(res.patch_diff_path).exists())

    def test_conflict_detection_on_added_modified_and_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mgr = WorkspaceManager(workspaces_dir=tmp_path / "workspaces")

            # 1. Conflict on added file
            t_add = tmp_path / "target_add"
            self._init_sample_dir(t_add)
            ws_add = mgr.create_workspace("ws_add", "implementation", t_add)
            (Path(ws_add.workspace_dir) / "new_file.py").write_text("A = 1\n", encoding="utf-8")
            (t_add / "new_file.py").write_text("A = 2\n", encoding="utf-8")
            with self.assertRaises(ConflictError):
                mgr.promote_workspace("ws_add", t_add, gate_approved=True)

            # 2. Conflict on modified file
            t_mod = tmp_path / "target_mod"
            self._init_sample_dir(t_mod)
            ws_mod = mgr.create_workspace("ws_mod", "implementation", t_mod)
            (Path(ws_mod.workspace_dir) / "to_modify.py").write_text("def f():\n    return 2\n", encoding="utf-8")
            (t_mod / "to_modify.py").write_text("def f():\n    return 3\n", encoding="utf-8")
            with self.assertRaises(ConflictError):
                mgr.promote_workspace("ws_mod", t_mod, gate_approved=True)

            # 3. Conflict on deleted file (modified concurrently in target)
            t_del = tmp_path / "target_del"
            self._init_sample_dir(t_del)
            ws_del = mgr.create_workspace("ws_del", "implementation", t_del)
            (Path(ws_del.workspace_dir) / "to_delete.py").unlink()
            (t_del / "to_delete.py").write_text("OLD = False\n", encoding="utf-8")
            with self.assertRaises(ConflictError):
                mgr.promote_workspace("ws_del", t_del, gate_approved=True)

            # 4. Concurrent promotion race between two workspaces
            t_race = tmp_path / "target_race"
            self._init_sample_dir(t_race)
            ws_a = mgr.create_workspace("ws_a", "implementation", t_race)
            ws_b = mgr.create_workspace("ws_b", "implementation", t_race)
            (Path(ws_a.workspace_dir) / "to_modify.py").write_text("def f():\n    return 100\n", encoding="utf-8")
            (Path(ws_b.workspace_dir) / "to_modify.py").write_text("def f():\n    return 200\n", encoding="utf-8")

            mgr.promote_workspace("ws_a", t_race, gate_approved=True)
            with self.assertRaises(ConflictError):
                mgr.promote_workspace("ws_b", t_race, gate_approved=True)

    @unittest.skipUnless(shutil.which("git"), "git not available")
    def test_git_worktree_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            pkg = repo / "pkg"
            pkg.mkdir(parents=True)
            (pkg / "mod.py").write_text("X = 1\n", encoding="utf-8")

            subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

            mgr = WorkspaceManager(workspaces_dir=tmp_path / "workspaces")
            handle = mgr.create_workspace("ws_git", "implementation", pkg, backend="auto")
            self.assertEqual(handle.backend, "git_worktree")
            (Path(handle.workspace_dir) / "mod.py").write_text("X = 2\n", encoding="utf-8")

            res = mgr.promote_workspace("ws_git", pkg, gate_approved=True)
            self.assertEqual(res.modified, ["mod.py"])
            self.assertEqual((pkg / "mod.py").read_text(encoding="utf-8"), "X = 2\n")
            mgr.cleanup_workspace("ws_git")
            self.assertFalse(Path(handle.workspace_dir).exists())


class TestSphereExtensionScaffold(unittest.TestCase):
    def test_baseline_optimizers_and_placeholder(self) -> None:
        import numpy as np

        self.assertAlmostEqual(evaluate_problem("Sphere", np.array([1.0, 2.0, 0.0])), 5.0)
        self.assertAlmostEqual(evaluate_problem("Rastrigin", np.zeros(5)), 0.0)

        # BaseOptimizer abstract interface raises NotImplementedError
        with self.assertRaises(NotImplementedError):
            BaseOptimizer(problem="Sphere", dimension=5, max_iterations=10, seed=42).run()

        rs1 = create_optimizer("RandomSearch", problem="Sphere", dimension=5, max_iterations=100, seed=42).run()
        rs2 = create_optimizer("RandomSearch", problem="Sphere", dimension=5, max_iterations=100, seed=42).run()
        self.assertEqual(rs1.best_loss, rs2.best_loss)
        self.assertEqual(len(rs1.steps), 100)

        hc = create_optimizer("GaussianHillClimb_LinearDecay", problem="Sphere", dimension=5, max_iterations=100, seed=42).run()
        fs = create_optimizer("GaussianHillClimb_FixedSigma", problem="Sphere", dimension=5, max_iterations=100, seed=42).run()
        self.assertLess(hc.best_loss, rs1.best_loss)
        self.assertEqual(len(fs.steps), 100)

        for res in (rs1, hc, fs):
            self.assertEqual(len(res.best_solution), 5)
            self.assertTrue(all(-5.12 <= v <= 5.12 for v in res.best_solution))

        # OnePlusOneES_1FifthRestart may be either a pre-Gate-2 placeholder or promoted implementation
        try:
            es1 = create_optimizer("OnePlusOneES_1FifthRestart", problem="Sphere", dimension=5, max_iterations=100, seed=42).run()
            es2 = create_optimizer("OnePlusOneES_1FifthRestart", problem="Sphere", dimension=5, max_iterations=100, seed=42).run()
            self.assertEqual(es1.best_loss, es2.best_loss)
            self.assertEqual(len(es1.steps), 100)
            self.assertEqual(len(es1.best_solution), 5)
            self.assertTrue(all(-5.12 <= v <= 5.12 for v in es1.best_solution))
            self.assertLess(es1.best_loss, rs1.best_loss)
        except NotImplementedError:
            pass


if __name__ == "__main__":
    unittest.main()
