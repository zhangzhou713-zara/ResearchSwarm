"""Unit and integration tests for hybrid SQLite scheduler, file locks, v1.6.7 agy parser, and skills."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

SYSTEM_PARENT = Path(__file__).resolve().parent.parent
if str(SYSTEM_PARENT) not in sys.path:
    sys.path.insert(0, str(SYSTEM_PARENT))
MONITOR_ROOT = SYSTEM_PARENT / "research_monitor"
if str(MONITOR_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITOR_ROOT))

from research_system.agy_bridge import parse_stream_json_events
from research_system.config import ResearchPaths
from research_system.state_store import HybridStateStore
from research_system.tmux_manager import TmuxWorkerManager
from monitor.research_system_bridge import load_hybrid_orchestrator_state


class TestHybridStateStoreAndGuards(unittest.TestCase):
    def test_dag_parallel_claim_file_locks_retry_and_orphan_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            store = HybridStateStore(paths=paths)

            mission = store.create_mission(
                natural_language="Compare Sphere optimizers in parallel",
                mission_id="m_test_01",
                max_workers=2,
                max_model_calls=20,
            )
            self.assertEqual(mission["status"], "running")

            shared_file = str(Path(tmp) / "shared_target.py")
            other_file = str(Path(tmp) / "other_target.py")

            store.add_tasks(
                [
                    {
                        "task_id": "T1",
                        "mission_id": "m_test_01",
                        "role": "literature",
                        "skill": "research-literature",
                        "title": "Root 1",
                        "prompt": "Survey",
                        "dependencies": [],
                        "target_files": [shared_file],
                        "priority": 300,
                    },
                    {
                        "task_id": "T2_CONFLICT",
                        "mission_id": "m_test_01",
                        "role": "theory",
                        "skill": "research-math-derivation",
                        "title": "Root 2 colliding file",
                        "prompt": "Collide",
                        "dependencies": [],
                        "target_files": [shared_file],
                        "priority": 250,
                    },
                    {
                        "task_id": "T3_PARALLEL",
                        "mission_id": "m_test_01",
                        "role": "analysis",
                        "skill": "research-statistical-analysis",
                        "title": "Root 3 disjoint file",
                        "prompt": "Analyze",
                        "dependencies": [],
                        "target_files": [other_file],
                        "priority": 200,
                    },
                    {
                        "task_id": "T4_SYNTH",
                        "mission_id": "m_test_01",
                        "role": "reviewer",
                        "skill": "research-independent-review",
                        "title": "Synthesis",
                        "prompt": "Synthesize",
                        "dependencies": ["T1", "T2_CONFLICT", "T3_PARALLEL"],
                        "target_files": [],
                        "priority": 100,
                    },
                ]
            )

            store.upsert_worker(worker_id="w1", name="Worker 1", role_affinity="literature", status="idle")
            store.upsert_worker(worker_id="w2", name="Worker 2", role_affinity="analysis", status="idle")

            # Worker 1 claims T1 and locks shared_file
            c1 = store.claim_next_ready_task(worker_id="w1", role_affinity="literature", worker_pid=999991)
            self.assertIsNotNone(c1)
            self.assertEqual(c1["task_id"], "T1")

            # Worker 2 MUST skip T2_CONFLICT (same file locked!) and claim T3_PARALLEL instead
            c2 = store.claim_next_ready_task(worker_id="w2", role_affinity="analysis", worker_pid=999992)
            self.assertIsNotNone(c2)
            self.assertEqual(c2["task_id"], "T3_PARALLEL")
            self.assertEqual(len(store.list_file_locks()), 2)

            # T4_SYNTH cannot be claimed until dependencies finish; T2_CONFLICT still locked
            self.assertIsNone(store.claim_next_ready_task(worker_id="w2", role_affinity="general"))

            # Orphan recovery detects dead PIDs (999991, 999992), releases locks, schedules retry
            recovered = store.recover_orphaned_tasks("m_test_01")
            self.assertEqual(len(recovered), 2)
            self.assertEqual(len(store.list_file_locks()), 0)

            # Complete T1, T2_CONFLICT, T3_PARALLEL -> T4_SYNTH becomes claimable and completes mission
            for tid, wid in [("T1", "w1"), ("T2_CONFLICT", "w2"), ("T3_PARALLEL", "w1")]:
                claimed = store.claim_next_ready_task(worker_id=wid, role_affinity="general")
                self.assertIsNotNone(claimed)
                store.complete_task(
                    claimed["task_id"],
                    worker_id=wid,
                    agy_conversation_id=f"conv_{claimed['task_id']}",
                    num_turns=2,
                    input_tokens=100,
                    output_tokens=50,
                    total_tokens=150,
                )

            c_synth = store.claim_next_ready_task(worker_id="w2", role_affinity="reviewer")
            self.assertIsNotNone(c_synth)
            self.assertEqual(c_synth["task_id"], "T4_SYNTH")
            store.complete_task(
                "T4_SYNTH",
                worker_id="w2",
                agy_conversation_id="conv_T4",
                num_turns=1,
                total_tokens=80,
            )

            done_m = store.get_mission("m_test_01")
            self.assertEqual(done_m["status"], "completed")
            self.assertEqual(done_m["agy_invocations"], 4)
            self.assertEqual(done_m["model_turns"], 7)
            self.assertEqual(done_m["total_tokens"], 530)

            # Monitor bridge reads SQLite snapshot cleanly
            snap = load_hybrid_orchestrator_state(db_path=store.db_path)
            self.assertTrue(snap["active"])
            self.assertEqual(len(snap["missions"]), 1)
            self.assertEqual(len(snap["tasks"]), 4)
            self.assertEqual(len(snap["workers"]), 2)

    def test_approval_pause_resume_cancel_and_model_call_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = ResearchPaths.for_testing(Path(tmp))
            store = HybridStateStore(paths=paths)

            m = store.create_mission(
                natural_language="Require approval test",
                mission_id="m_appr",
                require_approval=True,
                max_model_calls=2,
            )
            self.assertEqual(m["status"], "pending_approval")
            self.assertEqual(len(store.list_approvals(status="pending")), 1)
            store.add_tasks(
                [
                    {
                        "task_id": "A1",
                        "mission_id": "m_appr",
                        "role": "literature",
                        "title": "A1",
                        "prompt": "P1",
                    },
                    {
                        "task_id": "A2",
                        "mission_id": "m_appr",
                        "role": "analysis",
                        "title": "A2",
                        "prompt": "P2",
                    },
                ]
            )
            # Cannot claim while pending approval
            self.assertIsNone(store.claim_next_ready_task(worker_id="w1"))

            # Approve -> now claimable
            store.resolve_approval("m_appr", approved=True, note="Looks good")
            # Pause -> blocked again
            store.update_mission("m_appr", status="paused")
            self.assertIsNone(store.claim_next_ready_task(worker_id="w1"))
            # Resume -> claimable
            store.update_mission("m_appr", status="running")
            c1 = store.claim_next_ready_task(worker_id="w1")
            self.assertEqual(c1["task_id"], "A1")
            # Consume 2 model turns == max_model_calls -> next claim trips budget breaker
            store.complete_task("A1", worker_id="w1", num_turns=2)
            self.assertIsNone(store.claim_next_ready_task(worker_id="w1"))
            m_after = store.get_mission("m_appr")
            self.assertEqual(m_after["status"], "failed")
            self.assertIn("Budget exceeded", m_after["error"])

    def test_v167_stream_json_parser(self) -> None:
        raw = "\n".join(
            [
                json.dumps(
                    {
                        "event": "init",
                        "conversation_id": "conv-v167-xyz",
                        "init": {
                            "model": "gemini-helium-low",
                            "tools": ["read_file", "invoke_subagent", "send_message"],
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "step_update",
                        "step_update": {
                            "conversation_id": "conv-v167-xyz",
                            "step_type": "agent_response",
                            "state": "DONE",
                            "text_delta": "Verified.",
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": "conv-v167-xyz",
                            "status": "SUCCESS",
                            "response": "Verified.",
                            "num_turns": 2,
                            "structured_output": {"ready": True, "agent": "worker_1"},
                            "usage": {
                                "input_tokens": 1200,
                                "output_tokens": 100,
                                "thinking_tokens": 50,
                                "cache_read_tokens": 400,
                                "total_tokens": 1300,
                            },
                        },
                    }
                ),
            ]
        )
        parsed = parse_stream_json_events(raw)
        self.assertEqual(parsed["conversation_id"], "conv-v167-xyz")
        self.assertEqual(parsed["model"], "gemini-helium-low")
        self.assertIn("invoke_subagent", parsed["tools_initialized"])
        self.assertEqual(parsed["structured_output"], {"ready": True, "agent": "worker_1"})
        self.assertEqual(parsed["num_turns"], 2)
        self.assertEqual(parsed["usage"]["total_tokens"], 1300)
        self.assertEqual(parsed["errors"], [])

    def test_reusable_scientific_skills_present_with_frontmatter(self) -> None:
        skills_root = SYSTEM_PARENT / ".agents" / "skills"
        expected = [
            "research-literature",
            "research-math-derivation",
            "research-algorithm-design",
            "research-code-implementation",
            "research-experiment-validation",
            "research-statistical-analysis",
            "research-independent-review",
            "research-orchestration",
        ]
        for name in expected:
            skill_md = skills_root / name / "SKILL.md"
            self.assertTrue(skill_md.is_file(), f"Missing skill file: {skill_md}")
            text = skill_md.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---\n"), f"Missing YAML frontmatter in {skill_md}")
            self.assertIn(f"name: {name}", text)
            self.assertIn("description:", text)


if __name__ == "__main__":
    unittest.main()
