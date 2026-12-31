"""End-to-end smoke test for the AI Research Monitor backend and Streamlit UI."""

from __future__ import annotations

from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
MONITOR_ROOT = REPO_ROOT / "research_monitor"
if str(MONITOR_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITOR_ROOT))

from monitor.agent_registry import list_agents, save_agent_state
from monitor.antigravity_client import get_antigravity_status
from monitor.code_tracker import get_code_changes
from monitor.experiment_store import list_experiments, load_experiment_history, read_log_tail
from monitor.process_controller import (
    archive_log_snapshot,
    pause_experiment,
    resume_experiment_process,
    start_experiment,
    stop_experiment_process,
)
from monitor.research_notes import append_research_round, list_research_rounds
from monitor.resource_monitor import get_system_resources, list_research_processes
from monitor.tmux_client import list_tmux_targets


def find_exp(exp_id: str) -> dict:
    for item in list_experiments():
        if item["experiment_id"] == exp_id:
            return item
    raise AssertionError(f"Experiment {exp_id} not found")


def main() -> None:
    print("1. Testing system resources & process monitoring...")
    sys_res = get_system_resources()
    assert sys_res["memory_total_gb"] > 0 and sys_res["cpu_count_logical"] >= 1
    procs = list_research_processes()
    assert isinstance(procs, list)
    print(f"   CPU={sys_res['cpu_percent']}%, RAM={sys_res['memory_percent']}%, procs={len(procs)}")

    print("2. Testing Antigravity CLI, tmux & code change tracker...")
    agy = get_antigravity_status()
    tmux = list_tmux_targets()
    code = get_code_changes()
    assert code["total_tracked_files"] > 0
    print(
        f"   agy_cli={agy['cli_installed']}, agy_service={agy['service']['available']}, "
        f"tmux_installed={tmux['installed']}, tracked_files={code['total_tracked_files']}"
    )

    print("3. Testing experiment lifecycle: start -> pause -> resume -> stop -> checkpoint resume -> complete...")
    res = start_experiment(
        problem="Sphere",
        algorithm="GaussianHillClimb",
        dimension=5,
        max_iterations=200,
        seed=42,
        step_delay=0.015,
        checkpoint_interval=50,
        agent_id="agent_opt_01",
    )
    assert res["ok"], res
    exp_id = res["experiment_id"]
    pid = res["pid"]
    time.sleep(0.9)

    exp = find_exp(exp_id)
    assert exp["status"] == "running", f"Expected running, got {exp['status']}"
    assert exp["current_iteration"] > 0, "Expected progress > 0"
    print(f"   Running ok: iter={exp['current_iteration']}, best_loss={exp['best_loss']}")

    p_res = pause_experiment(exp["exp_dir"], pid)
    assert p_res["ok"], p_res
    time.sleep(0.2)
    exp_paused = find_exp(exp_id)
    assert exp_paused["status"] == "paused", f"Expected paused, got {exp_paused['status']}"
    iter_at_pause = exp_paused["current_iteration"]
    time.sleep(0.3)
    assert find_exp(exp_id)["current_iteration"] == iter_at_pause, "Process should not advance while paused"
    print(f"   Paused ok at iter={iter_at_pause}")

    r_res = resume_experiment_process(exp["exp_dir"], pid)
    assert r_res["ok"], r_res
    time.sleep(0.4)
    exp_resumed = find_exp(exp_id)
    assert exp_resumed["status"] == "running" and exp_resumed["current_iteration"] > iter_at_pause
    print(f"   Resumed ok: iter={exp_resumed['current_iteration']}")

    s_res = stop_experiment_process(exp["exp_dir"], pid, force=False)
    assert s_res["ok"], s_res
    time.sleep(0.2)
    exp_stopped = find_exp(exp_id)
    assert exp_stopped["status"] == "stopped", f"Expected stopped, got {exp_stopped['status']}"
    assert exp_stopped["has_checkpoint"] and exp_stopped["can_resume"], "Expected resumable checkpoint"
    ckpt_iter = exp_stopped["checkpoint_iteration"]
    print(f"   Stopped ok with checkpoint at iter={ckpt_iter}")

    c_res = start_experiment(resume_experiment_id=exp_id)
    assert c_res["ok"], c_res
    deadline = time.time() + 15.0
    while time.time() < deadline:
        exp_now = find_exp(exp_id)
        if exp_now["status"] == "completed":
            break
        time.sleep(0.25)
    exp_done = find_exp(exp_id)
    assert exp_done["status"] == "completed", f"Expected completed, got {exp_done['status']}"
    assert exp_done["current_iteration"] == 200
    print(f"   Checkpoint resumed & completed ok: best_loss={exp_done['best_loss']:.6f}")

    print("4. Testing history curves, multi-experiment discovery, logs, archive & research notes...")
    all_exps = list_experiments()
    assert len(all_exps) >= 1, f"Expected >=1 managed experiment, got {len(all_exps)}"
    for item in all_exps[:2]:
        df = load_experiment_history(item)
        assert not df.empty and "best_loss" in df.columns
    log_tail = read_log_tail(exp_done["log_path"])
    assert log_tail["exists"] and log_tail["total_lines"] > 5
    arch = archive_log_snapshot(exp_id, log_tail["content"])
    assert arch.exists()

    if not list_research_rounds():
        append_research_round(
            hypothesis="On 5D Sphere, adaptive GaussianHillClimb converges faster than uniform RandomSearch under matched seeds.",
            algorithm_changes="Implemented linear-decay GaussianHillClimb with periodic checkpointing in demo_experiment_runner.py.",
            experiment_results=f"Completed {exp_id} (200 steps, Best Loss={exp_done['best_loss']:.6f}).",
            conclusion="Local neighborhood search accelerates unimodal Sphere convergence; next verify multimodal Rastrigin.",
            linked_experiment=exp_id,
            status="verified",
        )
    assert len(list_research_rounds()) >= 1
    assert len(list_agents()) >= 1
    print(f"   Experiments={len(all_exps)}, agents={len(list_agents())}, research_rounds={len(list_research_rounds())}")

    print("5. Testing Streamlit AppTest headless render...")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(MONITOR_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit AppTest raised exceptions: {at.exception}"
    print("   Streamlit AppTest rendered cleanly with 0 exceptions!")
    print("ALL_TESTS_PASSED")


if __name__ == "__main__":
    main()
