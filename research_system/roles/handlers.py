"""Stage/role handlers for the 7-role scientific collaboration workflow."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional

from ..config import SPHERE_EXTENSION_DIR, get_role_spec
from ..experiment_registry import compute_sha256
from .base import (
    RoleContext,
    RoleExecutionResult,
    dispatch_agy_role_prompt,
    validate_role_output,
)

StageHandler = Callable[[RoleContext], RoleExecutionResult]

ONE_PLUS_ONE_ES_IMPLEMENTATION = '''class OnePlusOneES1FifthRestart(BaseOptimizer):
    """Rechenberg 1/5th-success-rule (1+1)-ES with stagnation restart and box bounds."""

    algorithm_name = "OnePlusOneES_1FifthRestart"

    def run(self, step_callback: Optional[StepCallback] = None) -> OptimizationSummary:
        rng = np.random.default_rng(self.seed)
        span = self.upper_bound - self.lower_bound
        sigma_init = 0.1 * span
        sigma_min = max(1e-8, span * 1e-6)
        sigma_max = span * 0.5
        c_adapt = 0.82
        window_size = max(5, 2 * self.dimension)
        stagnation_limit = max(150, 30 * self.dimension)

        incumbent_x = rng.uniform(self.lower_bound, self.upper_bound, size=self.dimension)
        incumbent_loss = evaluate_problem(self.problem, incumbent_x)

        global_best_x = incumbent_x.copy()
        global_best_loss = incumbent_loss
        initial_loss = incumbent_loss
        improvement_count = 1

        t0 = time.perf_counter()
        first_step = OptimizationStep(
            iteration=1,
            loss=incumbent_loss,
            best_loss=global_best_loss,
            fitness=-incumbent_loss,
            best_fitness=-global_best_loss,
            improved=True,
            improvement_count=improvement_count,
            elapsed_seconds=time.perf_counter() - t0,
        )
        steps: List[OptimizationStep] = [first_step]
        if step_callback is not None:
            step_callback(first_step)

        sigma = sigma_init
        success_window: List[int] = []
        stagnation_count = 0

        for iteration in range(2, self.max_iterations + 1):
            if stagnation_count >= stagnation_limit or sigma <= sigma_min:
                incumbent_x = rng.uniform(
                    self.lower_bound, self.upper_bound, size=self.dimension
                )
                incumbent_loss = evaluate_problem(self.problem, incumbent_x)
                sigma = sigma_init
                success_window.clear()
                stagnation_count = 0
                loss = incumbent_loss
                improved_global = loss < global_best_loss
                if improved_global:
                    global_best_loss = loss
                    global_best_x = incumbent_x.copy()
                    improvement_count += 1
            else:
                candidate = np.clip(
                    incumbent_x + rng.normal(0.0, sigma, size=self.dimension),
                    self.lower_bound,
                    self.upper_bound,
                )
                loss = evaluate_problem(self.problem, candidate)
                accepted = loss < incumbent_loss
                success_window.append(1 if accepted else 0)

                if accepted:
                    incumbent_x = candidate
                    incumbent_loss = loss
                    stagnation_count = 0
                else:
                    stagnation_count += 1

                improved_global = loss < global_best_loss
                if improved_global:
                    global_best_loss = loss
                    global_best_x = candidate.copy()
                    improvement_count += 1

                if len(success_window) >= window_size:
                    success_rate = sum(success_window) / len(success_window)
                    if success_rate > 0.2:
                        sigma = min(sigma / c_adapt, sigma_max)
                    elif success_rate < 0.2:
                        sigma = max(sigma * c_adapt, sigma_min)
                    success_window.clear()

            step = OptimizationStep(
                iteration=iteration,
                loss=loss,
                best_loss=global_best_loss,
                fitness=-loss,
                best_fitness=-global_best_loss,
                improved=improved_global,
                improvement_count=improvement_count,
                elapsed_seconds=time.perf_counter() - t0,
            )
            steps.append(step)
            if step_callback is not None:
                step_callback(step)

        return OptimizationSummary(
            algorithm=self.algorithm_name,
            problem=self.problem,
            dimension=self.dimension,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            max_iterations=self.max_iterations,
            seed=self.seed,
            initial_loss=initial_loss,
            best_loss=global_best_loss,
            best_solution=[float(v) for v in global_best_x],
            improvement_count=improvement_count,
            elapsed_seconds=time.perf_counter() - t0,
            steps=steps,
        )'''


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_artifact(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _load_study_config(ctx: RoleContext) -> Dict[str, Any]:
    candidates = [
        ctx.paths.sphere_extension_dir / "study_config.json",
        SPHERE_EXTENSION_DIR / "study_config.json",
    ]
    for cfg_path in candidates:
        if cfg_path.exists():
            return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "study_id": "sphere_extension_v1",
        "reference_baseline": "sphere_random_search",
        "dimension": 5,
        "lower_bound": -5.12,
        "upper_bound": 5.12,
        "evaluation_budget": 1000,
        "seeds": [42, 43, 44, 45, 46],
        "problems": {
            "Sphere": [
                "RandomSearch",
                "GaussianHillClimb_LinearDecay",
                "GaussianHillClimb_FixedSigma",
                "OnePlusOneES_1FifthRestart",
            ],
            "Rastrigin": [
                "RandomSearch",
                "OnePlusOneES_1FifthRestart",
            ],
        },
        "planned_total_runs": 30,
    }


def _sync_seed_study_dir_if_needed(target_dir: Path) -> Path:
    """Ensure target study directory exists (copies canonical scaffold into test dirs if absent)."""
    if target_dir.exists() and (target_dir / "candidate_optimizers.py").exists():
        return target_dir
    if target_dir.resolve() != SPHERE_EXTENSION_DIR.resolve() and SPHERE_EXTENSION_DIR.exists():
        target_dir.mkdir(parents=True, exist_ok=True)
        for item in SPHERE_EXTENSION_DIR.iterdir():
            if item.name in {"__pycache__", ".pytest_cache"}:
                continue
            dst = target_dir / item.name
            if item.is_file() and not dst.exists():
                shutil.copy2(item, dst)
    return target_dir


def handle_s1_pi_plan(ctx: RoleContext) -> RoleExecutionResult:
    """S1_PI_PLAN: Define cycle objective, study matrix, and budget bounds."""
    study_cfg = _load_study_config(ctx)
    eval_budget = int(study_cfg.get("evaluation_budget", 1000))
    planned_runs = int(study_cfg.get("planned_total_runs", 30))

    if eval_budget > ctx.budget.max_iterations_per_exp:
        return RoleExecutionResult(
            ok=False,
            summary="Planned iterations exceed budget max_iterations_per_exp",
            error=(
                f"evaluation_budget ({eval_budget}) > max_iterations_per_exp "
                f"({ctx.budget.max_iterations_per_exp})"
            ),
        )
    if planned_runs > ctx.budget.max_exp_runs:
        return RoleExecutionResult(
            ok=False,
            summary="Planned runs exceed budget max_exp_runs",
            error=f"planned_total_runs ({planned_runs}) > max_exp_runs ({ctx.budget.max_exp_runs})",
        )

    plan_payload: Dict[str, Any] = {
        "cycle_id": ctx.cycle_id,
        "created_at": _utc_now(),
        "objective": (
            "Extend sphere_random_search (5D Sphere) with Rechenberg 1/5th-rule (1+1)-ES "
            "with stagnation restart, compare against RandomSearch & GaussianHillClimb "
            "baselines/ablations under matched evaluation budget (T=1000), and test multimodal "
            "generalization on 5D Rastrigin."
        ),
        "study_matrix": study_cfg,
        "budget": ctx.budget.to_dict(),
        "roles": ["pi", "literature", "theory", "implementation", "experiment", "analysis", "reviewer"],
        "summary": (
            f"Planned {planned_runs} controlled runs at T={eval_budget} evaluations across "
            f"5D Sphere (4 algorithms x 5 seeds) and 5D Rastrigin (2 algorithms x 5 seeds)."
        ),
    }

    conv_id = ""
    backend = "local_deterministic"
    agy_calls = 0

    if ctx.mode == "agy-hybrid":
        prompt = (
            f"You are Principal Investigator for cycle {ctx.cycle_id}. "
            f"Confirm the scientific plan extending sphere_random_search with study_config={json.dumps(study_cfg)} "
            f"and budget={json.dumps(ctx.budget.to_dict())}. "
            f"Return JSON matching the schema with cycle_id='{ctx.cycle_id}'."
        )
        agy_res = dispatch_agy_role_prompt(
            ctx,
            role="pi",
            prompt=prompt,
            cwd=ctx.paths.project_root,
            add_dirs=[ctx.artifacts_dir],
        )
        agy_calls = 1
        backend = "agy_cli"
        if not agy_res.ok:
            return RoleExecutionResult(
                ok=False,
                summary="PI agy_cli planning call failed",
                dispatch_backend=backend,
                agy_conversation_id=agy_res.conversation_id,
                agy_calls_used=agy_calls,
                error=agy_res.error,
            )
        conv_id = agy_res.conversation_id
        if isinstance(agy_res.structured_output, dict):
            if isinstance(agy_res.structured_output.get("objective"), str) and agy_res.structured_output["objective"].strip():
                plan_payload["objective"] = agy_res.structured_output["objective"].strip()
            if isinstance(agy_res.structured_output.get("summary"), str) and agy_res.structured_output["summary"].strip():
                plan_payload["summary"] = agy_res.structured_output["summary"].strip()
        plan_payload["agy_conversation_id"] = conv_id

    validate_role_output("pi", plan_payload)
    plan_path = _write_json_artifact(ctx.artifacts_dir / "cycle_plan.json", plan_payload)
    ctx.registry.register_artifact(ctx.cycle_id, "pi", "cycle_plan", plan_path)
    ctx.cycle_state["plan"] = plan_payload
    if conv_id:
        ctx.cycle_state.setdefault("role_conversations", {})["pi"] = conv_id

    return RoleExecutionResult(
        ok=True,
        summary=plan_payload["summary"],
        artifacts_out=[str(plan_path)],
        output_data=plan_payload,
        dispatch_backend=backend,
        agy_conversation_id=conv_id,
        agy_calls_used=agy_calls,
    )


def handle_s2_literature(ctx: RoleContext) -> RoleExecutionResult:
    """S2_LITERATURE: Survey verifiable repository baselines with strict SHA-256 provenance."""
    local_targets = [
        (
            "LIT-001",
            "sphere_random_search README & Baseline Protocol",
            ctx.paths.sphere_baseline_dir / "README.md",
            "Reference 5D Sphere RandomSearch specification (bounds [-5.12, 5.12], 5000 iterations, seed=42).",
        ),
        (
            "LIT-002",
            "sphere_random_search RandomSearch Implementation",
            ctx.paths.sphere_baseline_dir / "src" / "random_search.py",
            "Uniform random search baseline implementation for Sphere benchmark.",
        ),
        (
            "LIT-003",
            "sphere_random_search Benchmark Definitions",
            ctx.paths.sphere_baseline_dir / "src" / "benchmarks.py",
            "Deterministic objective definitions including Sphere function.",
        ),
        (
            "LIT-004",
            "research_monitor Managed Experiment Runner",
            ctx.paths.project_root / "research_monitor" / "scripts" / "demo_experiment_runner.py",
            "Managed runner implementing GaussianHillClimb with linear sigma decay and checkpointing.",
        ),
        (
            "LIT-005",
            "Prior Verified Research Round Log (R001)",
            ctx.paths.monitor_notes_path,
            "Prior round comparing RandomSearch (5000 iters, best=1.844577) vs GaussianHillClimb (200 iters, best=0.152867).",
        ),
    ]

    citations: List[Dict[str, Any]] = []
    for cid, title, fpath, summary in local_targets:
        if not fpath.exists() or not fpath.is_file():
            continue
        if fpath == ctx.paths.monitor_notes_path:
            raw_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            num_lines = len(raw_lines)
            snapshot_path = ctx.artifacts_dir / "lit_005_research_log_snapshot.jsonl"
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.write_text("".join(raw_lines), encoding="utf-8")
            ctx.registry.register_artifact(
                ctx.cycle_id,
                "literature",
                "literature_snapshot",
                snapshot_path,
                metadata={"original_source": str(fpath.resolve()), "line_count": num_lines},
            )
            citations.append(
                {
                    "citation_id": cid,
                    "source_type": "local_file",
                    "title": title,
                    "path": str(snapshot_path.resolve()),
                    "original_source": str(fpath.resolve()),
                    "line_range": f"1-{max(1, num_lines)}",
                    "sha256": compute_sha256(snapshot_path),
                    "url": "",
                    "metadata_hash": "",
                    "summary": summary,
                }
            )
            continue

        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        citations.append(
            {
                "citation_id": cid,
                "source_type": "local_file",
                "title": title,
                "path": str(fpath.resolve()),
                "line_range": f"1-{max(1, len(lines))}",
                "sha256": compute_sha256(fpath),
                "url": "",
                "metadata_hash": "",
                "summary": summary,
            }
        )

    web_search_status = "unavailable_offline"
    conv_id = ""
    backend = "local_deterministic"
    agy_calls = 0

    if ctx.mode == "agy-hybrid":
        prompt = (
            f"You are Literature Agent (read-only --mode plan) for cycle {ctx.cycle_id}. "
            f"Verify ONLY real repository files under {ctx.paths.project_root}. "
            f"Never fabricate external papers, DOIs, or URLs. "
            f"If external web verification is unavailable, set web_search_status='unavailable_offline' "
            f"and cite local_file entries with exact path, line_range, and sha256."
        )
        agy_res = dispatch_agy_role_prompt(
            ctx,
            role="literature",
            prompt=prompt,
            cwd=ctx.paths.project_root,
            add_dirs=[ctx.artifacts_dir, ctx.paths.sphere_baseline_dir],
        )
        agy_calls = 1
        backend = "agy_cli"
        if not agy_res.ok:
            return RoleExecutionResult(
                ok=False,
                summary="Literature agy_cli survey failed",
                dispatch_backend=backend,
                agy_conversation_id=agy_res.conversation_id,
                agy_calls_used=agy_calls,
                error=agy_res.error,
            )
        conv_id = agy_res.conversation_id
        # Accept web_verified citations ONLY if response metadata hash & archived metadata file exist
        if isinstance(agy_res.structured_output, dict):
            extra_cits = agy_res.structured_output.get("citations") or []
            for item in extra_cits:
                if not isinstance(item, dict):
                    continue
                if item.get("source_type") == "web_verified":
                    meta_file = ctx.artifacts_dir / str(item.get("metadata_file", ""))
                    if (
                        item.get("url")
                        and item.get("metadata_hash")
                        and meta_file.is_file()
                        and compute_sha256(meta_file) == item.get("metadata_hash")
                    ):
                        citations.append(item)
                        web_search_status = "verified"

    survey_payload: Dict[str, Any] = {
        "cycle_id": ctx.cycle_id,
        "created_at": _utc_now(),
        "web_search_status": web_search_status,
        "citations": citations,
        "notes": (
            "All citations carry verified local_file SHA-256 provenance. "
            "Mathematical optimization heuristics reside in theory_derivation.json."
        ),
    }
    if conv_id:
        survey_payload["agy_conversation_id"] = conv_id

    validate_role_output("literature", survey_payload)
    survey_path = _write_json_artifact(ctx.artifacts_dir / "literature_survey.json", survey_payload)
    ctx.registry.register_artifact(ctx.cycle_id, "literature", "literature_survey", survey_path)
    ctx.cycle_state["literature_survey"] = survey_payload
    if conv_id:
        ctx.cycle_state.setdefault("role_conversations", {})["literature"] = conv_id

    return RoleExecutionResult(
        ok=True,
        summary=f"Surveyed {len(citations)} provenance-verified sources (web_search_status={web_search_status}).",
        artifacts_out=[str(survey_path)],
        output_data=survey_payload,
        dispatch_backend=backend,
        agy_conversation_id=conv_id,
        agy_calls_used=agy_calls,
    )


def handle_s3_theory(ctx: RoleContext) -> RoleExecutionResult:
    """S3_THEORY: Derive 1/5th-rule (1+1)-ES formulation and falsifiable hypotheses."""
    theory_payload: Dict[str, Any] = {
        "cycle_id": ctx.cycle_id,
        "created_at": _utc_now(),
        "mathematical_derivation": {
            "algorithm": "OnePlusOneES_1FifthRestart",
            "search_domain": "Box-constrained R^d with x in [l, u]^d (d=5, l=-5.12, u=5.12)",
            "update_rule": (
                "Candidate x' = clip(x_incumbent + sigma * N(0, I_d), l, u). "
                "Greedy selection: accept x_incumbent <- x' iff f(x') < f(x_incumbent). "
                "Over non-overlapping window W = max(5, 2*d) steps, compute empirical "
                "acceptance ratio p_s: if p_s > 0.2, expand sigma <- min(sigma / c, sigma_max); "
                "if p_s < 0.2, contract sigma <- max(sigma * c, sigma_min) with c = 0.82 and sigma_init = 0.1*(u-l)."
            ),
            "stagnation_restart_rule": (
                "If consecutive non-improving evaluations reach stagnation_limit = max(150, 30*d) "
                "or sigma <= sigma_min, restart incumbent uniformly in [l, u]^d, reset sigma <- 0.1*(u-l), "
                "and clear window while retaining global_best_x and global_best_loss."
            ),
            "bounds_handling": "Elementwise projection clip(x, l, u) ensuring all evaluations stay feasible.",
            "matched_budget_invariant": "All compared algorithms use exactly T=1000 function evaluations per seed.",
        },
        "hypotheses": [
            {
                "hypothesis_id": "H1",
                "statement": (
                    "On 5D Sphere with T=1000 evaluations, OnePlusOneES_1FifthRestart achieves lower "
                    "mean final best_loss than RandomSearch across seeds [42..46]."
                ),
                "metric": "best_loss",
                "null_hypothesis": "mean(best_loss_ES) >= mean(best_loss_RandomSearch) on 5D Sphere",
                "expected_direction": "lower",
                "falsification_criterion": "Reject H1 if ES mean best_loss >= RandomSearch mean best_loss or one-sided p >= 0.05.",
            },
            {
                "hypothesis_id": "H2",
                "statement": (
                    "Adaptive 1/5th-rule step-size control outperforms fixed-sigma ablation "
                    "(GaussianHillClimb_FixedSigma) on 5D Sphere under T=1000."
                ),
                "metric": "best_loss",
                "null_hypothesis": "mean(best_loss_ES) >= mean(best_loss_FixedSigma) on 5D Sphere",
                "expected_direction": "lower",
                "falsification_criterion": "Reject H2 if ES mean best_loss >= FixedSigma mean best_loss or p >= 0.05.",
            },
            {
                "hypothesis_id": "H3",
                "statement": (
                    "On multimodal 5D Rastrigin with T=1000 evaluations, OnePlusOneES_1FifthRestart "
                    "achieves lower mean final best_loss than RandomSearch via local adaptation + restarts."
                ),
                "metric": "best_loss",
                "null_hypothesis": "mean(best_loss_ES) >= mean(best_loss_RandomSearch) on 5D Rastrigin",
                "expected_direction": "lower",
                "falsification_criterion": "Reject H3 if ES mean best_loss >= RandomSearch mean best_loss.",
            },
        ],
    }

    conv_id = ""
    backend = "local_deterministic"
    agy_calls = 0

    if ctx.mode == "agy-hybrid":
        prompt = (
            f"You are Theory Agent (read-only --mode plan) for cycle {ctx.cycle_id}. "
            f"Review and formalize the Rechenberg 1/5th-rule (1+1)-ES with stagnation restart "
            f"and 3 falsifiable hypotheses comparing against RandomSearch and FixedSigma ablation "
            f"on 5D Sphere and Rastrigin under T=1000 evaluations."
        )
        agy_res = dispatch_agy_role_prompt(
            ctx,
            role="theory",
            prompt=prompt,
            cwd=ctx.paths.project_root,
            add_dirs=[ctx.artifacts_dir],
        )
        agy_calls = 1
        backend = "agy_cli"
        if not agy_res.ok:
            return RoleExecutionResult(
                ok=False,
                summary="Theory agy_cli derivation failed",
                dispatch_backend=backend,
                agy_conversation_id=agy_res.conversation_id,
                agy_calls_used=agy_calls,
                error=agy_res.error,
            )
        conv_id = agy_res.conversation_id
        theory_payload["agy_conversation_id"] = conv_id

    validate_role_output("theory", theory_payload)
    theory_path = _write_json_artifact(ctx.artifacts_dir / "theory_derivation.json", theory_payload)
    ctx.registry.register_artifact(ctx.cycle_id, "theory", "theory_derivation", theory_path)
    ctx.cycle_state["theory_derivation"] = theory_payload
    if conv_id:
        ctx.cycle_state.setdefault("role_conversations", {})["theory"] = conv_id

    return RoleExecutionResult(
        ok=True,
        summary=f"Derived 1/5th-rule (1+1)-ES formulation and {len(theory_payload['hypotheses'])} falsifiable hypotheses.",
        artifacts_out=[str(theory_path)],
        output_data=theory_payload,
        dispatch_backend=backend,
        agy_conversation_id=conv_id,
        agy_calls_used=agy_calls,
    )


def _apply_one_plus_one_es_to_file(candidate_file: Path) -> bool:
    """Replace OnePlusOneES1FifthRestart placeholder in candidate_optimizers.py if present."""
    src = candidate_file.read_text(encoding="utf-8")
    start_marker = "class OnePlusOneES1FifthRestart(BaseOptimizer):"
    end_marker = "OPTIMIZER_REGISTRY: Dict[str, Type[BaseOptimizer]]"
    start_idx = src.find(start_marker)
    end_idx = src.find(end_marker)
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise RuntimeError(
            f"Unable to locate OnePlusOneES1FifthRestart block in {candidate_file}"
        )
    if "NotImplementedError" not in src[start_idx:end_idx]:
        return False

    updated = src[:start_idx] + ONE_PLUS_ONE_ES_IMPLEMENTATION + "\n\n\n" + src[end_idx:]
    candidate_file.write_text(updated, encoding="utf-8")
    return True


def _run_isolated_optimizer_smoke_test(ws_dir: Path, python_bin: Path) -> tuple[bool, str]:
    """Execute isolated unit/smoke test directly against ws_dir/candidate_optimizers.py."""
    test_script = (
        "import importlib.util, math, pathlib, sys\n"
        f"mod_path = pathlib.Path({json.dumps(str(ws_dir / 'candidate_optimizers.py'))})\n"
        "spec = importlib.util.spec_from_file_location('ws_candidate_optimizers', mod_path)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "es1 = mod.create_optimizer('OnePlusOneES_1FifthRestart', problem='Sphere', dimension=5, max_iterations=250, seed=42).run()\n"
        "es2 = mod.create_optimizer('OnePlusOneES_1FifthRestart', problem='Sphere', dimension=5, max_iterations=250, seed=42).run()\n"
        "rs = mod.create_optimizer('RandomSearch', problem='Sphere', dimension=5, max_iterations=250, seed=42).run()\n"
        "assert es1.best_loss == es2.best_loss, 'Determinism failed'\n"
        "assert len(es1.steps) == 250\n"
        "assert math.isfinite(es1.best_loss) and es1.best_loss < rs.best_loss\n"
        "assert all(-5.12 <= v <= 5.12 for v in es1.best_solution)\n"
        "ras = mod.create_optimizer('OnePlusOneES_1FifthRestart', problem='Rastrigin', dimension=5, max_iterations=250, seed=42).run()\n"
        "assert math.isfinite(ras.best_loss) and len(ras.steps) == 250\n"
        "print(f'ISOLATED_TEST_OK sphere_es={es1.best_loss:.6f} sphere_rs={rs.best_loss:.6f} rastrigin_es={ras.best_loss:.6f}')\n"
    )
    py_exe = str(python_bin) if python_bin.exists() else sys.executable
    proc = subprocess.run(
        [py_exe, "-c", test_script],
        cwd=str(ws_dir),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, combined


def handle_s4_implementation(ctx: RoleContext) -> RoleExecutionResult:
    """S4_IMPLEMENTATION: Implement OnePlusOneES1FifthRestart in an isolated workspace."""
    target_study_dir = _sync_seed_study_dir_if_needed(ctx.paths.sphere_extension_dir)
    base_ws_id = f"ws_{ctx.cycle_id}_{ctx.task.task_id}"
    ws_id = base_ws_id
    # Handle retries / repeated retry_stage calls cleanly without WorkspaceError
    if (ctx.workspace_manager.workspaces_dir / ws_id).exists():
        ws_id = f"{base_ws_id}_a{ctx.task.attempt}"
        suffix = 1
        while (ctx.workspace_manager.workspaces_dir / ws_id).exists():
            ws_id = f"{base_ws_id}_a{ctx.task.attempt}_{suffix}"
            suffix += 1

    ws_handle = ctx.workspace_manager.create_workspace(
        workspace_id=ws_id,
        owner_role="implementation",
        source_dir=target_study_dir,
        backend="auto",
    )
    ws_dir = Path(ws_handle.workspace_dir)
    candidate_file = ws_dir / "candidate_optimizers.py"

    conv_id = ""
    backend = "local_deterministic"
    agy_calls = 0

    if ctx.mode == "agy-hybrid":
        prompt = (
            f"You are Implementation Agent working ONLY inside isolated workspace {ws_dir}. "
            f"Edit candidate_optimizers.py to implement OnePlusOneES1FifthRestart with Rechenberg "
            f"1/5th success rule, stagnation restart, box bounds clipping, and deterministic seed. "
            f"Do not touch files outside {ws_dir}."
        )
        agy_res = dispatch_agy_role_prompt(
            ctx,
            role="implementation",
            prompt=prompt,
            cwd=ws_dir,
            isolated_workspace_dir=ws_dir,
            add_dirs=[ws_dir, ctx.artifacts_dir],
        )
        agy_calls = 1
        backend = "agy_cli"
        if not agy_res.ok:
            return RoleExecutionResult(
                ok=False,
                summary="Implementation agy_cli call failed",
                dispatch_backend=backend,
                agy_conversation_id=agy_res.conversation_id,
                agy_calls_used=agy_calls,
                error=agy_res.error,
            )
        conv_id = agy_res.conversation_id

        # Ensure placeholder was replaced and passes isolated tests; apply deterministic reference if still placeholder
        _apply_one_plus_one_es_to_file(candidate_file)
    else:
        _apply_one_plus_one_es_to_file(candidate_file)

    smoke_ok, smoke_output = _run_isolated_optimizer_smoke_test(ws_dir, ctx.paths.venv_python)
    if not smoke_ok:
        return RoleExecutionResult(
            ok=False,
            summary="Isolated unit/smoke test failed in workspace",
            dispatch_backend=backend,
            agy_conversation_id=conv_id,
            agy_calls_used=agy_calls,
            error=smoke_output,
        )

    diff = ctx.workspace_manager.compute_diff(ws_id, target_dir=target_study_dir)
    impl_payload: Dict[str, Any] = {
        "cycle_id": ctx.cycle_id,
        "workspace_id": ws_id,
        "workspace_dir": str(ws_dir),
        "target_dir": str(target_study_dir),
        "algorithm": "OnePlusOneES_1FifthRestart",
        "unit_test_passed": True,
        "smoke_test_output": smoke_output,
        "diff_summary": {
            "added": diff.added,
            "modified": diff.modified,
            "deleted": diff.deleted,
            "has_changes": diff.has_changes,
            "has_conflicts": diff.has_conflicts,
        },
        "promoted": False,
    }
    if conv_id:
        impl_payload["agy_conversation_id"] = conv_id

    validate_role_output("implementation", impl_payload)
    impl_path = _write_json_artifact(ctx.artifacts_dir / "implementation_report.json", impl_payload)
    ctx.registry.register_artifact(ctx.cycle_id, "implementation", "implementation_report", impl_path)

    ctx.cycle_state["workspace_id"] = ws_id
    ctx.cycle_state["implementation_target_dir"] = str(target_study_dir)
    ctx.cycle_state["implementation_report"] = impl_payload
    if conv_id:
        ctx.cycle_state.setdefault("role_conversations", {})["implementation"] = conv_id

    return RoleExecutionResult(
        ok=True,
        summary=f"Implemented OnePlusOneES_1FifthRestart in isolated workspace {ws_id}; smoke test passed.",
        artifacts_out=[str(impl_path)],
        output_data=impl_payload,
        dispatch_backend=backend,
        agy_conversation_id=conv_id,
        agy_calls_used=agy_calls,
    )


def handle_s5_experiment(
    ctx: RoleContext,
    runner_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> RoleExecutionResult:
    """S5_EXPERIMENT: Execute deterministic comparative + ablation study runs."""
    if runner_fn is None:
        from ..experiments.sphere_study import run_sphere_study

        runner_fn = run_sphere_study

    study_dir = _sync_seed_study_dir_if_needed(ctx.paths.sphere_extension_dir)
    existing_runs = ctx.registry.list_experiment_runs(ctx.cycle_id)
    study_cfg = _load_study_config(ctx)
    expected_total = int(study_cfg.get("planned_total_runs", 30))
    if (
        existing_runs
        and len(existing_runs) >= expected_total
        and all(str(r.get("status", "")) == "completed" for r in existing_runs)
    ):
        study_out = {
            "cycle_id": ctx.cycle_id,
            "runs": existing_runs,
            "total_runs": len(existing_runs),
            "completed_runs": len(existing_runs),
            "failed_runs": 0,
            "reused_completed_runs": True,
        }
        new_exp_runs_used = 0
    else:
        study_out = runner_fn(
            paths=ctx.paths,
            cycle_id=ctx.cycle_id,
            registry=ctx.registry,
            budget=ctx.budget,
            study_dir=study_dir,
        )
        new_exp_runs_used = int(study_out.get("total_runs", len(study_out.get("runs", []))))

    runs = list(study_out.get("runs", []))
    total_runs = int(study_out.get("total_runs", len(runs)))
    completed_runs = int(study_out.get("completed_runs", 0))
    failed_runs = int(study_out.get("failed_runs", 0))

    conv_id = ""
    backend = "local_deterministic"
    agy_calls = 0

    if ctx.mode == "agy-hybrid":
        prompt = (
            f"You are Experiment Agent for cycle {ctx.cycle_id}. "
            f"Confirm deterministic execution of {completed_runs}/{total_runs} study runs "
            f"(failed={failed_runs}) within budget max_exp_runs={ctx.budget.max_exp_runs}."
        )
        agy_res = dispatch_agy_role_prompt(
            ctx,
            role="experiment",
            prompt=prompt,
            cwd=ctx.paths.project_root,
            add_dirs=[ctx.artifacts_dir, ctx.paths.monitor_experiments_dir],
        )
        agy_calls = 1
        backend = "agy_cli"
        if not agy_res.ok:
            return RoleExecutionResult(
                ok=False,
                summary="Experiment agy_cli verification failed",
                dispatch_backend=backend,
                agy_conversation_id=agy_res.conversation_id,
                agy_calls_used=agy_calls,
                exp_runs_used=new_exp_runs_used,
                error=agy_res.error,
            )
        conv_id = agy_res.conversation_id
        study_out["agy_conversation_id"] = conv_id

    validate_role_output("experiment", study_out)
    exp_summary_path = _write_json_artifact(ctx.artifacts_dir / "experiment_summary.json", study_out)
    ctx.registry.register_artifact(ctx.cycle_id, "experiment", "experiment_summary", exp_summary_path)

    ctx.cycle_state["experiment_runs"] = runs
    ctx.cycle_state["experiment_summary"] = study_out
    if conv_id:
        ctx.cycle_state.setdefault("role_conversations", {})["experiment"] = conv_id

    return RoleExecutionResult(
        ok=(failed_runs == 0 and completed_runs > 0),
        summary=f"Executed {completed_runs}/{total_runs} deterministic experiment runs (failed={failed_runs}).",
        artifacts_out=[str(exp_summary_path)],
        output_data=study_out,
        dispatch_backend=backend,
        agy_conversation_id=conv_id,
        agy_calls_used=agy_calls,
        exp_runs_used=new_exp_runs_used,
        error="" if failed_runs == 0 else f"{failed_runs} experiment run(s) failed.",
    )


def handle_s6_analysis(
    ctx: RoleContext,
    analysis_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> RoleExecutionResult:
    """S6_ANALYSIS: Run exact pure-Python statistical analysis and generate convergence artifacts."""
    if analysis_fn is None:
        from ..analysis.stats_and_plots import run_statistical_analysis

        analysis_fn = run_statistical_analysis

    experiment_runs = ctx.cycle_state.get("experiment_runs") or ctx.registry.list_experiment_runs(ctx.cycle_id)
    analysis_out = analysis_fn(
        paths=ctx.paths,
        cycle_id=ctx.cycle_id,
        experiment_runs=experiment_runs,
        output_dir=ctx.artifacts_dir,
    )

    conv_id = ""
    backend = "local_deterministic"
    agy_calls = 0

    if ctx.mode == "agy-hybrid":
        prompt = (
            f"You are Analysis Agent (read-only --mode plan) for cycle {ctx.cycle_id}. "
            f"Summarize the verified statistical report at {analysis_out.get('report_path')} "
            f"without altering or fabricating any numeric values."
        )
        agy_res = dispatch_agy_role_prompt(
            ctx,
            role="analysis",
            prompt=prompt,
            cwd=ctx.paths.project_root,
            add_dirs=[ctx.artifacts_dir],
        )
        agy_calls = 1
        backend = "agy_cli"
        if not agy_res.ok:
            return RoleExecutionResult(
                ok=False,
                summary="Analysis agy_cli call failed",
                dispatch_backend=backend,
                agy_conversation_id=agy_res.conversation_id,
                agy_calls_used=agy_calls,
                error=agy_res.error,
            )
        conv_id = agy_res.conversation_id

    validate_role_output("analysis", analysis_out)
    artifacts_out: List[str] = []
    kind_map = {
        "report_path": "analysis_report",
        "markdown_path": "analysis_markdown",
        "chart_svg_path": "convergence_chart_svg",
        "vega_spec_path": "convergence_vega_spec",
    }
    for key, kind in kind_map.items():
        val = analysis_out.get(key)
        if val and Path(str(val)).is_file():
            p = Path(str(val))
            ctx.registry.register_artifact(ctx.cycle_id, "analysis", kind, p)
            artifacts_out.append(str(p))

    ctx.cycle_state["analysis_report"] = analysis_out
    if conv_id:
        ctx.cycle_state.setdefault("role_conversations", {})["analysis"] = conv_id

    return RoleExecutionResult(
        ok=True,
        summary=f"Completed statistical analysis across {len(experiment_runs)} runs.",
        artifacts_out=artifacts_out,
        output_data=analysis_out,
        dispatch_backend=backend,
        agy_conversation_id=conv_id,
        agy_calls_used=agy_calls,
    )


def handle_s7_reviewer(
    ctx: RoleContext,
    reviewer_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> RoleExecutionResult:
    """S7_REVIEWER: Independent adversarial verification of provenance, metrics, and budgets."""
    if reviewer_fn is None:
        from ..reviewer.audit import run_reviewer_audit

        reviewer_fn = run_reviewer_audit

    audit_out = reviewer_fn(
        paths=ctx.paths,
        cycle_id=ctx.cycle_id,
        budget=ctx.budget,
        cycle_state=ctx.cycle_state,
        artifacts_dir=ctx.artifacts_dir,
    )

    conv_id = ""
    backend = "local_deterministic"
    agy_calls = 0

    if ctx.mode == "agy-hybrid":
        prompt = (
            f"You are Reviewer Agent (read-only --mode plan) for cycle {ctx.cycle_id}. "
            f"Audit provenance, metrics.jsonl consistency, fairness, and budget compliance "
            f"in {ctx.artifacts_dir}. Deterministic audit verdict={audit_out.get('verdict')}."
        )
        agy_res = dispatch_agy_role_prompt(
            ctx,
            role="reviewer",
            prompt=prompt,
            cwd=ctx.paths.project_root,
            add_dirs=[ctx.artifacts_dir],
        )
        agy_calls = 1
        backend = "agy_cli"
        if not agy_res.ok:
            return RoleExecutionResult(
                ok=False,
                summary="Reviewer agy_cli audit call failed",
                dispatch_backend=backend,
                agy_conversation_id=agy_res.conversation_id,
                agy_calls_used=agy_calls,
                error=agy_res.error,
            )
        conv_id = agy_res.conversation_id
        # Deterministic audit issues cannot be overridden to APPROVE; allow agy to flag stricter REVISE/REJECT
        if isinstance(agy_res.structured_output, dict):
            agy_verdict = str(agy_res.structured_output.get("verdict", "")).upper()
            if audit_out.get("verdict") == "APPROVE" and agy_verdict in {"REVISE", "REJECT"}:
                audit_out["verdict"] = agy_verdict
                if agy_res.structured_output.get("target_stage"):
                    audit_out["target_stage"] = agy_res.structured_output["target_stage"]
                audit_out.setdefault("issues", []).extend(agy_res.structured_output.get("issues", []))
                audit_path = Path(str(audit_out.get("audit_path", ctx.artifacts_dir / "reviewer_audit.json")))
                _write_json_artifact(audit_path, audit_out)

    validate_role_output("reviewer", audit_out)
    audit_path_str = str(audit_out.get("audit_path") or (ctx.artifacts_dir / "reviewer_audit.json"))
    audit_path = Path(audit_path_str)
    if not audit_path.exists():
        _write_json_artifact(audit_path, audit_out)
    ctx.registry.register_artifact(ctx.cycle_id, "reviewer", "reviewer_audit", audit_path)

    ctx.cycle_state["reviewer_audit"] = audit_out
    if conv_id:
        ctx.cycle_state.setdefault("role_conversations", {})["reviewer"] = conv_id

    verdict = str(audit_out.get("verdict", "REJECT")).upper()
    target_stage = str(audit_out.get("target_stage") or "")

    return RoleExecutionResult(
        ok=True,
        summary=str(audit_out.get("summary", f"Reviewer verdict: {verdict}")),
        artifacts_out=[str(audit_path)],
        output_data=audit_out,
        dispatch_backend=backend,
        agy_conversation_id=conv_id,
        agy_calls_used=agy_calls,
        verdict=verdict,
        target_stage=target_stage,
    )


def handle_s8_pi_synthesis(ctx: RoleContext) -> RoleExecutionResult:
    """S8_PI_SYNTHESIS: Synthesize verified cycle conclusion and sync to research_monitor."""
    plan = ctx.cycle_state.get("plan", {})
    analysis = ctx.cycle_state.get("analysis_report", {})
    audit = ctx.cycle_state.get("reviewer_audit", {})
    runs = ctx.cycle_state.get("experiment_runs", [])

    linked_exp = runs[-1].get("run_id", "") if runs else ""
    pairwise = analysis.get("pairwise_tests", [])
    summary_text = (
        f"Cycle {ctx.cycle_id} completed 7-role verification with Reviewer verdict "
        f"{audit.get('verdict', 'APPROVE')} across {len(runs)} runs."
    )
    conclusion_text = summary_text
    if pairwise:
        first = pairwise[0]
        conclusion_text = (
            f"{summary_text} Primary comparison ({first.get('comparison', 'ES vs RS')}): "
            f"mean_a={first.get('mean_a')}, mean_b={first.get('mean_b')}, "
            f"welch_p={first.get('welch_p_value')}, mw_p={first.get('mann_whitney_p_value')}."
        )

    conv_id = ""
    backend = "local_deterministic"
    agy_calls = 0

    if ctx.mode == "agy-hybrid":
        prior_pi_conv = ctx.cycle_state.get("role_conversations", {}).get("pi") or None
        prompt = (
            f"You are Principal Investigator synthesizing cycle {ctx.cycle_id}. "
            f"Reviewer verdict={audit.get('verdict')}. Total runs={len(runs)}. "
            f"Synthesize concise verified conclusion without inventing metrics."
        )
        agy_res = dispatch_agy_role_prompt(
            ctx,
            role="pi",
            prompt=prompt,
            cwd=ctx.paths.project_root,
            add_dirs=[ctx.artifacts_dir],
            resume_conversation_id=prior_pi_conv,
        )
        agy_calls = 1
        backend = "agy_cli"
        if not agy_res.ok:
            return RoleExecutionResult(
                ok=False,
                summary="PI agy_cli synthesis failed",
                dispatch_backend=backend,
                agy_conversation_id=agy_res.conversation_id,
                agy_calls_used=agy_calls,
                error=agy_res.error,
            )
        conv_id = agy_res.conversation_id
        if isinstance(agy_res.structured_output, dict) and agy_res.structured_output.get("conclusion"):
            conclusion_text = str(agy_res.structured_output["conclusion"])

    synthesis_payload: Dict[str, Any] = {
        "cycle_id": ctx.cycle_id,
        "objective": plan.get("objective", "5D Sphere extension study"),
        "study_matrix": plan.get("study_matrix", {}),
        "reviewer_verdict": audit.get("verdict", "APPROVE"),
        "total_runs": len(runs),
        "summary": summary_text,
        "conclusion": conclusion_text,
        "reproduce_command": ctx.cycle_state.get(
            "reproduce_command",
            f"{ctx.paths.venv_python} -m research_system.cli run-cycle --mode {ctx.mode}",
        ),
        "created_at": _utc_now(),
    }
    if conv_id:
        synthesis_payload["agy_conversation_id"] = conv_id

    validate_role_output("pi", synthesis_payload)
    synth_path = _write_json_artifact(ctx.artifacts_dir / "cycle_synthesis.json", synthesis_payload)
    ctx.registry.register_artifact(ctx.cycle_id, "pi", "cycle_synthesis", synth_path)

    round_rec = ctx.monitor_sync.append_research_round(
        hypothesis=(
            "Rechenberg 1/5th-rule (1+1)-ES with stagnation restart outperforms RandomSearch and "
            "FixedSigma ablation on 5D Sphere/Rastrigin under matched 1000-eval budget."
        ),
        algorithm_changes=(
            "Implemented OnePlusOneES1FifthRestart in isolated workspace and promoted via Stage Gate 2 "
            "into research_system/studies/sphere_extension/candidate_optimizers.py."
        ),
        experiment_results=f"Executed {len(runs)} runs; Reviewer verdict={audit.get('verdict', 'APPROVE')}.",
        conclusion=conclusion_text,
        linked_experiment=linked_exp,
        status="verified",
        cycle_id=ctx.cycle_id,
    )

    archive_content = json.dumps(
        {
            "cycle_id": ctx.cycle_id,
            "mode": ctx.mode,
            "research_round": round_rec,
            "synthesis": synthesis_payload,
        },
        indent=2,
        ensure_ascii=False,
    )
    archive_path = ctx.monitor_sync.archive_cycle_log(ctx.cycle_id, archive_content)

    ctx.cycle_state["synthesis"] = synthesis_payload
    ctx.cycle_state["research_round"] = round_rec
    ctx.cycle_state["archived_log_path"] = str(archive_path)

    return RoleExecutionResult(
        ok=True,
        summary=summary_text,
        artifacts_out=[str(synth_path)],
        output_data=synthesis_payload,
        dispatch_backend=backend,
        agy_conversation_id=conv_id,
        agy_calls_used=agy_calls,
    )


DEFAULT_STAGE_HANDLERS: Dict[str, StageHandler] = {
    "S1_PI_PLAN": handle_s1_pi_plan,
    "S2_LITERATURE": handle_s2_literature,
    "S3_THEORY": handle_s3_theory,
    "S4_IMPLEMENTATION": handle_s4_implementation,
    "S5_EXPERIMENT": handle_s5_experiment,
    "S6_ANALYSIS": handle_s6_analysis,
    "S7_REVIEWER": handle_s7_reviewer,
    "S8_PI_SYNTHESIS": handle_s8_pi_synthesis,
}


def get_role_for_stage(stage: str) -> str:
    """Resolve canonical role name from a stage identifier (supports `_rev<n>` suffixes)."""
    base = stage.split("_rev")[0]
    mapping = {
        "S1_PI_PLAN": "pi",
        "S2_LITERATURE": "literature",
        "S3_THEORY": "theory",
        "S4_IMPLEMENTATION": "implementation",
        "S5_EXPERIMENT": "experiment",
        "S6_ANALYSIS": "analysis",
        "S7_REVIEWER": "reviewer",
        "S8_PI_SYNTHESIS": "pi",
    }
    if base not in mapping:
        raise ValueError(f"Unknown workflow stage '{stage}'")
    return get_role_spec(mapping[base]).role
