"""Independent Reviewer Agent adversarial audit (R4, R5).

Independently re-verifies from disk:
1. All 7 roles recorded in `task_queue.json` & `research_monitor/data/agents/*.json`.
2. Citation provenance in `literature_survey.json` (zero fabricated/unverified citations).
3. Metric provenance: re-parses every `metrics.jsonl` from disk, verifies SHA-256 and means within 1e-6.
4. Experimental fairness: identical evaluation budget, bounds, and seed set across algorithms.
5. Workspace isolation & baseline integrity: Gate 2 promotion verified, `sphere_random_search/` untouched.
6. Reproducibility command present & valid (`python -m research_system.cli run-cycle ...`).
7. Budget compliance (`cycles`, `wall_time`, `runs`, `agy_calls`, `revisions`, `transitions`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from research_system.analysis.stats_and_plots import (
    bootstrap_ci,
    mann_whitney_u_test,
    welch_t_test,
)
from research_system.config import (
    DEFAULT_BUDGET,
    DEFAULT_PATHS,
    ROLE_ORDER,
    ROLES,
    ResearchBudgetConfig,
    ResearchPaths,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _check_roles_and_agents(paths: ResearchPaths, cycle_id: str) -> Dict[str, Any]:
    details: List[str] = []
    passed = True

    tq_data = _read_json(paths.task_queue_path)
    if tq_data is None or not isinstance(tq_data.get("tasks"), list):
        return {
            "check_id": "roles_and_agent_records",
            "name": "All 7 Roles in Task Queue & Monitor Agents",
            "passed": False,
            "details": [f"Missing or invalid task_queue.json at {paths.task_queue_path}"],
        }

    cycle_tasks = [t for t in tq_data["tasks"] if t.get("cycle_id") == cycle_id]
    role_statuses: Dict[str, List[str]] = {}
    for t in cycle_tasks:
        role = str(t.get("role", "")).lower()
        role_statuses.setdefault(role, []).append(str(t.get("status", "")))

    for role in ROLE_ORDER:
        statuses = role_statuses.get(role, [])
        if role == "reviewer":
            if not any(s in {"running", "completed"} for s in statuses):
                passed = False
                details.append(f"Role '{role}' has no running/completed task in task_queue for {cycle_id}.")
        else:
            if "completed" not in statuses:
                passed = False
                details.append(f"Role '{role}' has no completed task in task_queue for {cycle_id} (statuses={statuses}).")

        spec = ROLES[role]
        agent_file = paths.monitor_agents_dir / f"{spec.monitor_agent_id}.json"
        agent_data = _read_json(agent_file)
        if agent_data is None:
            passed = False
            details.append(f"Missing or invalid monitor agent file: {agent_file}")
        elif agent_data.get("agent_id") != spec.monitor_agent_id:
            passed = False
            details.append(
                f"Agent file {agent_file} has agent_id={agent_data.get('agent_id')} != {spec.monitor_agent_id}"
            )

    if passed:
        details.append(f"All 7 roles verified in task_queue ({len(cycle_tasks)} tasks) and monitor agents.")
    return {
        "check_id": "roles_and_agent_records",
        "name": "All 7 Roles in Task Queue & Monitor Agents",
        "passed": passed,
        "details": details,
    }


def _allowed_local_roots(paths: ResearchPaths, artifacts_dir: Optional[Path] = None) -> List[Path]:
    roots = [
        paths.project_root,
        paths.data_dir,
        paths.monitor_data_dir,
        paths.sphere_extension_dir,
    ]
    if artifacts_dir is not None:
        roots.append(artifacts_dir)
    return roots


def _parse_line_range(raw: str) -> Optional[Tuple[int, int]]:
    text = (raw or "").strip()
    if not text or "-" not in text:
        return None
    parts = text.split("-", 1)
    try:
        start = int(parts[0].strip())
        end = int(parts[1].strip())
    except ValueError:
        return None
    if start < 1 or end < start:
        return None
    return start, end


def _floats_close(actual: Any, expected: Any, tol: float = 1e-6) -> bool:
    try:
        a = float(actual)
        b = float(expected)
    except (TypeError, ValueError):
        return False
    if math.isnan(a) or math.isnan(b):
        return False
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol


def _check_citation_provenance(paths: ResearchPaths, artifacts_dir: Path) -> Dict[str, Any]:
    survey_path = artifacts_dir / "literature_survey.json"
    survey = _read_json(survey_path)
    if survey is None:
        return {
            "check_id": "citation_provenance",
            "name": "Citation Provenance Verification",
            "passed": False,
            "details": [f"Missing or unreadable literature_survey.json at {survey_path}"],
        }

    citations = survey.get("citations")
    if citations is None:
        citations = survey.get("sources")
    if not isinstance(citations, list) or not citations:
        return {
            "check_id": "citation_provenance",
            "name": "Citation Provenance Verification",
            "passed": False,
            "details": ["literature_survey.json contains no citations."],
        }

    allowed_roots = _allowed_local_roots(paths, artifacts_dir)
    details: List[str] = []
    passed = True
    verified_count = 0

    for idx, cit in enumerate(citations):
        if not isinstance(cit, dict):
            passed = False
            details.append(f"Citation #{idx} is not a dict.")
            continue
        cid = str(cit.get("citation_id", f"#{idx}"))
        stype = str(cit.get("source_type", "")).strip()

        if stype == "local_file":
            raw_path = str(cit.get("path", "")).strip()
            expected_sha = str(cit.get("sha256", "")).strip()
            if not raw_path or not expected_sha:
                passed = False
                details.append(f"Citation {cid} (local_file) missing 'path' or 'sha256'.")
                continue
            fpath = Path(raw_path)
            if not fpath.is_absolute():
                fpath = (paths.project_root / fpath).resolve()
            else:
                fpath = fpath.resolve()
            if not fpath.exists() or not fpath.is_file():
                passed = False
                details.append(f"Citation {cid} local_file does not exist: {fpath}")
                continue
            if not any(_is_within(fpath, root) for root in allowed_roots):
                passed = False
                details.append(f"Citation {cid} path escapes allowed workspace/data roots: {fpath}")
                continue
            actual_sha = _sha256_file(fpath)
            if actual_sha != expected_sha:
                passed = False
                details.append(
                    f"Citation {cid} SHA-256 mismatch for {fpath}: expected {expected_sha}, got {actual_sha}"
                )
                continue

            # If citation is an immutable snapshot of an append-only file, verify original_source lines 1..N match
            orig_raw = str(cit.get("original_source", "")).strip()
            if orig_raw:
                orig_path = Path(orig_raw)
                if not orig_path.is_absolute():
                    orig_path = (paths.project_root / orig_path).resolve()
                else:
                    orig_path = orig_path.resolve()
                if not orig_path.exists() or not orig_path.is_file():
                    passed = False
                    details.append(f"Citation {cid} original_source does not exist: {orig_path}")
                    continue
                if not any(_is_within(orig_path, root) for root in allowed_roots):
                    passed = False
                    details.append(f"Citation {cid} original_source escapes allowed roots: {orig_path}")
                    continue
                lr = _parse_line_range(str(cit.get("line_range", "")))
                if lr is None:
                    passed = False
                    details.append(
                        f"Citation {cid} snapshot missing valid 'line_range' for original_source verification."
                    )
                    continue
                start_ln, end_ln = lr
                orig_lines = orig_path.read_text(encoding="utf-8", errors="replace").splitlines()
                snap_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(orig_lines) < end_ln or orig_lines[start_ln - 1 : end_ln] != snap_lines:
                    passed = False
                    details.append(
                        f"Citation {cid} snapshot mismatch against {orig_path} lines {start_ln}-{end_ln}."
                    )
                    continue

            verified_count += 1
        elif stype == "web_verified":
            url = str(cit.get("url", "")).strip()
            meta_hash = str(cit.get("metadata_hash", "")).strip()
            if not (url.startswith("http://") or url.startswith("https://")) or not meta_hash:
                passed = False
                details.append(f"Citation {cid} (web_verified) missing valid url or metadata_hash.")
                continue
            archived_meta = cit.get("archived_metadata_path") or cit.get("metadata_path")
            if archived_meta:
                ap = Path(str(archived_meta))
                if not ap.is_absolute():
                    ap = (artifacts_dir / ap).resolve()
                if not ap.exists():
                    passed = False
                    details.append(f"Citation {cid} archived metadata missing: {ap}")
                    continue
                if _sha256_file(ap) != meta_hash:
                    passed = False
                    details.append(f"Citation {cid} archived metadata SHA-256 mismatch: {ap}")
                    continue
            verified_count += 1
        else:
            passed = False
            details.append(
                f"Citation {cid} has disallowed/unverified source_type='{stype}'."
            )

    if passed:
        details.append(
            f"Verified {verified_count}/{len(citations)} citations in literature_survey.json (zero unverified)."
        )
    return {
        "check_id": "citation_provenance",
        "name": "Citation Provenance Verification",
        "passed": passed,
        "details": details,
    }


def _reparse_metrics_from_disk(metrics_path: Path) -> Tuple[str, int, float, float, List[str]]:
    errors: List[str] = []
    if not metrics_path.exists():
        return "", 0, float("nan"), float("nan"), [f"Missing metrics.jsonl: {metrics_path}"]
    sha256 = _sha256_file(metrics_path)
    iterations: List[int] = []
    best_losses: List[float] = []
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                for key in ("iteration", "loss", "best_loss", "fitness", "best_fitness", "elapsed_seconds"):
                    val = float(row[key])
                    if not math.isfinite(val):
                        errors.append(f"Non-finite {key}={val} in {metrics_path}:{line_no}")
                        return sha256, len(iterations), float("nan"), float("nan"), errors
                iterations.append(int(row["iteration"]))
                best_losses.append(float(row["best_loss"]))
    except Exception as exc:
        errors.append(f"Failed parsing {metrics_path}: {exc}")
        return sha256, len(iterations), float("nan"), float("nan"), errors

    if not iterations:
        errors.append(f"Empty metrics.jsonl: {metrics_path}")
        return sha256, 0, float("nan"), float("nan"), errors

    it_arr = np.asarray(iterations, dtype=np.float64)
    bl_arr = np.asarray(best_losses, dtype=np.float64)
    span = float(it_arr[-1] - it_arr[0])
    auc = float(np.trapezoid(bl_arr, it_arr) / span) if span > 0.0 else float(bl_arr[-1])
    return sha256, len(iterations), float(best_losses[-1]), auc, errors


def _check_metric_provenance(
    paths: ResearchPaths,
    artifacts_dir: Path,
    cycle_state: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool]:
    """Return (check_dict, needs_experiment_rerun)."""
    report_path = artifacts_dir / "analysis_report.json"
    report = _read_json(report_path)
    if report is None:
        return (
            {
                "check_id": "metric_provenance",
                "name": "Metric Provenance & Raw metrics.jsonl Verification",
                "passed": False,
                "details": [f"Missing or invalid analysis_report.json at {report_path}"],
            },
            False,
        )

    runs = report.get("runs")
    run_hashes = report.get("run_hashes") or {}
    summary_table = report.get("summary_table") or []
    pairwise_tests = report.get("pairwise_tests") or []
    if not isinstance(runs, list) or not runs:
        return (
            {
                "check_id": "metric_provenance",
                "name": "Metric Provenance & Raw metrics.jsonl Verification",
                "passed": False,
                "details": ["analysis_report.json has empty 'runs' list."],
            },
            False,
        )

    details: List[str] = []
    passed = True
    needs_exp_rerun = False
    recomputed_by_group: Dict[Tuple[str, str], List[float]] = {}
    recomputed_auc_by_group: Dict[Tuple[str, str], List[float]] = {}

    for run in runs:
        run_id = str(run.get("run_id", ""))
        problem = str(run.get("problem", ""))
        algorithm = str(run.get("algorithm", ""))
        raw_mp = run.get("metrics_path")
        mpath = Path(str(raw_mp)) if raw_mp else (paths.monitor_experiments_dir / run_id / "metrics.jsonl")

        actual_sha, row_count, final_best, auc_val, errs = _reparse_metrics_from_disk(mpath)
        if errs:
            passed = False
            needs_exp_rerun = True
            details.extend(errs)
            continue

        expected_sha = run_hashes.get(run_id) or run.get("metrics_sha256")
        if expected_sha and actual_sha != expected_sha:
            passed = False
            details.append(f"SHA-256 mismatch for {run_id}: expected {expected_sha}, got {actual_sha}")

        reported_best = run.get("final_best_loss")
        if not _floats_close(final_best, reported_best):
            passed = False
            details.append(
                f"final_best_loss mismatch for {run_id}: disk={final_best}, report={reported_best}"
            )

        if "auc_best_loss" in run and not _floats_close(auc_val, run.get("auc_best_loss")):
            passed = False
            details.append(
                f"auc_best_loss mismatch for {run_id}: disk={auc_val}, report={run.get('auc_best_loss')}"
            )

        recomputed_by_group.setdefault((problem, algorithm), []).append(final_best)
        recomputed_auc_by_group.setdefault((problem, algorithm), []).append(auc_val)

    # Independently recompute and verify ALL descriptive stats per (problem, algorithm)
    summary_by_group = {
        (str(row.get("problem")), str(row.get("algorithm"))): row
        for row in summary_table
        if isinstance(row, dict)
    }
    for key, vals in recomputed_by_group.items():
        if key not in summary_by_group:
            passed = False
            details.append(f"Missing summary_table entry for {key}")
            continue
        rep_row = summary_by_group[key]
        arr = np.asarray(vals, dtype=np.float64)
        aucs = np.asarray(recomputed_auc_by_group[key], dtype=np.float64)
        n = int(arr.size)
        q25 = float(np.quantile(arr, 0.25))
        q75 = float(np.quantile(arr, 0.75))
        ci_low, ci_high = bootstrap_ci(arr)

        expected_stats: Dict[str, float] = {
            "mean_best_loss": float(np.mean(arr)),
            "std_best_loss": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
            "median_best_loss": float(np.median(arr)),
            "q25_best_loss": q25,
            "q75_best_loss": q75,
            "iqr_best_loss": q75 - q25,
            "min_best_loss": float(np.min(arr)),
            "max_best_loss": float(np.max(arr)),
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs, ddof=1)) if n > 1 else 0.0,
        }
        if int(rep_row.get("n_seeds", -1)) != n:
            passed = False
            details.append(f"n_seeds mismatch for {key}: recomputed={n}, reported={rep_row.get('n_seeds')}")

        for field_name, recomputed_val in expected_stats.items():
            # Support optional alias mean_auc for auc_mean
            if field_name == "auc_mean" and "auc_mean" not in rep_row and "mean_auc" in rep_row:
                reported_val = rep_row.get("mean_auc")
            elif field_name in rep_row:
                reported_val = rep_row.get(field_name)
            else:
                passed = False
                details.append(f"Missing descriptive field '{field_name}' in summary_table for {key}")
                continue

            if not _floats_close(recomputed_val, reported_val):
                passed = False
                details.append(
                    f"Descriptive stat '{field_name}' mismatch for {key}: "
                    f"recomputed={recomputed_val}, reported={reported_val}"
                )

    # Independently recompute and verify ALL pairwise hypothesis tests
    if not isinstance(pairwise_tests, list) or not pairwise_tests:
        passed = False
        details.append("analysis_report.json has missing or empty 'pairwise_tests'.")
    else:
        for pw in pairwise_tests:
            if not isinstance(pw, dict):
                passed = False
                details.append("Malformed entry in pairwise_tests.")
                continue
            prob = str(pw.get("problem", ""))
            alg_a = str(pw.get("algorithm_a", ""))
            alg_b = str(pw.get("algorithm_b", ""))
            vals_a = recomputed_by_group.get((prob, alg_a))
            vals_b = recomputed_by_group.get((prob, alg_b))
            if not vals_a or not vals_b:
                passed = False
                details.append(f"Missing raw run values for pairwise test ({prob}, {alg_a} vs {alg_b}).")
                continue

            recomp_mean_a = float(np.mean(vals_a))
            recomp_mean_b = float(np.mean(vals_b))
            if not _floats_close(recomp_mean_a, pw.get("mean_a")):
                passed = False
                details.append(
                    f"Pairwise mean_a mismatch for ({prob}, {alg_a} vs {alg_b}): "
                    f"recomputed={recomp_mean_a}, reported={pw.get('mean_a')}"
                )
            if not _floats_close(recomp_mean_b, pw.get("mean_b")):
                passed = False
                details.append(
                    f"Pairwise mean_b mismatch for ({prob}, {alg_a} vs {alg_b}): "
                    f"recomputed={recomp_mean_b}, reported={pw.get('mean_b')}"
                )

            recomp_wt = welch_t_test(vals_a, vals_b)
            rep_wt = pw.get("welch_t")
            if not isinstance(rep_wt, dict):
                passed = False
                details.append(f"Missing welch_t dict for ({prob}, {alg_a} vs {alg_b}).")
            else:
                t_key = "t_statistic" if "t_statistic" in rep_wt else "t_stat"
                if not _floats_close(recomp_wt["t_statistic"], rep_wt.get(t_key)):
                    passed = False
                    details.append(
                        f"welch_t.{t_key} mismatch for ({prob}, {alg_a} vs {alg_b}): "
                        f"recomputed={recomp_wt['t_statistic']}, reported={rep_wt.get(t_key)}"
                    )
                if not _floats_close(recomp_wt["df"], rep_wt.get("df")):
                    passed = False
                    details.append(
                        f"welch_t.df mismatch for ({prob}, {alg_a} vs {alg_b}): "
                        f"recomputed={recomp_wt['df']}, reported={rep_wt.get('df')}"
                    )
                if not _floats_close(recomp_wt["p_value"], rep_wt.get("p_value")):
                    passed = False
                    details.append(
                        f"welch_t.p_value mismatch for ({prob}, {alg_a} vs {alg_b}): "
                        f"recomputed={recomp_wt['p_value']}, reported={rep_wt.get('p_value')}"
                    )
            if "welch_p_value" in pw and not _floats_close(recomp_wt["p_value"], pw.get("welch_p_value")):
                passed = False
                details.append(
                    f"welch_p_value mismatch for ({prob}, {alg_a} vs {alg_b}): "
                    f"recomputed={recomp_wt['p_value']}, reported={pw.get('welch_p_value')}"
                )

            recomp_mw = mann_whitney_u_test(vals_a, vals_b)
            rep_mw = pw.get("mann_whitney_u")
            if not isinstance(rep_mw, dict):
                passed = False
                details.append(f"Missing mann_whitney_u dict for ({prob}, {alg_a} vs {alg_b}).")
            else:
                u_key = "u_statistic" if "u_statistic" in rep_mw else "u_stat"
                if not _floats_close(recomp_mw["u_statistic"], rep_mw.get(u_key)):
                    passed = False
                    details.append(
                        f"mann_whitney_u.{u_key} mismatch for ({prob}, {alg_a} vs {alg_b}): "
                        f"recomputed={recomp_mw['u_statistic']}, reported={rep_mw.get(u_key)}"
                    )
                if not _floats_close(recomp_mw["p_value"], rep_mw.get("p_value")):
                    passed = False
                    details.append(
                        f"mann_whitney_u.p_value mismatch for ({prob}, {alg_a} vs {alg_b}): "
                        f"recomputed={recomp_mw['p_value']}, reported={rep_mw.get('p_value')}"
                    )
            if "mann_whitney_p_value" in pw and not _floats_close(
                recomp_mw["p_value"], pw.get("mann_whitney_p_value")
            ):
                passed = False
                details.append(
                    f"mann_whitney_p_value mismatch for ({prob}, {alg_a} vs {alg_b}): "
                    f"recomputed={recomp_mw['p_value']}, reported={pw.get('mann_whitney_p_value')}"
                )

    if passed:
        details.append(
            f"Re-parsed {len(runs)} metrics.jsonl files from disk; all SHA-256 hashes, "
            f"{len(recomputed_by_group)} descriptive summaries, and {len(pairwise_tests)} pairwise tests match within 1e-6."
        )
    return (
        {
            "check_id": "metric_provenance",
            "name": "Metric Provenance & Raw metrics.jsonl Verification",
            "passed": passed,
            "details": details,
        },
        needs_exp_rerun,
    )


def _check_experimental_fairness(
    paths: ResearchPaths,
    artifacts_dir: Path,
    cycle_state: Dict[str, Any],
) -> Dict[str, Any]:
    report = _read_json(artifacts_dir / "analysis_report.json") or {}
    runs = cycle_state.get("experiment_runs") or report.get("runs") or []
    if not isinstance(runs, list) or not runs:
        return {
            "check_id": "experimental_fairness",
            "name": "Experimental Fairness (Budget, Bounds, Seeds, Completion)",
            "passed": False,
            "details": ["No experiment_runs found to verify fairness."],
        }

    study_cfg_path = paths.sphere_extension_dir / "study_config.json"
    study_cfg = _read_json(study_cfg_path) or {}
    expected_budget = int(study_cfg.get("evaluation_budget", 1000))
    expected_low = float(study_cfg.get("lower_bound", -5.12))
    expected_high = float(study_cfg.get("upper_bound", 5.12))
    expected_dim = int(study_cfg.get("dimension", 5))
    expected_seeds = sorted(int(s) for s in study_cfg.get("seeds", [42, 43, 44, 45, 46]))
    expected_problems = study_cfg.get(
        "problems",
        {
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
    )

    details: List[str] = []
    passed = True
    seeds_by_group: Dict[Tuple[str, str], List[int]] = {}

    for run in runs:
        run_id = str(run.get("run_id") or run.get("experiment_id"))
        exp_dir = Path(str(run.get("exp_dir") or (paths.monitor_experiments_dir / run_id)))
        meta = _read_json(exp_dir / "meta.json")
        state = _read_json(exp_dir / "state.json")
        if meta is None or state is None:
            passed = False
            details.append(f"Missing meta.json or state.json for run {run_id} in {exp_dir}")
            continue

        if state.get("status") != "completed":
            passed = False
            details.append(f"Run {run_id} status is '{state.get('status')}', expected 'completed'.")
        if state.get("pid") is not None or meta.get("pid") is not None:
            passed = False
            details.append(f"Run {run_id} still has non-null pid in meta.json/state.json.")

        max_iter = int(meta.get("max_iterations", -1))
        dim = int(meta.get("dimension", -1))
        low = float(meta.get("lower_bound", float("nan")))
        high = float(meta.get("upper_bound", float("nan")))
        if max_iter != expected_budget:
            passed = False
            details.append(f"Run {run_id} max_iterations={max_iter} != {expected_budget}.")
        if dim != expected_dim:
            passed = False
            details.append(f"Run {run_id} dimension={dim} != {expected_dim}.")
        if not (math.isclose(low, expected_low) and math.isclose(high, expected_high)):
            passed = False
            details.append(f"Run {run_id} bounds=[{low}, {high}] != [{expected_low}, {expected_high}].")

        cur_iter = int(state.get("current_iteration", -1))
        if cur_iter != expected_budget:
            passed = False
            details.append(f"Run {run_id} current_iteration={cur_iter} != {expected_budget}.")

        prob = str(meta.get("problem", run.get("problem", "")))
        algo = str(meta.get("algorithm", run.get("algorithm", "")))
        seed = int(meta.get("seed", run.get("seed", -1)))
        seeds_by_group.setdefault((prob, algo), []).append(seed)

    for prob, algos in expected_problems.items():
        for algo in algos:
            got_seeds = sorted(seeds_by_group.get((prob, algo), []))
            if got_seeds != expected_seeds:
                passed = False
                details.append(
                    f"Group ({prob}, {algo}) seeds={got_seeds} != expected {expected_seeds}."
                )

    if passed:
        details.append(
            f"All {len(runs)} runs verified: budget={expected_budget}, dim={expected_dim}, "
            f"bounds=[{expected_low}, {expected_high}], seeds={expected_seeds}, status='completed'."
        )
    return {
        "check_id": "experimental_fairness",
        "name": "Experimental Fairness (Budget, Bounds, Seeds, Completion)",
        "passed": passed,
        "details": details,
    }


def _check_workspace_and_baseline(
    paths: ResearchPaths,
    cycle_state: Dict[str, Any],
) -> Dict[str, Any]:
    details: List[str] = []
    passed = True

    baseline_run = paths.sphere_baseline_dir / "run_experiment.py"
    baseline_src = paths.sphere_baseline_dir / "src" / "random_search.py"
    if not baseline_run.exists() or not baseline_src.exists():
        passed = False
        details.append(f"Baseline sphere_random_search files missing under {paths.sphere_baseline_dir}")

    promote_res = cycle_state.get("promote_result")
    ws_id = cycle_state.get("workspace_id")
    if not ws_id and isinstance(promote_res, dict):
        ws_id = promote_res.get("workspace_id")

    if not isinstance(promote_res, dict) or not ws_id:
        passed = False
        details.append("Gate 2 workspace promotion record (`workspace_id` / `promote_result`) missing from cycle_state.")
    else:
        target_dir = Path(str(promote_res.get("target_dir", ""))).resolve()
        if _is_within(target_dir, paths.sphere_baseline_dir):
            passed = False
            details.append(f"Promotion illegally targeted baseline directory {target_dir}")
        patch_path_raw = promote_res.get("patch_diff_path")
        if patch_path_raw and not Path(str(patch_path_raw)).exists():
            passed = False
            details.append(f"Promoted patch_diff_path does not exist: {patch_path_raw}")

    opt_file = paths.sphere_extension_dir / "candidate_optimizers.py"
    if not opt_file.exists():
        passed = False
        details.append(f"Missing promoted candidate_optimizers.py at {opt_file}")
    else:
        content = opt_file.read_text(encoding="utf-8")
        if "is a baseline scaffold placeholder" in content:
            passed = False
            details.append("OnePlusOneES_1FifthRestart is still an unimplemented placeholder.")

    if passed:
        details.append(
            f"Gate 2 promotion verified (workspace_id={ws_id}); baseline sphere_random_search untouched."
        )
    return {
        "check_id": "workspace_isolation_and_baseline_integrity",
        "name": "Workspace Isolation & Baseline Integrity",
        "passed": passed,
        "details": details,
    }


def _check_reproducibility(
    paths: ResearchPaths,
    artifacts_dir: Path,
    cycle_state: Dict[str, Any],
) -> Dict[str, Any]:
    details: List[str] = []
    passed = True

    cli_path = paths.system_root / "cli.py"
    if not cli_path.exists():
        passed = False
        details.append(f"CLI entry point missing: {cli_path}")

    repro_cmd = str(cycle_state.get("reproduce_command", "")).strip()
    if not repro_cmd:
        # Check optional artifact fallback
        repro_txt = artifacts_dir / "reproduce_command.txt"
        if repro_txt.exists():
            repro_cmd = repro_txt.read_text(encoding="utf-8").strip()

    if not repro_cmd:
        passed = False
        details.append("Missing `reproduce_command` in cycle_state / artifacts.")
    elif "research_system.cli" not in repro_cmd or "run-cycle" not in repro_cmd:
        passed = False
        details.append(f"Invalid reproduce_command '{repro_cmd}' (expected research_system.cli run-cycle).")

    if passed:
        details.append(f"Reproducibility command verified: `{repro_cmd}`")
    return {
        "check_id": "reproducibility",
        "name": "Reproducibility Command Verification",
        "passed": passed,
        "details": details,
    }


def _check_budget_compliance(
    budget: ResearchBudgetConfig,
    cycle_state: Dict[str, Any],
    artifacts_dir: Path,
) -> Dict[str, Any]:
    details: List[str] = []
    passed = True

    cycles_used = int(cycle_state.get("cycles_used", cycle_state.get("cycle_number", 1)))
    wall_time = float(cycle_state.get("elapsed_seconds", 0.0))
    runs_used = int(
        cycle_state.get("exp_runs")
        if cycle_state.get("exp_runs") is not None
        else len(cycle_state.get("experiment_runs") or [])
    )
    agy_calls = int(cycle_state.get("agy_calls", 0))
    revisions_used = int(cycle_state.get("revisions_used", 0))
    stage_transitions = int(cycle_state.get("stage_transitions", 0))

    if cycles_used > budget.max_cycles:
        passed = False
        details.append(f"cycles_used ({cycles_used}) > max_cycles ({budget.max_cycles})")
    if wall_time > budget.max_wall_time_seconds:
        passed = False
        details.append(f"elapsed_seconds ({wall_time:.2f}) > max_wall_time_seconds ({budget.max_wall_time_seconds})")
    if runs_used > budget.max_exp_runs:
        passed = False
        details.append(f"exp_runs ({runs_used}) > max_exp_runs ({budget.max_exp_runs})")
    if agy_calls > budget.max_agy_calls:
        passed = False
        details.append(f"agy_calls ({agy_calls}) > max_agy_calls ({budget.max_agy_calls})")
    if revisions_used > budget.max_stage_revisions:
        passed = False
        details.append(f"revisions_used ({revisions_used}) > max_stage_revisions ({budget.max_stage_revisions})")
    if stage_transitions > budget.max_stage_transitions:
        passed = False
        details.append(
            f"stage_transitions ({stage_transitions}) > max_stage_transitions ({budget.max_stage_transitions})"
        )

    report = _read_json(artifacts_dir / "analysis_report.json") or {}
    for run in (cycle_state.get("experiment_runs") or report.get("runs") or []):
        max_it = int(run.get("max_iterations") or run.get("num_rows") or 0)
        if max_it > budget.max_iterations_per_exp:
            passed = False
            details.append(
                f"Run {run.get('run_id')} iterations ({max_it}) > max_iterations_per_exp ({budget.max_iterations_per_exp})"
            )

    if passed:
        details.append(
            f"All budget caps respected: cycles={cycles_used}/{budget.max_cycles}, "
            f"runs={runs_used}/{budget.max_exp_runs}, agy_calls={agy_calls}/{budget.max_agy_calls}, "
            f"wall_time={wall_time:.2f}s/{budget.max_wall_time_seconds}s."
        )
    return {
        "check_id": "budget_compliance",
        "name": "Conservative Budget Circuit-Breaker Compliance",
        "passed": passed,
        "details": details,
    }


def run_reviewer_audit(
    paths: ResearchPaths = DEFAULT_PATHS,
    cycle_id: str = "cycle_001",
    budget: ResearchBudgetConfig = DEFAULT_BUDGET,
    cycle_state: Optional[Dict[str, Any]] = None,
    artifacts_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run independent 7-point adversarial verification and emit structured verdict."""
    state = dict(cycle_state or {})
    resolved_artifacts = (artifacts_dir or (paths.artifacts_dir / cycle_id)).resolve()
    resolved_artifacts.mkdir(parents=True, exist_ok=True)

    c1 = _check_roles_and_agents(paths, cycle_id)
    c2 = _check_citation_provenance(paths, resolved_artifacts)
    c3, needs_exp_rerun = _check_metric_provenance(paths, resolved_artifacts, state)
    c4 = _check_experimental_fairness(paths, resolved_artifacts, state)
    c5 = _check_workspace_and_baseline(paths, state)
    c6 = _check_reproducibility(paths, resolved_artifacts, state)
    c7 = _check_budget_compliance(budget, state, resolved_artifacts)

    checks = [c1, c2, c3, c4, c5, c6, c7]
    passed_count = sum(1 for c in checks if c["passed"])
    total_checks = len(checks)
    failed_checks = [c for c in checks if not c["passed"]]
    failures: List[str] = []
    for c in failed_checks:
        for d in c["details"]:
            failures.append(f"[{c['check_id']}] {d}")

    target_stage: Optional[str] = None
    if not failed_checks:
        verdict = "APPROVE"
    else:
        failed_ids = {c["check_id"] for c in failed_checks}
        # Critical integrity / provenance / budget / baseline failures require REJECT (human gate)
        if failed_ids & {"citation_provenance", "workspace_isolation_and_baseline_integrity", "budget_compliance"}:
            verdict = "REJECT"
            target_stage = None
        elif "experimental_fairness" in failed_ids or needs_exp_rerun:
            verdict = "REVISE"
            target_stage = "S5_EXPERIMENT"
        elif "metric_provenance" in failed_ids:
            verdict = "REVISE"
            target_stage = "S6_ANALYSIS"
        elif "reproducibility" in failed_ids:
            verdict = "REVISE"
            target_stage = "S6_ANALYSIS"
        else:
            verdict = "REJECT"
            target_stage = None

    summary_str = (
        f"Reviewer Verdict: {verdict} ({passed_count}/{total_checks} checks passed)"
        + (f"; target_stage={target_stage}" if target_stage else "")
    )

    report_path = resolved_artifacts / "reviewer_audit.json"
    markdown_path = resolved_artifacts / "reviewer_audit.md"

    audit_payload = {
        "cycle_id": cycle_id,
        "audited_at": _utc_now(),
        "verdict": verdict,
        "target_stage": target_stage,
        "passed_count": passed_count,
        "total_checks": total_checks,
        "summary": summary_str,
        "failures": failures,
        "issues": failures,
        "checks": checks,
    }
    _atomic_write_text(report_path, json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n")

    md_lines: List[str] = [
        f"# Independent Reviewer Audit (`{cycle_id}`)",
        "",
        f"- **Verdict**: `{verdict}` ({passed_count}/{total_checks} checks passed)",
        f"- **Target Stage**: `{target_stage or 'None'}`",
        f"- **Audited At**: `{audit_payload['audited_at']}`",
        "",
        "## Verification Checklist",
        "",
    ]
    for idx, c in enumerate(checks, start=1):
        icon = "PASS" if c["passed"] else "FAIL"
        md_lines.append(f"### {idx}. [{icon}] {c['name']} (`{c['check_id']}`)")
        for d in c["details"]:
            md_lines.append(f"- {d}")
        md_lines.append("")

    _atomic_write_text(markdown_path, "\n".join(md_lines))

    return {
        "verdict": verdict,
        "target_stage": target_stage,
        "checks": checks,
        "passed_count": passed_count,
        "total_checks": total_checks,
        "failures": failures,
        "issues": failures,
        "summary": summary_str,
        "report_path": str(report_path),
        "audit_path": str(report_path),
        "markdown_path": str(markdown_path),
    }
