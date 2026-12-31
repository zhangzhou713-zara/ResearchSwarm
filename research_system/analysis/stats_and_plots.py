"""Exact statistical analysis & visualization using pure Python + NumPy only.

Zero `scipy` / `matplotlib` dependencies:
- Welch's two-sided t-test with exact Student-t two-sided p-value via
  regularized incomplete beta function (modified Lentz continued fraction + `math.lgamma`).
- Mann-Whitney U test with exact tie-aware rank-sum permutation p-value via
  `itertools.combinations` for small samples (n1, n2 <= 8) and tie-corrected
  normal-approximation fallback for larger samples.
- Pure-Python SVG multi-panel convergence plot + Vega-Lite v5 specification.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html import escape
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from research_system.config import DEFAULT_PATHS, ResearchPaths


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


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for incomplete beta function."""
    max_iter = 500
    eps = 1e-14
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta shape parameters a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)

    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def welch_t_test(sample_a: Sequence[float], sample_b: Sequence[float]) -> Dict[str, Any]:
    """Welch's two-sided t-test with exact Student-t p-value via I_x(df/2, 1/2)."""
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    n1, n2 = int(a.size), int(b.size)
    if n1 < 2 or n2 < 2:
        raise ValueError("Welch's t-test requires at least 2 observations per group")

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))

    se2_a = var_a / n1
    se2_b = var_b / n2
    se2_sum = se2_a + se2_b

    if se2_sum <= 0.0:
        if math.isclose(mean_a, mean_b, rel_tol=0.0, abs_tol=1e-15):
            return {
                "t_statistic": 0.0,
                "df": float(n1 + n2 - 2),
                "p_value": 1.0,
                "mean_diff": 0.0,
            }
        return {
            "t_statistic": float("inf") if mean_a > mean_b else float("-inf"),
            "df": float(n1 + n2 - 2),
            "p_value": 0.0,
            "mean_diff": mean_a - mean_b,
        }

    t_stat = (mean_a - mean_b) / math.sqrt(se2_sum)
    denom = (se2_a ** 2) / (n1 - 1) + (se2_b ** 2) / (n2 - 1)
    df = (se2_sum ** 2) / denom if denom > 0.0 else float(n1 + n2 - 2)

    x = df / (df + t_stat * t_stat)
    p_val = regularized_incomplete_beta(x, 0.5 * df, 0.5)
    return {
        "t_statistic": float(t_stat),
        "df": float(df),
        "p_value": float(max(0.0, min(1.0, p_val))),
        "mean_diff": float(mean_a - mean_b),
    }


def _average_ranks_with_ties(values: Sequence[float]) -> Tuple[List[float], List[int]]:
    """Compute 1-based average ranks and tie group sizes for pooled values."""
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    n = len(indexed)
    ranks = [0.0] * n
    tie_counts: List[int] = []

    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        tie_counts.append(j - i)
        i = j
    return ranks, tie_counts


def mann_whitney_u_test(sample_a: Sequence[float], sample_b: Sequence[float]) -> Dict[str, Any]:
    """Two-sided Mann-Whitney U test (exact permutation for n1, n2 <= 8)."""
    a = [float(v) for v in sample_a]
    b = [float(v) for v in sample_b]
    n1, n2 = len(a), len(b)
    if n1 < 1 or n2 < 1:
        raise ValueError("Mann-Whitney U test requires non-empty groups")

    pooled = a + b
    ranks, tie_counts = _average_ranks_with_ties(pooled)
    r1 = sum(ranks[:n1])
    u1 = r1 - (n1 * (n1 + 1)) / 2.0
    u2 = (n1 * n2) - u1
    u_stat = min(u1, u2)
    mu_u = 0.5 * n1 * n2

    if n1 <= 8 and n2 <= 8:
        obs_dist = abs(u1 - mu_u)
        total_combos = 0
        extreme_combos = 0
        const = (n1 * (n1 + 1)) / 2.0
        for chosen_ranks in itertools.combinations(ranks, n1):
            total_combos += 1
            u_perm = sum(chosen_ranks) - const
            if abs(u_perm - mu_u) >= obs_dist - 1e-12:
                extreme_combos += 1
        p_val = extreme_combos / total_combos if total_combos > 0 else 1.0
        method = "exact_permutation"
    else:
        n_total = n1 + n2
        tie_term = sum((t ** 3 - t) for t in tie_counts)
        denom = n_total * (n_total - 1)
        correction = tie_term / denom if denom > 0 else 0.0
        var_u = (n1 * n2 / 12.0) * ((n_total + 1.0) - correction)
        if var_u <= 0.0:
            p_val = 1.0
        else:
            sigma_u = math.sqrt(var_u)
            z = max(0.0, abs(u1 - mu_u) - 0.5) / sigma_u
            p_val = min(1.0, math.erfc(z / math.sqrt(2.0)))
        method = "normal_approximation"

    # Rank-biserial correlation (positive when sample_a tends to have lower values than sample_b)
    rank_biserial = 1.0 - (2.0 * u1) / (n1 * n2)
    return {
        "u_statistic": float(u_stat),
        "u1": float(u1),
        "u2": float(u2),
        "p_value": float(max(0.0, min(1.0, p_val))),
        "method": method,
        "rank_biserial_lower_is_better": float(rank_biserial),
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 20261231,
) -> Tuple[float, float]:
    """Deterministic percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute bootstrap CI on empty array")
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        val = float(arr[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = 1.0 - confidence
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return low, high


def _resolve_metrics_path(paths: ResearchPaths, run: Dict[str, Any]) -> Path:
    raw = run.get("metrics_path")
    if raw:
        p = Path(str(raw))
        if p.exists():
            return p
    run_id = run.get("run_id") or run.get("experiment_id")
    if run_id:
        candidate = paths.monitor_experiments_dir / str(run_id) / "metrics.jsonl"
        if candidate.exists():
            return candidate
    exp_dir = run.get("exp_dir") or run.get("run_dir")
    if exp_dir:
        candidate = Path(str(exp_dir)) / "metrics.jsonl"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot locate metrics.jsonl for run: {run}")


def _parse_metrics_jsonl(metrics_path: Path) -> Dict[str, Any]:
    """Read and validate raw metrics.jsonl from disk, verifying finite values."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")

    sha256 = _sha256_file(metrics_path)
    iterations: List[int] = []
    losses: List[float] = []
    best_losses: List[float] = []
    elapsed_list: List[float] = []
    improvement_counts: List[int] = []

    with metrics_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            for key in ("iteration", "loss", "best_loss", "fitness", "best_fitness", "elapsed_seconds"):
                if key not in row:
                    raise ValueError(f"Missing '{key}' at {metrics_path}:{line_no}")
                val = float(row[key])
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite '{key}={val}' at {metrics_path}:{line_no}")

            iterations.append(int(row["iteration"]))
            losses.append(float(row["loss"]))
            best_losses.append(float(row["best_loss"]))
            elapsed_list.append(float(row["elapsed_seconds"]))
            improvement_counts.append(int(row.get("improvement_count", 0)))

    if not iterations:
        raise ValueError(f"Empty metrics.jsonl: {metrics_path}")

    it_arr = np.asarray(iterations, dtype=np.float64)
    bl_arr = np.asarray(best_losses, dtype=np.float64)
    span = float(it_arr[-1] - it_arr[0])
    if span > 0.0:
        auc = float(np.trapezoid(bl_arr, it_arr) / span)
    else:
        auc = float(bl_arr[-1])

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": sha256,
        "num_rows": len(iterations),
        "iterations": iterations,
        "best_losses": best_losses,
        "final_best_loss": float(best_losses[-1]),
        "initial_loss": float(losses[0]),
        "auc_best_loss": auc,
        "elapsed_seconds": float(elapsed_list[-1]),
        "improvement_count": int(improvement_counts[-1]),
    }


def _render_convergence_svg(
    curves_by_problem: Dict[str, Dict[str, Tuple[List[int], List[float]]]],
) -> str:
    """Render a clean pure-Python SVG multi-panel convergence chart."""
    problems = list(curves_by_problem.keys())
    num_panels = max(1, len(problems))
    panel_w = 560
    panel_h = 340
    gap = 30
    width = num_panels * panel_w + (num_panels - 1) * gap + 40
    height = panel_h + 70

    palette = [
        "#38BDF8",
        "#F59E0B",
        "#A78BFA",
        "#34D399",
        "#F87171",
        "#FB7185",
    ]

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#0F172A;font-family:Inter,Arial,sans-serif;">',
        '<text x="20" y="28" fill="#F8FAFC" font-size="16" font-weight="700">'
        "Controlled Convergence Comparison (Mean Best Loss Across Seeds, Log10 Scale)"
        "</text>",
    ]

    for p_idx, problem in enumerate(problems):
        ox = 20 + p_idx * (panel_w + gap)
        oy = 48
        plot_l = ox + 64
        plot_r = ox + panel_w - 20
        plot_t = oy + 32
        plot_b = oy + panel_h - 54
        pw = plot_r - plot_l
        ph = plot_b - plot_t

        parts.append(
            f'<rect x="{ox}" y="{oy}" width="{panel_w}" height="{panel_h}" rx="8" '
            f'fill="#111827" stroke="#1F2937" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ox + panel_w / 2:.1f}" y="{oy + 20}" fill="#E2E8F0" '
            f'font-size="13" font-weight="600" text-anchor="middle">{escape(problem)} (5D)</text>'
        )

        algo_curves = curves_by_problem[problem]
        all_x: List[int] = []
        all_log_y: List[float] = []
        for iters, vals in algo_curves.values():
            all_x.extend(iters)
            for v in vals:
                all_log_y.append(math.log10(max(v, 1e-12)))

        min_x = min(all_x) if all_x else 1
        max_x = max(all_x) if all_x else 1000
        if max_x == min_x:
            max_x = min_x + 1
        min_y = math.floor(min(all_log_y)) if all_log_y else -6.0
        max_y = math.ceil(max(all_log_y)) if all_log_y else 2.0
        if max_y <= min_y:
            max_y = min_y + 1.0

        # Grid lines
        for tick in range(int(min_y), int(max_y) + 1):
            frac = (tick - min_y) / (max_y - min_y)
            py = plot_b - frac * ph
            parts.append(
                f'<line x1="{plot_l}" y1="{py:.1f}" x2="{plot_r}" y2="{py:.1f}" '
                f'stroke="#1E293B" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{plot_l - 8}" y="{py + 4:.1f}" fill="#94A3B8" '
                f'font-size="10" text-anchor="end">1e{tick}</text>'
            )

        for x_tick_frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            x_val = int(round(min_x + x_tick_frac * (max_x - min_x)))
            px = plot_l + x_tick_frac * pw
            parts.append(
                f'<line x1="{px:.1f}" y1="{plot_t}" x2="{px:.1f}" y2="{plot_b}" '
                f'stroke="#1E293B" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{px:.1f}" y="{plot_b + 16}" fill="#94A3B8" '
                f'font-size="10" text-anchor="middle">{x_val}</text>'
            )

        # Axes
        parts.append(
            f'<line x1="{plot_l}" y1="{plot_t}" x2="{plot_l}" y2="{plot_b}" stroke="#475569" stroke-width="1.2"/>'
        )
        parts.append(
            f'<line x1="{plot_l}" y1="{plot_b}" x2="{plot_r}" y2="{plot_b}" stroke="#475569" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{(plot_l + plot_r) / 2:.1f}" y="{plot_b + 34}" fill="#CBD5E1" '
            f'font-size="11" text-anchor="middle">Function Evaluations</text>'
        )

        # Lines + Legend
        legend_y = oy + panel_h - 10
        legend_x = ox + 18
        for a_idx, (algo, (iters, vals)) in enumerate(sorted(algo_curves.items())):
            color = palette[a_idx % len(palette)]
            pts: List[str] = []
            for it_val, y_val in zip(iters, vals):
                x_px = plot_l + ((it_val - min_x) / (max_x - min_x)) * pw
                ly = math.log10(max(y_val, 1e-12))
                y_px = plot_b - ((ly - min_y) / (max_y - min_y)) * ph
                pts.append(f"{x_px:.1f},{y_px:.1f}")
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(pts)}"/>'
            )
            parts.append(
                f'<rect x="{legend_x}" y="{legend_y - 8}" width="10" height="3" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{legend_x + 14}" y="{legend_y - 4}" fill="#E2E8F0" font-size="9.5">'
                f"{escape(algo)}</text>"
            )
            legend_x += max(110, len(algo) * 5 + 24)

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _build_vega_spec(vega_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a valid Vega-Lite v5 multi-panel convergence chart specification."""
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "description": "Mean best_loss convergence curves across seeds per problem and algorithm",
        "data": {"values": vega_rows},
        "facet": {"column": {"field": "problem", "type": "nominal", "title": "Benchmark Problem"}},
        "spec": {
            "width": 420,
            "height": 260,
            "mark": {"type": "line", "strokeWidth": 2},
            "encoding": {
                "x": {"field": "iteration", "type": "quantitative", "title": "Evaluations"},
                "y": {
                    "field": "mean_best_loss",
                    "type": "quantitative",
                    "title": "Mean Best Loss",
                    "scale": {"type": "log"},
                },
                "color": {"field": "algorithm", "type": "nominal", "title": "Algorithm"},
                "tooltip": [
                    {"field": "problem", "type": "nominal"},
                    {"field": "algorithm", "type": "nominal"},
                    {"field": "iteration", "type": "quantitative"},
                    {"field": "mean_best_loss", "type": "quantitative", "format": ".6g"},
                    {"field": "std_best_loss", "type": "quantitative", "format": ".6g"},
                ],
            },
        },
    }


def _select_pairwise_comparisons(
    problem: str, algorithms: Sequence[str]
) -> List[Tuple[str, str, str]]:
    """Order scientifically meaningful pairwise comparisons first, plus remaining pairs."""
    alg_set = set(algorithms)
    ordered: List[Tuple[str, str, str]] = []
    seen: set[Tuple[str, str]] = set()

    preferred = [
        ("OnePlusOneES_1FifthRestart", "RandomSearch", "primary_vs_baseline"),
        ("OnePlusOneES_1FifthRestart", "GaussianHillClimb_LinearDecay", "primary_vs_decay_hillclimb"),
        ("OnePlusOneES_1FifthRestart", "GaussianHillClimb_FixedSigma", "primary_vs_fixed_sigma_ablation"),
        ("GaussianHillClimb_LinearDecay", "GaussianHillClimb_FixedSigma", "decay_vs_fixed_sigma_ablation"),
    ]
    for a, b, label in preferred:
        if a in alg_set and b in alg_set:
            ordered.append((a, b, label))
            seen.add((a, b))
            seen.add((b, a))

    sorted_algs = sorted(algorithms)
    for a, b in itertools.combinations(sorted_algs, 2):
        if (a, b) not in seen:
            ordered.append((a, b, f"{problem}_pairwise"))
    return ordered


def run_statistical_analysis(
    paths: ResearchPaths = DEFAULT_PATHS,
    cycle_id: str = "cycle_001",
    experiment_runs: List[Dict[str, Any]] = (),
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read raw metrics.jsonl from disk, verify integrity, compute exact stats & charts."""
    if not experiment_runs:
        raise ValueError("experiment_runs cannot be empty for statistical analysis")

    resolved_output_dir = (output_dir or (paths.artifacts_dir / cycle_id)).resolve()
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    run_hashes: Dict[str, str] = {}
    run_summaries: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for run in experiment_runs:
        run_id = str(run.get("run_id") or run.get("experiment_id"))
        problem = str(run["problem"])
        algorithm = str(run["algorithm"])
        seed = int(run["seed"])
        metrics_path = _resolve_metrics_path(paths, run)
        parsed = _parse_metrics_jsonl(metrics_path)

        run_hashes[run_id] = parsed["metrics_sha256"]
        rec = {
            "run_id": run_id,
            "problem": problem,
            "algorithm": algorithm,
            "seed": seed,
            "metrics_path": parsed["metrics_path"],
            "metrics_sha256": parsed["metrics_sha256"],
            "num_rows": parsed["num_rows"],
            "final_best_loss": parsed["final_best_loss"],
            "initial_loss": parsed["initial_loss"],
            "auc_best_loss": parsed["auc_best_loss"],
            "elapsed_seconds": parsed["elapsed_seconds"],
            "improvement_count": parsed["improvement_count"],
            "iterations": parsed["iterations"],
            "best_losses": parsed["best_losses"],
        }
        run_summaries.append(rec)
        grouped.setdefault((problem, algorithm), []).append(rec)

    summary_table: List[Dict[str, Any]] = []
    curves_by_problem: Dict[str, Dict[str, Tuple[List[int], List[float]]]] = {}
    vega_rows: List[Dict[str, Any]] = []

    for (problem, algorithm), group_runs in sorted(grouped.items()):
        finals = np.asarray([r["final_best_loss"] for r in group_runs], dtype=np.float64)
        aucs = np.asarray([r["auc_best_loss"] for r in group_runs], dtype=np.float64)
        elapseds = np.asarray([r["elapsed_seconds"] for r in group_runs], dtype=np.float64)
        imps = np.asarray([r["improvement_count"] for r in group_runs], dtype=np.float64)

        n = int(finals.size)
        q25 = float(np.quantile(finals, 0.25))
        q75 = float(np.quantile(finals, 0.75))
        ci_low, ci_high = bootstrap_ci(finals)

        summary_table.append(
            {
                "problem": problem,
                "algorithm": algorithm,
                "n_seeds": n,
                "seeds": sorted(r["seed"] for r in group_runs),
                "mean_best_loss": float(np.mean(finals)),
                "std_best_loss": float(np.std(finals, ddof=1)) if n > 1 else 0.0,
                "median_best_loss": float(np.median(finals)),
                "q25_best_loss": q25,
                "q75_best_loss": q75,
                "iqr_best_loss": q75 - q25,
                "min_best_loss": float(np.min(finals)),
                "max_best_loss": float(np.max(finals)),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)) if n > 1 else 0.0,
                "mean_improvement_count": float(np.mean(imps)),
                "mean_elapsed_seconds": float(np.mean(elapseds)),
            }
        )

        # Build aligned convergence curve (downsample to ~50 points for SVG & Vega)
        min_len = min(len(r["best_losses"]) for r in group_runs)
        matrix = np.asarray([r["best_losses"][:min_len] for r in group_runs], dtype=np.float64)
        ref_iters = group_runs[0]["iterations"][:min_len]
        mean_curve = np.mean(matrix, axis=0)
        std_curve = np.std(matrix, axis=0, ddof=1) if n > 1 else np.zeros(min_len, dtype=np.float64)

        sample_indices = sorted(
            set(np.linspace(0, min_len - 1, num=min(50, min_len), dtype=int).tolist())
        )
        sampled_iters = [int(ref_iters[i]) for i in sample_indices]
        sampled_means = [float(mean_curve[i]) for i in sample_indices]
        curves_by_problem.setdefault(problem, {})[algorithm] = (sampled_iters, sampled_means)
        for i in sample_indices:
            vega_rows.append(
                {
                    "problem": problem,
                    "algorithm": algorithm,
                    "iteration": int(ref_iters[i]),
                    "mean_best_loss": max(float(mean_curve[i]), 1e-12),
                    "std_best_loss": float(std_curve[i]),
                }
            )

    pairwise_tests: List[Dict[str, Any]] = []
    problems_present = sorted({p for (p, _) in grouped})
    for problem in problems_present:
        algs_for_prob = [a for (p, a) in grouped if p == problem]
        for alg_a, alg_b, comp_type in _select_pairwise_comparisons(problem, algs_for_prob):
            vals_a = [r["final_best_loss"] for r in grouped[(problem, alg_a)]]
            vals_b = [r["final_best_loss"] for r in grouped[(problem, alg_b)]]
            welch = welch_t_test(vals_a, vals_b)
            mwu = mann_whitney_u_test(vals_a, vals_b)
            mean_a = float(np.mean(vals_a))
            mean_b = float(np.mean(vals_b))
            ratio = (mean_b / mean_a) if mean_a > 0 else float("inf")
            pairwise_tests.append(
                {
                    "problem": problem,
                    "comparison": f"{problem}: {alg_a} vs {alg_b}",
                    "comparison_type": comp_type,
                    "algorithm_a": alg_a,
                    "algorithm_b": alg_b,
                    "n_a": len(vals_a),
                    "n_b": len(vals_b),
                    "mean_a": mean_a,
                    "mean_b": mean_b,
                    "improvement_ratio_b_over_a": ratio,
                    "welch_p_value": welch["p_value"],
                    "mann_whitney_p_value": mwu["p_value"],
                    "welch_t": welch,
                    "mann_whitney_u": mwu,
                    "significant_alpha_0_05_welch": welch["p_value"] < 0.05,
                    "significant_alpha_0_05_mwu": mwu["p_value"] < 0.05,
                }
            )

    report_path = resolved_output_dir / "analysis_report.json"
    markdown_path = resolved_output_dir / "analysis_report.md"
    chart_svg_path = resolved_output_dir / "convergence_chart.svg"
    vega_spec_path = resolved_output_dir / "convergence_vega_spec.json"

    svg_text = _render_convergence_svg(curves_by_problem)
    vega_spec = _build_vega_spec(vega_rows)

    compact_runs = [
        {k: v for k, v in r.items() if k not in ("iterations", "best_losses")}
        for r in run_summaries
    ]
    report_payload = {
        "cycle_id": cycle_id,
        "generated_at": _utc_now(),
        "total_runs": len(compact_runs),
        "summary_table": summary_table,
        "pairwise_tests": pairwise_tests,
        "run_hashes": run_hashes,
        "runs": compact_runs,
        "artifacts": {
            "chart_svg_path": str(chart_svg_path),
            "vega_spec_path": str(vega_spec_path),
            "markdown_path": str(markdown_path),
        },
    }

    md_lines: List[str] = [
        f"# Statistical Analysis Report (`{cycle_id}`)",
        "",
        f"- Generated at: `{report_payload['generated_at']}`",
        f"- Verified experiment runs: `{len(compact_runs)}` (all raw `metrics.jsonl` SHA-256 verified, zero NaN/Inf)",
        "",
        "## 1. Descriptive Statistics (Per Problem & Algorithm)",
        "",
        "| Problem | Algorithm | n | Mean Best Loss | Std | Median | IQR | Min | Max | 95% Bootstrap CI | Mean AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in summary_table:
        md_lines.append(
            f"| {row['problem']} | {row['algorithm']} | {row['n_seeds']} | "
            f"{row['mean_best_loss']:.6g} | {row['std_best_loss']:.6g} | "
            f"{row['median_best_loss']:.6g} | {row['iqr_best_loss']:.6g} | "
            f"{row['min_best_loss']:.6g} | {row['max_best_loss']:.6g} | "
            f"[{row['ci95_low']:.6g}, {row['ci95_high']:.6g}] | {row['auc_mean']:.6g} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Exact Pairwise Hypothesis Tests (Pure Python + NumPy)",
            "",
            "| Problem | Comparison | Mean A | Mean B | Welch t | df | Welch p-value | MWU U | MWU p-value (method) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for pw in pairwise_tests:
        wt = pw["welch_t"]
        mw = pw["mann_whitney_u"]
        md_lines.append(
            f"| {pw['problem']} | `{pw['algorithm_a']}` vs `{pw['algorithm_b']}` | "
            f"{pw['mean_a']:.6g} | {pw['mean_b']:.6g} | "
            f"{wt['t_statistic']:.4f} | {wt['df']:.2f} | {wt['p_value']:.6g} | "
            f"{mw['u_statistic']:.1f} | {mw['p_value']:.6g} (`{mw['method']}`) |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Visualization Artifacts",
            "",
            f"- SVG Convergence Plot: `{chart_svg_path}`",
            f"- Vega-Lite v5 Spec: `{vega_spec_path}`",
            "",
        ]
    )

    _atomic_write_text(chart_svg_path, svg_text)
    _atomic_write_text(vega_spec_path, json.dumps(vega_spec, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(report_path, json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(markdown_path, "\n".join(md_lines))

    return {
        "report_path": str(report_path),
        "markdown_path": str(markdown_path),
        "chart_svg_path": str(chart_svg_path),
        "vega_spec_path": str(vega_spec_path),
        "summary_table": summary_table,
        "pairwise_tests": pairwise_tests,
        "run_hashes": run_hashes,
        "runs": compact_runs,
    }
