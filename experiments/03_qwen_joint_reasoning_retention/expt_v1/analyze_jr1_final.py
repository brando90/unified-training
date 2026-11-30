#!/usr/bin/env python3
"""Verify, analyze, and plot final Sherlock H100 results for Exp 03 (37 cells) and Exp 04 (6 cells)."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
EXP03 = REPO / "experiments/03_qwen_joint_reasoning_retention"
EXP04 = REPO / "experiments/04_qwen_matched_exposure_schedules"
COLLECT_PATH = EXP03 / "collect/cell_summaries_final.json"
PROTOCOL_CFG_DIR = EXP03 / "expt_v1/jr1/configs/protocol_v1"

EXPECTED_COLLECT_SHA256 = "b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816"
EXPECTED_CODE_COMMIT = "22e2a426a4bd40fa83e825f0b0d498af9a300ba0"
EXPECTED_BASE_SAFETENSORS_SHA = "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"
EXPECTED_SCHEDULE04_SHA = "db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"
EXPECTED_CONFIG_SHAS = {
    "sequential": "de40fef6b8a8128b3e29edcde135f962b266d04f3587e272dac5b2d0e5a6a0b4",
    "replay": "f549204deb87b00538776c8937ff7340c21aabf43fbdd40394d275bde46c8078",
    "fixed_joint": "882b23181691f5f96b4a292048dec8434ec56a098bda92312d29e79e117ff4ba",
    "smooth_joint": "b2579321b04afb1aeba9dfc6a325da07b20095ed73fd1298bd8bc0f20549c6e2",
    "aioli": "122de18e455d6a1af39808340047e51f0b4e1ab479c1bf3743d9fd3b5ab2fcbc",
    "jr1": "00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05",
}
METHODS_03 = ("sequential", "replay", "fixed_joint", "smooth_joint", "aioli", "jr1")
SEEDS_03 = (1101, 1102, 1103, 1104, 1105, 1106)
ORDERS_04 = ("interleaved", "stage_sorted")
SEEDS_04 = (1101, 1102, 1103)
METRICS = ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "wikitext_bpb", "pref", "lc_gsm8k_auc", "lc_mmlu_auc")
FULL_DENOMS = {"gsm8k": 1319, "math500": 500, "mmlu": 14042, "arc_easy": 2376, "wikitext": 62, "pref": 1985}
LC_DENOMS = {"lc_gsm8k": 256, "lc_mmlu": 512}
LC_CKPTS = ("000", "025", "050", "075", "100")
OBJECTIVES = ("pt", "sft", "dpo", "rl")
BASE_CONTRAST_KEYS = ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "pref")
PLOT_LABELS = {
    "sequential": "Sequential", "replay": "Seq+Replay", "fixed_joint": "Fixed Joint",
    "smooth_joint": "Smooth Joint", "aioli": "Aioli", "jr1": "J-R1",
}
PLOT_COLORS = {
    "sequential": "#64748b", "replay": "#0284c7", "fixed_joint": "#16a34a",
    "smooth_joint": "#9333ea", "aioli": "#ea580c", "jr1": "#dc2626",
}


def mean(xs: list[float]) -> float:
    if not xs:
        raise ValueError("mean() requires at least one observation")
    return sum(xs) / len(xs)


def sample_sd(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def t_interval(xs: list[float], confidence: float = 0.95) -> dict[str, float]:
    n = len(xs)
    if n < 2:
        raise ValueError(f"t_interval() requires at least 2 observations, got {n}")
    m = mean(xs)
    sd = sample_sd(xs)
    se = sd / math.sqrt(n)
    half = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1)) * se
    return {"n": n, "mean": m, "sd": sd, "se": se, "ci_lo": m - half, "ci_hi": m + half}


def exact_sign_flip_pvalue(diffs: list[float]) -> float:
    """Two-sided exact paired sign-flip p-value under the zero-effect null."""
    n = len(diffs)
    observed = abs(sum(diffs))
    scale = max([observed, *(abs(d) for d in diffs), 1.0])
    tol = 1e-12 * scale
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(sum(s * d for s, d in zip(signs, diffs))) >= observed - tol:
            extreme += 1
    return extreme / (2 ** n)


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (center - half, center + half)


def trapezoid_auc(ys: list[float]) -> float:
    assert len(ys) == 5
    return (0.5 * ys[0] + ys[1] + ys[2] + ys[3] + 0.5 * ys[4]) / 4.0


def _check_eval_block(summary: dict[str, Any], denoms: dict[str, int], cell_name: str, label: str) -> None:
    assert summary["complete"] is True, f"{cell_name} {label} incomplete"
    assert summary["backend"] == "hf", f"{cell_name} {label} backend {summary['backend']}"
    for k, exp_n in denoms.items():
        b = summary[k]
        assert b["complete"] is True, f"{cell_name} {label} {k} incomplete"
        expected_val = None if k in ("wikitext", "pref") else exp_n
        assert b["expected_n"] == expected_val and b["n"] == exp_n


def _check_cell_receipt(cell: dict[str, Any], name: str, is_exp03: bool) -> int:
    assert cell["cell_done"], f"{name} CELL_DONE missing"
    rec = cell["receipt"]
    assert rec["status"] == "complete", f"{name} status={rec['status']}"
    assert cell["env"]["gpu_sku_requested"] == "H100_SXM5" and cell["env"]["gpu_sku_match"] is True
    assert cell["env"]["code_commit"] == EXPECTED_CODE_COMMIT
    assert rec["versions"]["repo_head"] in (None, EXPECTED_CODE_COMMIT)
    _check_eval_block(cell["full"], FULL_DENOMS, name, "full_100")
    for ck in LC_CKPTS:
        _check_eval_block(cell["lc"][ck], LC_DENOMS, name, f"lc_{ck}")
    if is_exp03:
        method = name.rsplit("_s", 1)[0]
        assert rec["config_sha256"] == EXPECTED_CONFIG_SHAS[method]
        assert rec["overshoot_bounded"] is True
        return int(rec["work_overshoot"])
    assert rec["config_sha256"] == EXPECTED_CONFIG_SHAS["jr1"]
    assert rec["replay"]["schedule_sha256"] == EXPECTED_SCHEDULE04_SHA
    return 0


def _check_configs_and_base(data: dict[str, Any]) -> None:
    for m, exp_sha in EXPECTED_CONFIG_SHAS.items():
        actual_sha = hashlib.sha256((PROTOCOL_CFG_DIR / f"{m}.json").read_bytes()).hexdigest()
        assert actual_sha == exp_sha, f"frozen config {m}.json sha mismatch: {actual_sha} != {exp_sha}"
    assert data["schedule04_sha256"] == EXPECTED_SCHEDULE04_SHA
    assert data["schedule04_meta"]["record_sha256"] == EXPECTED_SCHEDULE04_SHA
    base = data["exp03"]["base"]
    assert base["cell_done"] and base["env"]["gpu_sku_requested"] == "H100_SXM5"
    assert base["env"]["gpu_sku_match"] is True and base["env"]["code_commit"] == EXPECTED_CODE_COMMIT
    assert base["full"]["ckpt_fingerprint"]["files"]["model.safetensors"] == EXPECTED_BASE_SAFETENSORS_SHA
    _check_eval_block(base["full"], FULL_DENOMS, "base", "full_000")
    _check_eval_block(base["lc"]["000"], LC_DENOMS, "base", "lc_000")


def verify_bundle(data: dict[str, Any], collect_sha256: str | None = None) -> dict[str, Any]:
    """Verify frozen config hashes, H100 receipts, schedules, and complete denominators."""
    if collect_sha256 is not None:
        assert collect_sha256 == EXPECTED_COLLECT_SHA256, f"collect sha mismatch: {collect_sha256}"
    _check_configs_and_base(data)
    expected_03 = ["base"] + [f"{m}_s{s}" for s in SEEDS_03 for m in METHODS_03]
    expected_04 = [f"{o}_s{s}" for s in SEEDS_04 for o in ORDERS_04]
    assert sorted(data["exp03"].keys()) == sorted(expected_03), "Exp 03 cell set mismatch"
    assert sorted(data["exp04"].keys()) == sorted(expected_04), "Exp 04 cell set mismatch"
    overshoots = [_check_cell_receipt(data["exp03"][n], n, True) for n in expected_03 if n != "base"]
    for n in expected_04:
        _check_cell_receipt(data["exp04"][n], n, False)
    return {
        "collect_sha256": collect_sha256 or EXPECTED_COLLECT_SHA256,
        "exp03_cells": len(expected_03), "exp04_cells": len(expected_04),
        "code_commit": EXPECTED_CODE_COMMIT,
        "base_safetensors_sha256": EXPECTED_BASE_SAFETENSORS_SHA,
        "schedule04_sha256": EXPECTED_SCHEDULE04_SHA,
        "gpu_sku": "H100_SXM5", "max_exp03_work_overshoot": max(overshoots), "all_verified": True,
    }


def _extract_rl_and_exposure(rec: dict[str, Any]) -> dict[str, Any]:
    exp = rec.get("exposure") or {}
    rl = exp.get("rl") or {}
    rollouts = rl.get("rollouts")
    rl_groups = rl.get("informative_groups", 0) + rl.get("zero_variance_groups", 0)
    return {
        "updates": {o: exp[o]["updates"] for o in OBJECTIVES} if exp else None,
        "tokens": {o: exp[o]["tokens"] for o in OBJECTIVES} if exp else None,
        "rl_rollouts": rollouts, "rl_gen_tokens": rl.get("generated_tokens"),
        "rl_gen_per_rollout": (rl["generated_tokens"] / rollouts) if rollouts else None,
        "rl_informative_groups": rl.get("informative_groups"),
        "rl_zero_variance_groups": rl.get("zero_variance_groups"),
        "rl_informative_rate": (rl["informative_groups"] / rl_groups) if rl_groups else None,
    }


def extract_cell_metrics(cell: dict[str, Any], is_base: bool = False) -> dict[str, Any]:
    """Flatten endpoint accuracies, LC trajectories, and receipt exposure for one cell."""
    full, lc = cell["full"], cell["lc"]
    ckpts = ["000"] if is_base else LC_CKPTS
    lc_gsm = [lc[ck]["lc_gsm8k"]["acc"] for ck in ckpts]
    lc_mmlu = [lc[ck]["lc_mmlu"]["acc"] for ck in ckpts]
    eval_wall_s = float(full["wall_s"]) + sum(float(lc[ck]["wall_s"]) for ck in ckpts)
    rec = cell.get("receipt") or {}
    train_wall_s = float(rec.get("wall_s", 0.0))
    return {
        "gsm8k": float(full["gsm8k"]["acc"]), "gsm8k_correct": int(full["gsm8k"]["correct"]),
        "math500": float(full["math500"]["acc"]), "math500_correct": int(full["math500"]["correct"]),
        "mmlu": float(full["mmlu"]["acc"]), "mmlu_correct": int(full["mmlu"]["correct"]),
        "arc_easy": float(full["arc_easy"]["acc"]), "arc_easy_correct": int(full["arc_easy"]["correct"]),
        "wikitext_nll": float(full["wikitext"]["nll_per_token"]),
        "wikitext_bpb": float(full["wikitext"]["bits_per_byte"]),
        "pref": float(full["pref"]["acc"]), "pref_correct": int(full["pref"]["correct"]),
        "lc_gsm8k": lc_gsm, "lc_mmlu": lc_mmlu,
        "lc_gsm8k_auc": None if is_base else trapezoid_auc(lc_gsm),
        "lc_mmlu_auc": None if is_base else trapezoid_auc(lc_mmlu),
        "work_total": rec.get("work_total"), "work_by_purpose": rec.get("work_by_purpose"),
        "train_wall_s": train_wall_s, "eval_wall_s": eval_wall_s, "total_wall_s": train_wall_s + eval_wall_s,
        "controller": rec.get("controller"), **_extract_rl_and_exposure(rec),
    }


def _mean_nested(group_cells: list[dict[str, Any]], outer_key: str, inner_keys: tuple[str, ...]) -> dict[str, float]:
    return {k: mean([c[outer_key][k] for c in group_cells]) for k in inner_keys}


def _mean_scalar(group_cells: list[dict[str, Any]], key: str) -> float:
    return mean([c[key] for c in group_cells])


def _aggregate_exposure(group_cells: list[dict[str, Any]], include_purpose: bool) -> dict[str, Any]:
    scalar_keys = (
        "rl_rollouts", "rl_gen_tokens", "rl_gen_per_rollout",
        "rl_informative_groups", "rl_zero_variance_groups", "rl_informative_rate", "work_total",
    )
    out: dict[str, Any] = {
        "updates": _mean_nested(group_cells, "updates", OBJECTIVES),
        "tokens": _mean_nested(group_cells, "tokens", OBJECTIVES),
        **{k: _mean_scalar(group_cells, k) for k in scalar_keys},
        "train_hours": sum(c["train_wall_s"] for c in group_cells) / 3600.0,
        "eval_hours": sum(c["eval_wall_s"] for c in group_cells) / 3600.0,
        "total_hours": sum(c["total_wall_s"] for c in group_cells) / 3600.0,
    }
    if include_purpose:
        for purpose in ("train", "probe", "validation"):
            out[f"work_{purpose}"] = mean([c["work_by_purpose"][purpose] for c in group_cells])
    return out


def _curve_stat(group_cells: list[dict[str, Any]], key: str, fn) -> list[float]:
    return [fn([c[key][idx] for c in group_cells]) for idx in range(5)]


def _summarize_group(cells: dict[str, dict[str, Any]], name: str, seeds: tuple[int, ...],
                     include_purpose: bool, include_mmlu_sd: bool) -> dict[str, Any]:
    group_cells = [cells[f"{name}_s{s}"] for s in seeds]
    entry: dict[str, Any] = {
        "per_seed": {str(s): cells[f"{name}_s{s}"] for s in seeds},
        "metrics": {k: t_interval([c[k] for c in group_cells]) for k in METRICS},
        "lc_gsm8k_curve_mean": _curve_stat(group_cells, "lc_gsm8k", mean),
        "lc_gsm8k_curve_sd": _curve_stat(group_cells, "lc_gsm8k", sample_sd),
        "lc_mmlu_curve_mean": _curve_stat(group_cells, "lc_mmlu", mean),
        "exposure_mean": _aggregate_exposure(group_cells, include_purpose),
    }
    if include_mmlu_sd:
        entry["lc_mmlu_curve_sd"] = _curve_stat(group_cells, "lc_mmlu", sample_sd)
    return entry


def _paired_contrast(cells: dict[str, dict[str, Any]], lhs: str, rhs: str, seeds: tuple[int, ...],
                     descriptive_p: bool, primary_metric: str | None = None, include_sign_flip_key: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in METRICS:
        diffs = [cells[f"{lhs}_s{s}"][k] - cells[f"{rhs}_s{s}"][k] for s in seeds]
        stats_d = t_interval(diffs)
        stats_d["per_seed"] = diffs
        if descriptive_p:
            if include_sign_flip_key:
                stats_d["sign_flip_p"] = exact_sign_flip_pvalue(diffs) if k == primary_metric else None
            stats_d["exact_sign_flip_p_desc"] = exact_sign_flip_pvalue(diffs)
        else:
            stats_d["p_val"] = "n/a"
        out[k] = stats_d
    return out


def _vs_base_contrasts(cells: dict[str, dict[str, Any]], groups: tuple[str, ...], seeds: tuple[int, ...],
                       base_m: dict[str, Any], include_wt_pct: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g in groups:
        out[g] = {}
        for k in BASE_CONTRAST_KEYS:
            diffs = [cells[f"{g}_s{s}"][k] - base_m[k] for s in seeds]
            st = t_interval(diffs)
            st["per_seed"] = diffs
            if include_wt_pct and k == "wikitext_nll":
                st["pct_change"] = t_interval([(cells[f"{g}_s{s}"][k] / base_m[k] - 1.0) * 100.0 for s in seeds])
            out[g][k] = st
    return out


def _compute_practical_criteria(contrasts_vs_base: dict[str, Any], contrasts_vs_seq: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in METHODS_03:
        gsm = contrasts_vs_base[m]["gsm8k"]
        c_gsm = gsm["mean"] >= 0.02 and gsm["ci_lo"] > 0.0
        c_seq = False if m == "sequential" else (
            contrasts_vs_seq[m]["gsm8k"]["mean"] >= 0.02 and contrasts_vs_seq[m]["gsm8k"]["ci_lo"] > 0.0
        )
        c_mmlu = contrasts_vs_base[m]["mmlu"]["ci_lo"] >= -0.01
        c_arc = contrasts_vs_base[m]["arc_easy"]["ci_lo"] >= -0.01
        wt_pct = contrasts_vs_base[m]["wikitext_nll"]["pct_change"]
        c_wt = wt_pct["mean"] <= 2.0 and wt_pct["ci_hi"] <= 2.0
        out[m] = {
            "gsm8k_vs_base_ge_2pp": c_gsm, "gsm8k_vs_seq_ge_2pp": c_seq,
            "mmlu_retention_within_1pp": c_mmlu, "arc_easy_retention_within_1pp": c_arc,
            "wikitext_nll_rise_le_2pct": c_wt, "all_base_criteria_pass": c_gsm and c_mmlu and c_arc and c_wt,
        }
    return out


def _gpu_hours(cells: dict[str, dict[str, Any]], base_eval_s: float = 0.0) -> dict[str, float]:
    train_h = sum(c["train_wall_s"] for c in cells.values()) / 3600.0
    eval_h = (base_eval_s + sum(c["eval_wall_s"] for c in cells.values())) / 3600.0
    return {"train_gpu_hours": train_h, "eval_gpu_hours": eval_h, "total_gpu_hours": train_h + eval_h}


def analyze_exp03(data: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    """Compute paired seed-level statistics and practical criteria for Exp 03 (37 cells)."""
    base_m = extract_cell_metrics(data["exp03"]["base"], is_base=True)
    base_ci = {k: list(wilson_ci(base_m[f"{k}_correct"], FULL_DENOMS[k])) for k in ("gsm8k", "math500", "mmlu", "arc_easy", "pref")}
    cells = {name: extract_cell_metrics(cell) for name, cell in data["exp03"].items() if name != "base"}
    vs_seq = {m: _paired_contrast(cells, m, "sequential", SEEDS_03, True, "gsm8k" if m == "jr1" else None) for m in METHODS_03[1:]}
    jr1_vs_other = {f"jr1_minus_{m}": _paired_contrast(cells, "jr1", m, SEEDS_03, True, include_sign_flip_key=False) for m in METHODS_03[1:-1]}
    vs_base = _vs_base_contrasts(cells, METHODS_03, SEEDS_03, base_m, include_wt_pct=True)
    return {
        "audit": audit, "base": {**base_m, "wilson_ci_95": base_ci},
        "methods": {m: _summarize_group(cells, m, SEEDS_03, True, True) for m in METHODS_03},
        "contrasts_vs_sequential": vs_seq, "contrasts_jr1_vs_other": jr1_vs_other,
        "contrasts_vs_base": vs_base, "practical_criteria": _compute_practical_criteria(vs_base, vs_seq),
        "resources": _gpu_hours(cells, base_m["eval_wall_s"]),
    }


def analyze_exp04(data: dict[str, Any], audit: dict[str, Any], base_m: dict[str, Any]) -> dict[str, Any]:
    """Compute descriptive 3-seed aggregates and paired contrasts for Exp 04 (6 cells)."""
    cells = {name: extract_cell_metrics(cell) for name, cell in data["exp04"].items()}
    return {
        "audit": audit, "schedule04_meta": data["schedule04_meta"],
        "orders": {o: _summarize_group(cells, o, SEEDS_04, False, False) for o in ORDERS_04},
        "interleaved_minus_stage_sorted": _paired_contrast(cells, "interleaved", "stage_sorted", SEEDS_04, False),
        "stage_sorted_minus_interleaved": _paired_contrast(cells, "stage_sorted", "interleaved", SEEDS_04, False),
        "vs_base": _vs_base_contrasts(cells, ORDERS_04, SEEDS_04, base_m, include_wt_pct=False),
        "resources": _gpu_hours(cells),
    }


def _plot_exp03_endpoints(res03: dict[str, Any]) -> Path:
    out1 = EXP03 / "analysis/exp03_endpoints_and_tradeoffs.png"
    out1.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    base = res03["base"]
    ax1.axvline(base["arc_easy"] * 100.0, color="#111827", linestyle="--", linewidth=1.1, label="Untouched Base")
    ax1.axhline(base["gsm8k"] * 100.0, color="#111827", linestyle="--", linewidth=1.1)
    for m in METHODS_03:
        gsm, arc = res03["methods"][m]["metrics"]["gsm8k"], res03["methods"][m]["metrics"]["arc_easy"]
        ax1.errorbar(arc["mean"] * 100.0, gsm["mean"] * 100.0,
                     xerr=(arc["ci_hi"] - arc["mean"]) * 100.0, yerr=(gsm["ci_hi"] - gsm["mean"]) * 100.0,
                     fmt="o", capsize=4, markersize=8, color=PLOT_COLORS[m], label=PLOT_LABELS[m], elinewidth=1.5)
    ax1.set_xlabel("ARC-Easy Test Accuracy (%, n=2,376, mean +/- 95% t-CI, n=6 seeds)")
    ax1.set_ylabel("GSM8K Test Accuracy (%, n=1,319, mean +/- 95% t-CI, n=6 seeds)")
    ax1.set_title("Exp 03: Reasoning vs Retention Trade-off (Qwen2.5-1.5B, H100)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5)

    comp_methods = list(METHODS_03[1:])
    means = [res03["contrasts_vs_sequential"][m]["gsm8k"]["mean"] * 100.0 for m in comp_methods]
    errs = [(res03["contrasts_vs_sequential"][m]["gsm8k"]["ci_hi"] - res03["contrasts_vs_sequential"][m]["gsm8k"]["mean"]) * 100.0 for m in comp_methods]
    ax2.axvline(0.0, color="#111827", linewidth=1.0)
    ax2.axvline(2.0, color="#059669", linestyle="--", linewidth=1.0, label="+2.0 pp practical target")
    ax2.barh(list(range(len(comp_methods))), means, xerr=errs, color=[PLOT_COLORS[m] for m in comp_methods], alpha=0.85, capsize=4, height=0.55)
    ax2.set_yticks(list(range(len(comp_methods))))
    ax2.set_yticklabels([PLOT_LABELS[m] for m in comp_methods])
    ax2.set_xlabel("Paired GSM8K Difference: Method minus Sequential (pp, n=1,319, 95% t-CI, n=6)")
    ax2.set_title("Exp 03: Terminal GSM8K Gain over Sequential")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out1, dpi=300)
    plt.close(fig)
    return out1


def _plot_exp03_curves(res03: dict[str, Any]) -> Path:
    out2 = EXP03 / "analysis/exp03_learning_curves.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    xs = [0, 25, 50, 75, 100]
    for m in METHODS_03:
        ax1.errorbar(xs, [v * 100.0 for v in res03["methods"][m]["lc_gsm8k_curve_mean"]],
                     yerr=[v * 100.0 for v in res03["methods"][m]["lc_gsm8k_curve_sd"]],
                     marker="o", capsize=3, color=PLOT_COLORS[m], label=PLOT_LABELS[m], linewidth=1.8)
        ax2.errorbar(xs, [v * 100.0 for v in res03["methods"][m]["lc_mmlu_curve_mean"]],
                     yerr=[v * 100.0 for v in res03["methods"][m]["lc_mmlu_curve_sd"]],
                     marker="s", capsize=3, color=PLOT_COLORS[m], label=PLOT_LABELS[m], linewidth=1.8)
    for ax, split_lbl, title_lbl in (
        (ax1, "GSM8K LC Subset Accuracy (%, n=256, mean +/- SD, n=6)", "Exp 03: GSM8K Trajectory across Charged Work"),
        (ax2, "MMLU LC Subset Accuracy (%, n=512, mean +/- SD, n=6)", "Exp 03: MMLU Trajectory across Charged Work"),
    ):
        ax.set_xlabel("Charged Training Work (% of W = 3.2e7 forward-equiv tokens)")
        ax.set_ylabel(split_lbl)
        ax.set_title(title_lbl)
        ax.set_xticks(xs)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out2, dpi=300)
    plt.close(fig)
    return out2


def _bar_vals_and_errs(order_metrics: dict[str, Any], benches: list[tuple[str, str]]) -> tuple[list[float], list[float]]:
    vals = [order_metrics[b]["mean"] * 100.0 for b, _ in benches]
    errs = [(order_metrics[b]["ci_hi"] - order_metrics[b]["mean"]) * 100.0 for b, _ in benches]
    return vals, errs


def _plot_exp04_matched(res03: dict[str, Any], res04: dict[str, Any]) -> Path:
    out3 = EXP04 / "analysis/exp04_interleaved_vs_stage_sorted.png"
    out3.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    base = res03["base"]
    benches = [("gsm8k", "GSM8K\n(n=1,319)"), ("math500", "MATH-500\n(n=500)"),
               ("mmlu", "MMLU\n(n=14,042)"), ("arc_easy", "ARC-Easy\n(n=2,376)")]
    x_idx, width = [0, 1, 2, 3], 0.25
    ax1.bar([x - width for x in x_idx], [base[b] * 100.0 for b, _ in benches], width=width, color="#6b7280", label="Untouched Base")
    int_v, int_e = _bar_vals_and_errs(res04["orders"]["interleaved"]["metrics"], benches)
    stg_v, stg_e = _bar_vals_and_errs(res04["orders"]["stage_sorted"]["metrics"], benches)
    ax1.bar(x_idx, int_v, width=width, yerr=int_e, capsize=3, color="#2563eb", label="Interleaved (J-R1 s9001 order)")
    ax1.bar([x + width for x in x_idx], stg_v, width=width, yerr=stg_e, capsize=3, color="#d97706", label="Stage-Sorted (PT->SFT->DPO->RL)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([lbl for _, lbl in benches])
    ax1.set_ylabel("Terminal Test Accuracy (%, mean +/- 95% t-CI, n=3 seeds)")
    ax1.set_title("Exp 04: Matched Microbatches — Stage-Sorted vs Interleaved")
    ax1.set_ylim(0, 92)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)

    xs = [0, 25, 50, 75, 100]
    for ord_key, lbl, col in (("interleaved", "Interleaved", "#2563eb"), ("stage_sorted", "Stage-Sorted", "#d97706")):
        ys = [v * 100.0 for v in res04["orders"][ord_key]["lc_gsm8k_curve_mean"]]
        sds = [v * 100.0 for v in res04["orders"][ord_key]["lc_gsm8k_curve_sd"]]
        ax2.errorbar(xs, ys, yerr=sds, marker="o", capsize=3, color=col, label=lbl, linewidth=2.0)
    ax2.axvline(68.6, color="#d97706", linestyle="--", linewidth=1.0, alpha=0.8, label="RL stage starts (878/1279 = 68.6%)")
    ax2.set_xlabel("Action-Indexed Scheduled Actions Completed (% of 1,279 actions)")
    ax2.set_ylabel("GSM8K LC Subset Accuracy (%, n=256, mean +/- SD, n=3)")
    ax2.set_title("Exp 04: Action-Indexed GSM8K Learning Curve")
    ax2.set_xticks(xs)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out3, dpi=300)
    plt.close(fig)
    return out3


def make_plots(res03: dict[str, Any], res04: dict[str, Any]) -> list[Path]:
    return [_plot_exp03_endpoints(res03), _plot_exp03_curves(res03), _plot_exp04_matched(res03, res04)]


def main() -> int:
    raw = COLLECT_PATH.read_bytes()
    audit = verify_bundle(json.loads(raw), collect_sha256=hashlib.sha256(raw).hexdigest())
    data = json.loads(raw)
    res03 = analyze_exp03(data, audit)
    res04 = analyze_exp04(data, audit, res03["base"])
    (EXP03 / "analysis").mkdir(parents=True, exist_ok=True)
    (EXP04 / "analysis").mkdir(parents=True, exist_ok=True)
    (EXP03 / "analysis/analysis_final.json").write_text(json.dumps(res03, indent=2, sort_keys=True) + "\n")
    (EXP04 / "analysis/analysis_final.json").write_text(json.dumps(res04, indent=2, sort_keys=True) + "\n")
    plots = make_plots(res03, res04)
    print(json.dumps({
        "audit": audit,
        "exp03_gsm8k": {m: round(res03["methods"][m]["metrics"]["gsm8k"]["mean"] * 100, 2) for m in METHODS_03},
        "exp03_jr1_minus_seq_gsm8k_pp": round(res03["contrasts_vs_sequential"]["jr1"]["gsm8k"]["mean"] * 100, 2),
        "exp03_jr1_minus_seq_p": res03["contrasts_vs_sequential"]["jr1"]["gsm8k"]["sign_flip_p"],
        "exp04_stage_minus_interleaved_gsm8k_pp": round(res04["stage_sorted_minus_interleaved"]["gsm8k"]["mean"] * 100, 2),
        "plots": [str(p.relative_to(REPO)) for p in plots],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
