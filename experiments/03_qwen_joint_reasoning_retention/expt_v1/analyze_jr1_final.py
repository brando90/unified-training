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
FULL_DENOMS = {"gsm8k": 1319, "math500": 500, "mmlu": 14042, "arc_easy": 2376, "wikitext": 62, "pref": 1985}
LC_DENOMS = {"lc_gsm8k": 256, "lc_mmlu": 512}
LC_CKPTS = ("000", "025", "050", "075", "100")


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def sample_sd(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def t_interval(xs: list[float], confidence: float = 0.95) -> dict[str, float]:
    n = len(xs)
    m = mean(xs)
    sd = sample_sd(xs)
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    half = t_crit * se
    return {"n": n, "mean": m, "sd": sd, "se": se, "ci_lo": m - half, "ci_hi": m + half}


def exact_sign_flip_pvalue(diffs: list[float]) -> float:
    """Two-sided exact paired sign-flip p-value under the zero-effect null."""
    n = len(diffs)
    observed = abs(sum(diffs))
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(sum(s * d for s, d in zip(signs, diffs))) >= observed - 1e-12:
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


def verify_bundle(data: dict[str, Any]) -> dict[str, Any]:
    for m, exp_sha in EXPECTED_CONFIG_SHAS.items():
        actual_sha = hashlib.sha256((PROTOCOL_CFG_DIR / f"{m}.json").read_bytes()).hexdigest()
        assert actual_sha == exp_sha, f"frozen config {m}.json sha mismatch: {actual_sha} != {exp_sha}"

    assert data["schedule04_sha256"] == EXPECTED_SCHEDULE04_SHA
    assert data["schedule04_meta"]["record_sha256"] == EXPECTED_SCHEDULE04_SHA

    expected_03 = ["base"] + [f"{m}_s{s}" for s in SEEDS_03 for m in METHODS_03]
    expected_04 = [f"{o}_s{s}" for s in SEEDS_04 for o in ORDERS_04]
    assert sorted(data["exp03"].keys()) == sorted(expected_03), "Exp 03 cell set mismatch"
    assert sorted(data["exp04"].keys()) == sorted(expected_04), "Exp 04 cell set mismatch"

    def check_eval_block(summary: dict[str, Any], denoms: dict[str, int], cell_name: str, label: str) -> None:
        assert summary["complete"] is True, f"{cell_name} {label} incomplete"
        assert summary["backend"] == "hf", f"{cell_name} {label} backend {summary['backend']}"
        for k, exp_n in denoms.items():
            b = summary[k]
            assert b["complete"] is True, f"{cell_name} {label} {k} incomplete"
            expected_val = None if k in ("wikitext", "pref") else exp_n
            assert b["expected_n"] == expected_val and b["n"] == exp_n, (
                f"{cell_name} {label} {k} expected_n={b['expected_n']} n={b['n']} != {exp_n}"
            )

    # Check untouched base
    base = data["exp03"]["base"]
    assert base["cell_done"], "base CELL_DONE missing"
    assert base["env"]["gpu_sku_requested"] == "H100_SXM5" and base["env"]["gpu_sku_match"] is True
    assert base["env"]["code_commit"] == EXPECTED_CODE_COMMIT
    assert base["full"]["ckpt_fingerprint"]["files"]["model.safetensors"] == EXPECTED_BASE_SAFETENSORS_SHA
    check_eval_block(base["full"], FULL_DENOMS, "base", "full_000")
    check_eval_block(base["lc"]["000"], LC_DENOMS, "base", "lc_000")

    max_overshoot = 0
    for exp_key, cell_names, is_exp03 in (("exp03", [c for c in expected_03 if c != "base"], True),
                                          ("exp04", expected_04, False)):
        for name in cell_names:
            c = data[exp_key][name]
            assert c["cell_done"], f"{name} CELL_DONE missing"
            rec = c["receipt"]
            assert rec["status"] == "complete", f"{name} status={rec['status']}"
            assert c["env"]["gpu_sku_requested"] == "H100_SXM5" and c["env"]["gpu_sku_match"] is True, f"{name} GPU mismatch"
            assert c["env"]["code_commit"] == EXPECTED_CODE_COMMIT, f"{name} code commit mismatch"
            assert rec["versions"]["repo_head"] in (None, EXPECTED_CODE_COMMIT)
            if is_exp03:
                method = name.rsplit("_s", 1)[0]
                assert rec["config_sha256"] == EXPECTED_CONFIG_SHAS[method], f"{name} config sha mismatch"
                assert rec["overshoot_bounded"] is True, f"{name} overshoot unbounded"
                max_overshoot = max(max_overshoot, int(rec["work_overshoot"]))
            else:
                assert rec["config_sha256"] == EXPECTED_CONFIG_SHAS["jr1"], f"{name} config sha mismatch"
                assert rec["replay"]["schedule_sha256"] == EXPECTED_SCHEDULE04_SHA, f"{name} schedule sha mismatch"
            check_eval_block(c["full"], FULL_DENOMS, name, "full_100")
            for ck in LC_CKPTS:
                check_eval_block(c["lc"][ck], LC_DENOMS, name, f"lc_{ck}")

    return {
        "exp03_cells": len(expected_03),
        "exp04_cells": len(expected_04),
        "code_commit": EXPECTED_CODE_COMMIT,
        "base_safetensors_sha256": EXPECTED_BASE_SAFETENSORS_SHA,
        "schedule04_sha256": EXPECTED_SCHEDULE04_SHA,
        "gpu_sku": "H100_SXM5",
        "max_exp03_work_overshoot": max_overshoot,
        "all_verified": True,
    }


def extract_cell_metrics(cell: dict[str, Any], is_base: bool = False) -> dict[str, Any]:
    full = cell["full"]
    lc = cell["lc"]
    lc_gsm = [lc[ck]["lc_gsm8k"]["acc"] for ck in LC_CKPTS] if not is_base else [lc["000"]["lc_gsm8k"]["acc"]]
    lc_mmlu = [lc[ck]["lc_mmlu"]["acc"] for ck in LC_CKPTS] if not is_base else [lc["000"]["lc_mmlu"]["acc"]]
    eval_wall_s = float(full["wall_s"]) + sum(float(lc[ck]["wall_s"]) for ck in (["000"] if is_base else LC_CKPTS))
    rec = cell.get("receipt") or {}
    train_wall_s = float(rec.get("wall_s", 0.0))
    exp = rec.get("exposure") or {}
    rl = exp.get("rl") or {}
    rl_groups = rl.get("informative_groups", 0) + rl.get("zero_variance_groups", 0)
    return {
        "gsm8k": float(full["gsm8k"]["acc"]),
        "gsm8k_correct": int(full["gsm8k"]["correct"]),
        "math500": float(full["math500"]["acc"]),
        "math500_correct": int(full["math500"]["correct"]),
        "mmlu": float(full["mmlu"]["acc"]),
        "mmlu_correct": int(full["mmlu"]["correct"]),
        "arc_easy": float(full["arc_easy"]["acc"]),
        "arc_easy_correct": int(full["arc_easy"]["correct"]),
        "wikitext_nll": float(full["wikitext"]["nll_per_token"]),
        "wikitext_bpb": float(full["wikitext"]["bits_per_byte"]),
        "pref": float(full["pref"]["acc"]),
        "pref_correct": int(full["pref"]["correct"]),
        "lc_gsm8k": lc_gsm,
        "lc_mmlu": lc_mmlu,
        "lc_gsm8k_auc": trapezoid_auc(lc_gsm) if len(lc_gsm) == 5 else None,
        "lc_mmlu_auc": trapezoid_auc(lc_mmlu) if len(lc_mmlu) == 5 else None,
        "work_total": rec.get("work_total"),
        "work_by_purpose": rec.get("work_by_purpose"),
        "train_wall_s": train_wall_s,
        "eval_wall_s": eval_wall_s,
        "total_wall_s": train_wall_s + eval_wall_s,
        "updates": {o: exp[o]["updates"] for o in ("pt", "sft", "dpo", "rl")} if exp else None,
        "tokens": {o: exp[o]["tokens"] for o in ("pt", "sft", "dpo", "rl")} if exp else None,
        "rl_rollouts": rl.get("rollouts"),
        "rl_gen_tokens": rl.get("generated_tokens"),
        "rl_gen_per_rollout": (rl["generated_tokens"] / rl["rollouts"]) if rl.get("rollouts") else None,
        "rl_informative_groups": rl.get("informative_groups"),
        "rl_zero_variance_groups": rl.get("zero_variance_groups"),
        "rl_informative_rate": (rl["informative_groups"] / rl_groups) if rl_groups else None,
        "controller": rec.get("controller"),
    }


def analyze_exp03(data: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    base_m = extract_cell_metrics(data["exp03"]["base"], is_base=True)
    base_ci = {
        "gsm8k": list(wilson_ci(base_m["gsm8k_correct"], 1319)),
        "math500": list(wilson_ci(base_m["math500_correct"], 500)),
        "mmlu": list(wilson_ci(base_m["mmlu_correct"], 14042)),
        "arc_easy": list(wilson_ci(base_m["arc_easy_correct"], 2376)),
        "pref": list(wilson_ci(base_m["pref_correct"], 1985)),
    }
    cells = {name: extract_cell_metrics(cell) for name, cell in data["exp03"].items() if name != "base"}
    metrics = ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "wikitext_bpb", "pref", "lc_gsm8k_auc", "lc_mmlu_auc")

    method_summary: dict[str, Any] = {}
    for m in METHODS_03:
        m_cells = [cells[f"{m}_s{s}"] for s in SEEDS_03]
        entry: dict[str, Any] = {
            "per_seed": {str(s): cells[f"{m}_s{s}"] for s in SEEDS_03},
            "metrics": {k: t_interval([c[k] for c in m_cells]) for k in metrics},
            "lc_gsm8k_curve_mean": [mean([c["lc_gsm8k"][idx] for c in m_cells]) for idx in range(5)],
            "lc_gsm8k_curve_sd": [sample_sd([c["lc_gsm8k"][idx] for c in m_cells]) for idx in range(5)],
            "lc_mmlu_curve_mean": [mean([c["lc_mmlu"][idx] for c in m_cells]) for idx in range(5)],
            "lc_mmlu_curve_sd": [sample_sd([c["lc_mmlu"][idx] for c in m_cells]) for idx in range(5)],
            "exposure_mean": {
                "updates": {o: mean([c["updates"][o] for c in m_cells]) for o in ("pt", "sft", "dpo", "rl")},
                "tokens": {o: mean([c["tokens"][o] for c in m_cells]) for o in ("pt", "sft", "dpo", "rl")},
                "rl_rollouts": mean([c["rl_rollouts"] for c in m_cells]),
                "rl_gen_tokens": mean([c["rl_gen_tokens"] for c in m_cells]),
                "rl_gen_per_rollout": mean([c["rl_gen_per_rollout"] for c in m_cells]),
                "rl_informative_groups": mean([c["rl_informative_groups"] for c in m_cells]),
                "rl_zero_variance_groups": mean([c["rl_zero_variance_groups"] for c in m_cells]),
                "rl_informative_rate": mean([c["rl_informative_rate"] for c in m_cells]),
                "work_total": mean([c["work_total"] for c in m_cells]),
                "work_train": mean([c["work_by_purpose"]["train"] for c in m_cells]),
                "work_probe": mean([c["work_by_purpose"]["probe"] for c in m_cells]),
                "work_validation": mean([c["work_by_purpose"]["validation"] for c in m_cells]),
                "train_hours": sum(c["train_wall_s"] for c in m_cells) / 3600.0,
                "eval_hours": sum(c["eval_wall_s"] for c in m_cells) / 3600.0,
                "total_hours": sum(c["total_wall_s"] for c in m_cells) / 3600.0,
            },
        }
        method_summary[m] = entry

    contrasts_vs_seq: dict[str, Any] = {}
    for m in METHODS_03:
        if m == "sequential":
            continue
        contrasts_vs_seq[m] = {}
        for k in metrics:
            diffs = [cells[f"{m}_s{s}"][k] - cells[f"sequential_s{s}"][k] for s in SEEDS_03]
            stats_d = t_interval(diffs)
            stats_d["per_seed"] = diffs
            stats_d["sign_flip_p"] = exact_sign_flip_pvalue(diffs) if m == "jr1" and k == "gsm8k" else None
            stats_d["exact_sign_flip_p_desc"] = exact_sign_flip_pvalue(diffs)
            contrasts_vs_seq[m][k] = stats_d

    contrasts_jr1_vs_other: dict[str, Any] = {}
    for m in ("replay", "fixed_joint", "smooth_joint", "aioli"):
        contrasts_jr1_vs_other[f"jr1_minus_{m}"] = {}
        for k in metrics:
            diffs = [cells[f"jr1_s{s}"][k] - cells[f"{m}_s{s}"][k] for s in SEEDS_03]
            stats_d = t_interval(diffs)
            stats_d["per_seed"] = diffs
            stats_d["exact_sign_flip_p_desc"] = exact_sign_flip_pvalue(diffs)
            contrasts_jr1_vs_other[f"jr1_minus_{m}"][k] = stats_d

    contrasts_vs_base: dict[str, Any] = {}
    for m in METHODS_03:
        contrasts_vs_base[m] = {}
        for k in ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "pref"):
            diffs = [cells[f"{m}_s{s}"][k] - base_m[k] for s in SEEDS_03]
            stats_d = t_interval(diffs)
            stats_d["per_seed"] = diffs
            if k == "wikitext_nll":
                pct = [(cells[f"{m}_s{s}"][k] / base_m[k] - 1.0) * 100.0 for s in SEEDS_03]
                stats_d["pct_change"] = t_interval(pct)
            contrasts_vs_base[m][k] = stats_d

    # Practical success checks per PROTOCOL.md
    practical_criteria: dict[str, Any] = {}
    for m in METHODS_03:
        gsm_vs_base = contrasts_vs_base[m]["gsm8k"]
        mmlu_vs_base = contrasts_vs_base[m]["mmlu"]
        arc_vs_base = contrasts_vs_base[m]["arc_easy"]
        wt_pct = contrasts_vs_base[m]["wikitext_nll"]["pct_change"]
        c_gsm = gsm_vs_base["mean"] >= 0.02 and gsm_vs_base["ci_lo"] > 0.0
        c_gsm_vs_seq = (
            contrasts_vs_seq[m]["gsm8k"]["mean"] >= 0.02 and contrasts_vs_seq[m]["gsm8k"]["ci_lo"] > 0.0
        ) if m != "sequential" else False
        c_mmlu = mmlu_vs_base["ci_lo"] >= -0.01
        c_arc = arc_vs_base["ci_lo"] >= -0.01
        c_wt = wt_pct["mean"] <= 2.0 and wt_pct["ci_hi"] <= 2.0
        practical_criteria[m] = {
            "gsm8k_vs_base_ge_2pp": c_gsm,
            "gsm8k_vs_seq_ge_2pp": c_gsm_vs_seq,
            "mmlu_retention_within_1pp": c_mmlu,
            "arc_easy_retention_within_1pp": c_arc,
            "wikitext_nll_rise_le_2pct": c_wt,
            "all_base_criteria_pass": c_gsm and c_mmlu and c_arc and c_wt,
        }

    total_train_h = sum(c["train_wall_s"] for c in cells.values()) / 3600.0
    total_eval_h = (base_m["eval_wall_s"] + sum(c["eval_wall_s"] for c in cells.values())) / 3600.0

    return {
        "audit": audit,
        "base": {**base_m, "wilson_ci_95": base_ci},
        "methods": method_summary,
        "contrasts_vs_sequential": contrasts_vs_seq,
        "contrasts_jr1_vs_other": contrasts_jr1_vs_other,
        "contrasts_vs_base": contrasts_vs_base,
        "practical_criteria": practical_criteria,
        "resources": {
            "train_gpu_hours": total_train_h,
            "eval_gpu_hours": total_eval_h,
            "total_gpu_hours": total_train_h + total_eval_h,
        },
    }


def analyze_exp04(data: dict[str, Any], audit: dict[str, Any], base_m: dict[str, Any]) -> dict[str, Any]:
    cells = {name: extract_cell_metrics(cell) for name, cell in data["exp04"].items()}
    metrics = ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "wikitext_bpb", "pref", "lc_gsm8k_auc", "lc_mmlu_auc")

    order_summary: dict[str, Any] = {}
    for o in ORDERS_04:
        o_cells = [cells[f"{o}_s{s}"] for s in SEEDS_04]
        order_summary[o] = {
            "per_seed": {str(s): cells[f"{o}_s{s}"] for s in SEEDS_04},
            "metrics": {k: t_interval([c[k] for c in o_cells]) for k in metrics},
            "lc_gsm8k_curve_mean": [mean([c["lc_gsm8k"][idx] for c in o_cells]) for idx in range(5)],
            "lc_gsm8k_curve_sd": [sample_sd([c["lc_gsm8k"][idx] for c in o_cells]) for idx in range(5)],
            "lc_mmlu_curve_mean": [mean([c["lc_mmlu"][idx] for c in o_cells]) for idx in range(5)],
            "exposure_mean": {
                "updates": {obj: mean([c["updates"][obj] for c in o_cells]) for obj in ("pt", "sft", "dpo", "rl")},
                "tokens": {obj: mean([c["tokens"][obj] for c in o_cells]) for obj in ("pt", "sft", "dpo", "rl")},
                "rl_rollouts": mean([c["rl_rollouts"] for c in o_cells]),
                "rl_gen_tokens": mean([c["rl_gen_tokens"] for c in o_cells]),
                "rl_gen_per_rollout": mean([c["rl_gen_per_rollout"] for c in o_cells]),
                "rl_informative_groups": mean([c["rl_informative_groups"] for c in o_cells]),
                "rl_zero_variance_groups": mean([c["rl_zero_variance_groups"] for c in o_cells]),
                "rl_informative_rate": mean([c["rl_informative_rate"] for c in o_cells]),
                "work_total": mean([c["work_total"] for c in o_cells]),
                "train_hours": sum(c["train_wall_s"] for c in o_cells) / 3600.0,
                "eval_hours": sum(c["eval_wall_s"] for c in o_cells) / 3600.0,
                "total_hours": sum(c["total_wall_s"] for c in o_cells) / 3600.0,
            },
        }

    interleaved_minus_stage: dict[str, Any] = {}
    stage_minus_interleaved: dict[str, Any] = {}
    for k in metrics:
        d_is = [cells[f"interleaved_s{s}"][k] - cells[f"stage_sorted_s{s}"][k] for s in SEEDS_04]
        s_is = t_interval(d_is)
        s_is["per_seed"] = d_is
        s_is["p_val"] = "n/a"
        interleaved_minus_stage[k] = s_is

        d_si = [-x for x in d_is]
        s_si = t_interval(d_si)
        s_si["per_seed"] = d_si
        s_si["p_val"] = "n/a"
        stage_minus_interleaved[k] = s_si

    vs_base: dict[str, Any] = {}
    for o in ORDERS_04:
        vs_base[o] = {}
        for k in ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "pref"):
            diffs = [cells[f"{o}_s{s}"][k] - base_m[k] for s in SEEDS_04]
            st = t_interval(diffs)
            st["per_seed"] = diffs
            vs_base[o][k] = st

    total_train_h = sum(c["train_wall_s"] for c in cells.values()) / 3600.0
    total_eval_h = sum(c["eval_wall_s"] for c in cells.values()) / 3600.0

    return {
        "audit": audit,
        "schedule04_meta": data["schedule04_meta"],
        "orders": order_summary,
        "interleaved_minus_stage_sorted": interleaved_minus_stage,
        "stage_sorted_minus_interleaved": stage_minus_interleaved,
        "vs_base": vs_base,
        "resources": {
            "train_gpu_hours": total_train_h,
            "eval_gpu_hours": total_eval_h,
            "total_gpu_hours": total_train_h + total_eval_h,
        },
    }


def make_plots(res03: dict[str, Any], res04: dict[str, Any]) -> list[Path]:
    labels = {
        "sequential": "Sequential",
        "replay": "Seq+Replay",
        "fixed_joint": "Fixed Joint",
        "smooth_joint": "Smooth Joint",
        "aioli": "Aioli",
        "jr1": "J-R1 (Ours)",
    }
    colors = {
        "sequential": "#64748b",
        "replay": "#0284c7",
        "fixed_joint": "#16a34a",
        "smooth_joint": "#9333ea",
        "aioli": "#ea580c",
        "jr1": "#dc2626",
    }

    # Plot 1: Exp 03 Endpoints & Paired Diffs vs Sequential
    out1 = EXP03 / "analysis/exp03_endpoints_and_tradeoffs.png"
    out1.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    base = res03["base"]
    ax1.axvline(base["arc_easy"] * 100.0, color="#111827", linestyle="--", linewidth=1.1, label="Untouched Base")
    ax1.axhline(base["gsm8k"] * 100.0, color="#111827", linestyle="--", linewidth=1.1)
    for m in METHODS_03:
        gsm = res03["methods"][m]["metrics"]["gsm8k"]
        arc = res03["methods"][m]["metrics"]["arc_easy"]
        x, x_err = arc["mean"] * 100.0, (arc["ci_hi"] - arc["mean"]) * 100.0
        y, y_err = gsm["mean"] * 100.0, (gsm["ci_hi"] - gsm["mean"]) * 100.0
        ax1.errorbar(x, y, xerr=x_err, yerr=y_err, fmt="o", capsize=4, markersize=8,
                     color=colors[m], label=labels[m], elinewidth=1.5)
    ax1.set_xlabel("ARC-Easy Test Accuracy (%, n=2,376, mean +/- 95% t-CI, n=6 seeds)")
    ax1.set_ylabel("GSM8K Test Accuracy (%, n=1,319, mean +/- 95% t-CI, n=6 seeds)")
    ax1.set_title("Exp 03: Reasoning vs Retention Trade-off (Qwen2.5-1.5B, H100)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5)

    comp_methods = [m for m in METHODS_03 if m != "sequential"]
    y_pos = list(range(len(comp_methods)))
    means = [res03["contrasts_vs_sequential"][m]["gsm8k"]["mean"] * 100.0 for m in comp_methods]
    errs = [(res03["contrasts_vs_sequential"][m]["gsm8k"]["ci_hi"] - res03["contrasts_vs_sequential"][m]["gsm8k"]["mean"]) * 100.0 for m in comp_methods]
    ax2.axvline(0.0, color="#111827", linewidth=1.0)
    ax2.axvline(2.0, color="#059669", linestyle="--", linewidth=1.0, label="+2.0 pp practical target")
    ax2.barh(y_pos, means, xerr=errs, color=[colors[m] for m in comp_methods], alpha=0.85, capsize=4, height=0.55)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([labels[m] for m in comp_methods])
    ax2.set_xlabel("Paired GSM8K Difference: Method minus Sequential (pp, n=1,319, 95% t-CI, n=6)")
    ax2.set_title("Exp 03: Terminal GSM8K Gain over Sequential")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out1, dpi=300)
    plt.close(fig)

    # Plot 2: Exp 03 Learning Curves
    out2 = EXP03 / "analysis/exp03_learning_curves.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    xs = [0, 25, 50, 75, 100]
    for m in METHODS_03:
        g_m = [v * 100.0 for v in res03["methods"][m]["lc_gsm8k_curve_mean"]]
        g_sd = [v * 100.0 for v in res03["methods"][m]["lc_gsm8k_curve_sd"]]
        ax1.errorbar(xs, g_m, yerr=g_sd, marker="o", capsize=3, color=colors[m], label=labels[m], linewidth=1.8)

        m_m = [v * 100.0 for v in res03["methods"][m]["lc_mmlu_curve_mean"]]
        m_sd = [v * 100.0 for v in res03["methods"][m]["lc_mmlu_curve_sd"]]
        ax2.errorbar(xs, m_m, yerr=m_sd, marker="s", capsize=3, color=colors[m], label=labels[m], linewidth=1.8)

    ax1.set_xlabel("Charged Training Work (% of W = 3.2e7 forward-equiv tokens)")
    ax1.set_ylabel("GSM8K LC Subset Accuracy (%, n=256, mean +/- SD, n=6)")
    ax1.set_title("Exp 03: GSM8K Trajectory across Charged Work")
    ax1.set_xticks(xs)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.set_xlabel("Charged Training Work (% of W = 3.2e7 forward-equiv tokens)")
    ax2.set_ylabel("MMLU LC Subset Accuracy (%, n=512, mean +/- SD, n=6)")
    ax2.set_title("Exp 03: MMLU Trajectory across Charged Work")
    ax2.set_xticks(xs)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out2, dpi=300)
    plt.close(fig)

    # Plot 3: Exp 04 Interleaved vs Stage-Sorted
    out3 = EXP04 / "analysis/exp04_interleaved_vs_stage_sorted.png"
    out3.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)

    benches = [("gsm8k", "GSM8K\n(n=1,319)"), ("math500", "MATH-500\n(n=500)"),
               ("mmlu", "MMLU\n(n=14,042)"), ("arc_easy", "ARC-Easy\n(n=2,376)")]
    x_idx = list(range(len(benches)))
    width = 0.25
    base_vals = [base[b] * 100.0 for b, _ in benches]
    int_vals = [res04["orders"]["interleaved"]["metrics"][b]["mean"] * 100.0 for b, _ in benches]
    int_errs = [(res04["orders"]["interleaved"]["metrics"][b]["ci_hi"] - res04["orders"]["interleaved"]["metrics"][b]["mean"]) * 100.0 for b, _ in benches]
    stg_vals = [res04["orders"]["stage_sorted"]["metrics"][b]["mean"] * 100.0 for b, _ in benches]
    stg_errs = [(res04["orders"]["stage_sorted"]["metrics"][b]["ci_hi"] - res04["orders"]["stage_sorted"]["metrics"][b]["mean"]) * 100.0 for b, _ in benches]

    ax1.bar([x - width for x in x_idx], base_vals, width=width, color="#6b7280", label="Untouched Base")
    ax1.bar(x_idx, int_vals, width=width, yerr=int_errs, capsize=3, color="#2563eb", label="Interleaved (J-R1 s9001 order)")
    ax1.bar([x + width for x in x_idx], stg_vals, width=width, yerr=stg_errs, capsize=3, color="#d97706", label="Stage-Sorted (PT->SFT->DPO->RL)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([lbl for _, lbl in benches])
    ax1.set_ylabel("Terminal Test Accuracy (%, mean +/- 95% t-CI, n=3 seeds)")
    ax1.set_title("Exp 04: Matched Microbatches — Stage-Sorted vs Interleaved")
    ax1.set_ylim(0, 92)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)

    for ord_key, lbl, col in (("interleaved", "Interleaved", "#2563eb"), ("stage_sorted", "Stage-Sorted", "#d97706")):
        ys = [v * 100.0 for v in res04["orders"][ord_key]["lc_gsm8k_curve_mean"]]
        sds = [v * 100.0 for v in res04["orders"][ord_key]["lc_gsm8k_curve_sd"]]
        ax2.errorbar(xs, ys, yerr=sds, marker="o", capsize=3, color=col, label=lbl, linewidth=2.0)
    ax2.axvline(68.6, color="#d97706", linestyle="--", linewidth=1.0, alpha=0.8, label="RL stage starts (878/1279 = 68.6%)")
    ax2.set_xlabel("Scheduled Actions Completed (% of 1,279 actions)")
    ax2.set_ylabel("GSM8K LC Subset Accuracy (%, n=256, mean +/- SD, n=3)")
    ax2.set_title("Exp 04: GSM8K Learning Curve Across Matched Actions")
    ax2.set_xticks(xs)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out3, dpi=300)
    plt.close(fig)

    return [out1, out2, out3]


def main() -> int:
    data = json.loads(COLLECT_PATH.read_text())
    audit = verify_bundle(data)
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
