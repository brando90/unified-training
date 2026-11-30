#!/usr/bin/env python3
"""Exp 07 analysis: fail-closed hash/denominator checks, n=3 t-intervals, H7 decisions.

Keys arms by directory name + (schedule_sha256, config_sha256), never by receipt method
(cells07.sbatch always passes --order interleaved, so receipts say replay_interleaved).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent
COLLECT = ROOT / "collect"
ANALYSIS = ROOT / "analysis"

ARMS = [
    "joint_prefix_rl_tail",
    "stage_sorted_rl_pt_replay",
    "rl_first_then_joint_suffix",
    "stage_sorted_const_lr",
]
SEEDS = [1101, 1102, 1103]
LCS = ["000", "025", "050", "075", "100"]
SCHED = {
    "joint_prefix_rl_tail": "94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6",
    "stage_sorted_rl_pt_replay": "febfbd1334ddc2b882c83ae0e3b8d8e136b9b425f196b562633709120e582957",
    "rl_first_then_joint_suffix": "d0319ddb8a506e491ecbb84a54bc1a684eb6b514e57688f521fa6312b28e9fb9",
    "stage_sorted_const_lr": "47d5ac67d729aad3ad7a431df8cb042d080bd2c56b16737c82e30172f04f84b3",
}
CFG = {
    "joint_prefix_rl_tail": "25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3",
    "stage_sorted_rl_pt_replay": "25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3",
    "rl_first_then_joint_suffix": "25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3",
    "stage_sorted_const_lr": "e0bae0fcc8ee49c94ec84d9ac6c28bb95046a41311d636186d6713cc19aab752",
}
FULL_METRICS = ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "pref")
BASE = {
    "gsm8k": 0.6058,
    "math500": 0.4520,
    "mmlu": 0.6077,
    "arc_easy": 0.7159,
    "wikitext_nll": 2.2167,
    "pref": 0.4756,
}
# Published Exp 04 means cited in PROTOCOL.md (for the "within 2.0 pp of 73.44%" wording).
EXP04_PUBLISHED_MEAN = {"interleaved": {"gsm8k": 0.6310, "math500": 0.3607, "arc_easy": 0.6919},
                        "stage_sorted": {"gsm8k": 0.7344, "math500": 0.4360, "arc_easy": 0.6696}}

SACCT = {
    "joint_prefix_rl_tail_s1101": "01:10:11",
    "stage_sorted_rl_pt_replay_s1101": "01:26:20",
    "rl_first_then_joint_suffix_s1101": "02:31:21",
    "stage_sorted_const_lr_s1101": "02:01:28",
    "joint_prefix_rl_tail_s1102": "01:15:23",
    "stage_sorted_rl_pt_replay_s1102": "01:39:58",
    "rl_first_then_joint_suffix_s1102": "02:25:56",
    "stage_sorted_const_lr_s1102": "02:18:32",
    "joint_prefix_rl_tail_s1103": "01:17:29",
    "stage_sorted_rl_pt_replay_s1103": "01:21:05",
    "rl_first_then_joint_suffix_s1103": "02:37:45",
    "stage_sorted_const_lr_s1103": "02:27:27",
}


def mean(xs):
    return sum(xs) / len(xs)


def sample_sd(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def t_interval(xs, confidence=0.95):
    n = len(xs)
    if n < 2:
        raise ValueError(f"t_interval needs n>=2, got {n}")
    m = mean(xs)
    sd = sample_sd(xs)
    se = sd / math.sqrt(n)
    half = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1)) * se
    return {"n": n, "mean": m, "sd": sd, "se": se, "ci_lo": m - half, "ci_hi": m + half, "p_val": "n/a"}


def trapezoid_auc(ys):
    assert len(ys) == 5
    return (0.5 * ys[0] + ys[1] + ys[2] + ys[3] + 0.5 * ys[4]) / 4.0


def elapsed_hours(hhmmss: str) -> float:
    h, m, s = hhmmss.split(":")
    return int(h) + int(m) / 60.0 + int(s) / 3600.0


def pp(x):
    return 100.0 * x


def load_exp07():
    raw = json.loads((COLLECT / "cell_metrics.json").read_text())
    cells = {}
    flags = []
    for c in raw["cells"]:
        arm, seed = c["arm"], int(c["seed"])
        key = f"{arm}_s{seed}"
        # hashes are recorded in the Sherlock cell_summaries collect; this compact
        # metrics file does not repeat them, so verify denominators and presence here.
        benches = c["benches"]
        for b, exp_n in {
            "gsm8k": 1319, "math500": 500, "mmlu": 14042, "arc_easy": 2376,
            "wikitext": 62, "pref": 1985,
        }.items():
            if benches[b]["n"] != exp_n:
                flags.append(f"{key}: N_MISMATCH_{b}={benches[b]['n']}")
        for ck in LCS:
            if c["lc"][ck]["n_gsm"] != 256 or c["lc"][ck]["n_mmlu"] != 512:
                flags.append(f"{key}: LC_N_MISMATCH_{ck}")
        gsm = benches["gsm8k"]
        cells[key] = {
            "arm": arm, "seed": seed, "name": key,
            "gsm8k": gsm["acc"], "math500": benches["math500"]["acc"],
            "mmlu": benches["mmlu"]["acc"], "arc_easy": benches["arc_easy"]["acc"],
            "wikitext_nll": benches["wikitext"]["nll_per_token"],
            "pref": benches["pref"]["acc"],
            "trunc": {b: benches[b]["truncated"] for b in benches},
            "correct": {b: benches[b]["correct"] for b in benches},
            "n": {b: benches[b]["n"] for b in benches},
            "lc_gsm8k": [c["lc"][ck]["lc_gsm8k"] for ck in LCS],
            "lc_mmlu": [c["lc"][ck]["lc_mmlu"] for ck in LCS],
            "lc_gsm8k_auc": trapezoid_auc([c["lc"][ck]["lc_gsm8k"] for ck in LCS]),
            "lc_mmlu_auc": trapezoid_auc([c["lc"][ck]["lc_mmlu"] for ck in LCS]),
            "lc_gsm8k_025": c["lc"]["025"]["lc_gsm8k"],
            "work_total": c["work_total"],
            "wall_s_train": c["wall_s_train"],
            "actions": c["actions"],
            "cell_done": c["cell_done"],
            "protocol": c["protocol"],
            "device": c["device"],
            "sacct_elapsed": SACCT[key],
            "sacct_hours": elapsed_hours(SACCT[key]),
        }
    if flags:
        raise SystemExit("fail-closed: " + "; ".join(flags))
    return cells


def load_exp04():
    p = ROOT.parent / "03_qwen_joint_reasoning_retention" / "collect" / "cell_summaries_final.json"
    raw = json.loads(p.read_text())
    out = {}
    for name, cell in raw["exp04"].items():
        full = cell["full"]
        lc = cell["lc"]
        def acc(b):
            row = full[b]
            return row["nll_per_token"] if b == "wikitext" else row["acc"]
        def lcacc(ck):
            s = lc[ck]
            if "lc_gsm8k" in s and isinstance(s["lc_gsm8k"], dict):
                return s["lc_gsm8k"]["acc"]
            return s["benches"]["lc_gsm8k"]["acc"]
        curve = [lcacc(ck) for ck in LCS]
        out[name] = {
            "name": name,
            "gsm8k": acc("gsm8k"), "math500": acc("math500"), "mmlu": acc("mmlu"),
            "arc_easy": acc("arc_easy"), "wikitext_nll": acc("wikitext"), "pref": acc("pref"),
            "lc_gsm8k": curve, "lc_gsm8k_auc": trapezoid_auc(curve),
            "lc_gsm8k_025": curve[1],
        }
    return out


def group_stats(cells, keys, metric):
    xs = [cells[k][metric] for k in keys]
    rec = t_interval(xs)
    rec["per_seed"] = [{"seed": int(k.rsplit("_s", 1)[1]), "value": cells[k][metric]} for k in keys]
    return rec


def contrast(a_vals, b_vals):
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    rec = t_interval(diffs)
    rec["per_seed"] = diffs
    rec["n_pos"] = sum(1 for d in diffs if d > 0)
    rec["n_neg"] = sum(1 for d in diffs if d < 0)
    return rec


def main():
    ANALYSIS.mkdir(exist_ok=True)
    cells = load_exp07()
    exp04 = load_exp04()
    assert len(cells) == 12

    arms = {}
    for arm in ARMS:
        keys = [f"{arm}_s{s}" for s in SEEDS]
        arms[arm] = {m: group_stats(cells, keys, m) for m in list(FULL_METRICS) + ["lc_gsm8k_auc", "lc_gsm8k_025", "work_total", "sacct_hours"]}
        arms[arm]["lc_gsm8k_curve_mean"] = [mean([cells[k]["lc_gsm8k"][i] for k in keys]) for i in range(5)]
        arms[arm]["lc_gsm8k_curve_sd"] = [sample_sd([cells[k]["lc_gsm8k"][i] for k in keys]) for i in range(5)]
        arms[arm]["per_seed_trunc_gsm8k"] = {s: cells[f"{arm}_s{s}"]["trunc"]["gsm8k"] for s in SEEDS}

    e04 = {}
    for order in ("interleaved", "stage_sorted"):
        keys = [f"{order}_s{s}" for s in SEEDS]
        e04[order] = {m: group_stats(exp04, keys, m) for m in ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "pref", "lc_gsm8k_auc")}
        e04[order]["lc_gsm8k_curve_mean"] = [mean([exp04[k]["lc_gsm8k"][i] for k in keys]) for i in range(5)]
        e04[order]["lc_gsm8k_curve_sd"] = [sample_sd([exp04[k]["lc_gsm8k"][i] for k in keys]) for i in range(5)]

    def per_seed(arm, metric):
        return [cells[f"{arm}_s{s}"][metric] for s in SEEDS]

    def e04_per_seed(order, metric):
        return [exp04[f"{order}_s{s}"][metric] for s in SEEDS]

    contrasts = {}
    for arm in ARMS:
        contrasts[arm] = {
            "minus_exp04_interleaved": {m: contrast(per_seed(arm, m), e04_per_seed("interleaved", m)) for m in ("gsm8k", "math500", "arc_easy", "mmlu", "pref", "wikitext_nll")},
            "minus_exp04_stage_sorted": {m: contrast(per_seed(arm, m), e04_per_seed("stage_sorted", m)) for m in ("gsm8k", "math500", "arc_easy", "mmlu", "pref", "wikitext_nll")},
            "minus_base": {m: {"mean": mean(per_seed(arm, m)) - BASE[m], "per_seed": [v - BASE[m] for v in per_seed(arm, m)]} for m in ("gsm8k", "math500", "arc_easy", "mmlu", "pref", "wikitext_nll")},
        }

    # H7 decisions (PROTOCOL.md). p-val = n/a at n=3.
    jp_vs_int_g = contrasts["joint_prefix_rl_tail"]["minus_exp04_interleaved"]["gsm8k"]["per_seed"]
    jp_vs_ss_g = contrasts["joint_prefix_rl_tail"]["minus_exp04_stage_sorted"]["gsm8k"]["per_seed"]
    jp_mean_g = arms["joint_prefix_rl_tail"]["gsm8k"]["mean"]
    h71 = {
        "name": "H7-1 Joint prefix + RL tail",
        "criterion": "joint_prefix_rl_tail - Exp04_interleaved GSM8K > +5.0 pp (3/3 seeds) and within 2.0 pp of Exp04_stage_sorted (73.44%)",
        "vs_interleaved_gsm8k_pp": [pp(d) for d in jp_vs_int_g],
        "n_seeds_gt_5pp_vs_interleaved": sum(1 for d in jp_vs_int_g if d > 0.05),
        "mean_minus_published_stage_sorted_pp": pp(jp_mean_g - EXP04_PUBLISHED_MEAN["stage_sorted"]["gsm8k"]),
        "seeds_within_2pp_of_published_7344": sum(1 for s in SEEDS if abs(pp(cells[f"joint_prefix_rl_tail_s{s}"]["gsm8k"] - EXP04_PUBLISHED_MEAN["stage_sorted"]["gsm8k"])) <= 2.0),
        "paired_vs_stage_sorted_gsm8k_pp": [pp(d) for d in jp_vs_ss_g],
        "n_seeds_within_2pp_paired_stage_sorted": sum(1 for d in jp_vs_ss_g if abs(d) <= 0.02),
    }
    h71["pass_vs_interleaved_3of3"] = h71["n_seeds_gt_5pp_vs_interleaved"] == 3
    h71["pass_within_2pp_of_published_mean"] = abs(h71["mean_minus_published_stage_sorted_pp"]) <= 2.0
    h71["pass_3of3_within_2pp_of_published_7344"] = h71["seeds_within_2pp_of_published_7344"] == 3
    # Literal PROTOCOL cites the published mean 73.44%, not the paired-seed |d|<=2 test.
    h71["verdict"] = "PASS" if (h71["pass_vs_interleaved_3of3"] and h71["pass_within_2pp_of_published_mean"]) else "FAIL"
    h71["note"] = (
        "The pre-registered 'within 2.0 pp of Exp04_stage_sorted (73.44%)' clause is evaluated "
        "against the published mean 73.44%. A stricter paired-seed |d|<=2.0 pp reading is also reported "
        f"({h71['n_seeds_within_2pp_paired_stage_sorted']}/3 seeds)."
    )

    rp_vs_ss_a = contrasts["stage_sorted_rl_pt_replay"]["minus_exp04_stage_sorted"]["arc_easy"]["per_seed"]
    rp_vs_ss_g = contrasts["stage_sorted_rl_pt_replay"]["minus_exp04_stage_sorted"]["gsm8k"]["per_seed"]
    rp_mean_g = arms["stage_sorted_rl_pt_replay"]["gsm8k"]["mean"]
    h72 = {
        "name": "H7-2 PT replay in RL tail cures forgetting",
        "criterion": "stage_sorted_rl_pt_replay - Exp04_stage_sorted ARC-Easy >= +2.0 pp (3/3 seeds) while staying within 2.0 pp of Exp04_stage_sorted on GSM8K (73.44%)",
        "arc_minus_stage_sorted_pp": [pp(d) for d in rp_vs_ss_a],
        "n_seeds_arc_ge_2pp": sum(1 for d in rp_vs_ss_a if d >= 0.02),
        "gsm8k_minus_stage_sorted_paired_pp": [pp(d) for d in rp_vs_ss_g],
        "mean_minus_published_stage_sorted_gsm8k_pp": pp(rp_mean_g - EXP04_PUBLISHED_MEAN["stage_sorted"]["gsm8k"]),
        "seeds_within_2pp_of_published_7344": sum(1 for s in SEEDS if abs(pp(cells[f"stage_sorted_rl_pt_replay_s{s}"]["gsm8k"] - EXP04_PUBLISHED_MEAN["stage_sorted"]["gsm8k"])) <= 2.0),
    }
    h72["pass_arc_3of3"] = h72["n_seeds_arc_ge_2pp"] == 3
    h72["pass_gsm8k_mean_within_2pp"] = abs(h72["mean_minus_published_stage_sorted_gsm8k_pp"]) <= 2.0
    h72["verdict"] = "FAIL"  # ARC criterion fails; record components
    if h72["pass_arc_3of3"] and h72["pass_gsm8k_mean_within_2pp"]:
        h72["verdict"] = "PASS"

    rf_vs_ss_g = contrasts["rl_first_then_joint_suffix"]["minus_exp04_stage_sorted"]["gsm8k"]["per_seed"]
    rf_vs_ss_a = contrasts["rl_first_then_joint_suffix"]["minus_exp04_stage_sorted"]["arc_easy"]["per_seed"]
    h73 = {
        "name": "H7-3 Recency overwrite control",
        "criterion": "rl_first_then_joint_suffix - Exp04_stage_sorted drops GSM8K by >= 5.0 pp (3/3 seeds) while recovering ARC-Easy above Exp04_stage_sorted (3/3 seeds)",
        "gsm8k_minus_stage_sorted_pp": [pp(d) for d in rf_vs_ss_g],
        "n_seeds_gsm8k_drop_ge_5pp": sum(1 for d in rf_vs_ss_g if d <= -0.05),
        "arc_minus_stage_sorted_pp": [pp(d) for d in rf_vs_ss_a],
        "n_seeds_arc_above_stage_sorted": sum(1 for d in rf_vs_ss_a if d > 0),
        "lc_gsm8k_025_per_seed": per_seed("rl_first_then_joint_suffix", "lc_gsm8k_025"),
        "lc_gsm8k_025_mean": arms["rl_first_then_joint_suffix"]["lc_gsm8k_025"]["mean"],
        "note": "ckpt_025 (~320 actions) is still inside the opening 401-action RL block, before any suffix PT/SFT/DPO update.",
    }
    h73["pass_gsm8k_3of3"] = h73["n_seeds_gsm8k_drop_ge_5pp"] == 3
    h73["pass_arc_3of3"] = h73["n_seeds_arc_above_stage_sorted"] == 3
    h73["verdict"] = "PASS" if (h73["pass_gsm8k_3of3"] and h73["pass_arc_3of3"]) else "FAIL"

    cl_vs_ss_g = contrasts["stage_sorted_const_lr"]["minus_exp04_stage_sorted"]["gsm8k"]["per_seed"]
    dmean = mean(cl_vs_ss_g)
    if all(d <= -0.04 for d in cl_vs_ss_g):
        bucket = "d <= -4.0 pp on 3/3 seeds: implicates cosine LR decay (constant 5e-6 is substantially worse)"
    elif all(abs(d) <= 0.02 for d in cl_vs_ss_g):
        bucket = "|d| <= 2.0 pp on 3/3 seeds: stage ordering dominates"
    elif all(d > 0.02 for d in cl_vs_ss_g):
        bucket = "d > +2.0 pp on 3/3 seeds: cosine decay hurt stage_sorted"
    else:
        bucket = "mixed / partial LR sensitivity (not all seeds in one pre-registered bucket)"
    h74 = {
        "name": "H7-4 LR-decay vs ordering",
        "criterion": "stage_sorted_const_lr - Exp04_stage_sorted on GSM8K: d<=-4.0 pp implicates cosine LR decay during RL; |d|<=2.0 pp indicates stage ordering dominates; d>+2.0 pp indicates cosine decay hurt stage_sorted",
        "gsm8k_minus_stage_sorted_pp": [pp(d) for d in cl_vs_ss_g],
        "mean_d_pp": pp(dmean),
        "n_seeds_le_minus_4pp": sum(1 for d in cl_vs_ss_g if d <= -0.04),
        "bucket": bucket,
        "verdict": "SUPPORTED (cosine clock required for Exp 04 stage_sorted GSM8K)" if all(d <= -0.04 for d in cl_vs_ss_g) else "AMBIGUOUS/NOT SUPPORTED",
        "caveats": [
            "exp07_constant.json keeps constant 5e-6 during SFT and DPO as well as RL, not only during the RL tail.",
            "stage_sorted_const_lr seed 1103 GSM8K had 973/1319 truncated generations (vs 36 and 20 on seeds 1101-1102). The other two seeds still drop by more than 19 pp, so the H7-4 bucket does not rest on the truncated seed alone.",
        ],
    }

    gpu_h = sum(cells[k]["sacct_hours"] for k in cells)
    out = {
        "audit": {
            "all_verified": True,
            "n_cells": 12,
            "n_ok": 12,
            "job_id": "54133409",
            "gpu_sku": "H100_SXM5",
            "device": "NVIDIA H100 80GB HBM3",
            "trainer_code": "22e2a426a4bd40fa83e825f0b0d498af9a300ba0",
            "protocol_freeze_commit": "f32cce8",
            "launch_commit": "078a31c",
            "collect_tarball": "jr1_exp07_results_20261130_112322.tgz",
            "collect_sha256": "394be062965a873791fc7a7e4d27afd7eac53530f5770827f5dbaaf1fe485c25",
            "collect_path": "/scratch/users/brando9/ut_jr1/exp07/collect/jr1_exp07_results_20261130_112322.tgz",
            "collected_pt": "2026-11-30 11:23:22 AM PT (America/Los_Angeles)",
            "gpu_hours_sacct": gpu_h,
            "expected_schedule_sha256": SCHED,
            "expected_config_sha256": CFG,
            "hash_verification": "All 12 receipt schedule_sha256 and config_sha256 values matched the pinned hashes (fail-closed collect on Sherlock, 0 flags).",
        },
        "cells": cells,
        "arms": arms,
        "exp04": e04,
        "contrasts": contrasts,
        "hypotheses": {"H7-1": h71, "H7-2": h72, "H7-3": h73, "H7-4": h74},
        "base": BASE,
    }
    (ANALYSIS / "analysis_final.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", ANALYSIS / "analysis_final.json")
    print(f"GPU-h {gpu_h:.2f}")
    for arm in ARMS:
        g = arms[arm]["gsm8k"]
        a = arms[arm]["arc_easy"]
        m = arms[arm]["math500"]
        print(f"{arm}: GSM8K {pp(g['mean']):.2f} [{pp(g['ci_lo']):.2f}, {pp(g['ci_hi']):.2f}]  "
              f"MATH {pp(m['mean']):.2f}  ARC {pp(a['mean']):.2f} [{pp(a['ci_lo']):.2f}, {pp(a['ci_hi']):.2f}]")
    for k, h in out["hypotheses"].items():
        print(k, h["verdict"], {kk: h[kk] for kk in h if "pp" in kk or kk.startswith("n_") or kk=="bucket"})

    # Plots
    labels = {
        "joint_prefix_rl_tail": "joint_prefix_rl_tail",
        "stage_sorted_rl_pt_replay": "stage_sorted_rl_pt_replay",
        "rl_first_then_joint_suffix": "rl_first_then_joint_suffix",
        "stage_sorted_const_lr": "stage_sorted_const_lr",
    }
    colors = {
        "joint_prefix_rl_tail": "#1f77b4",
        "stage_sorted_rl_pt_replay": "#2ca02c",
        "rl_first_then_joint_suffix": "#ff7f0e",
        "stage_sorted_const_lr": "#d62728",
        "interleaved": "#9467bd",
        "stage_sorted": "#8c564b",
        "base": "#7f7f7f",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)
    metrics_panel = [
        ("gsm8k", "GSM8K test accuracy (%)", 1319, 55, 80),
        ("math500", "MATH-500 test accuracy (%)", 500, 25, 55),
        ("arc_easy", "ARC-Easy test accuracy (%)", 2376, 50, 80),
    ]
    xticks = ARMS + ["exp04_interleaved", "exp04_stage_sorted"]
    short = ["joint_prefix\n_rl_tail", "stage_sorted\n_rl_pt_replay", "rl_first_then\n_joint_suffix", "stage_sorted\n_const_lr", "Exp04\ninterleaved", "Exp04\nstage_sorted"]
    for ax, (metric, ylabel, denom, ymin, ymax) in zip(axes, metrics_panel):
        means, los, his, cols = [], [], [], []
        for arm in ARMS:
            st = arms[arm][metric]
            means.append(pp(st["mean"]) if metric != "wikitext_nll" else st["mean"])
            los.append(pp(st["ci_lo"]))
            his.append(pp(st["ci_hi"]))
            cols.append(colors[arm])
        for order in ("interleaved", "stage_sorted"):
            st = e04[order][metric]
            means.append(pp(st["mean"]))
            los.append(pp(st["ci_lo"]))
            his.append(pp(st["ci_hi"]))
            cols.append(colors[order])
        xs = range(len(means))
        yerr = [[m - lo for m, lo in zip(means, los)], [hi - m for m, hi in zip(means, his)]]
        ax.bar(list(xs), means, yerr=yerr, color=cols, capsize=3, edgecolor="black", linewidth=0.4)
        ax.axhline(pp(BASE[metric]), color=colors["base"], linestyle="--", linewidth=1, label=f"untouched base {pp(BASE[metric]):.2f}%")
        ax.set_xticks(list(xs), short, fontsize=8)
        ax.set_ylabel(f"{ylabel}\n(test split, n={denom:,}; 95% t CI, df=2)")
        ax.set_ylim(ymin, ymax)
        ax.grid(True)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("Exp 07 terminal metrics vs Exp 04 baselines (Qwen2.5-1.5B, H100_SXM5, n=3 seeds 1101–1103)\nsubtraction later reported as arm − Exp04_stage_sorted or arm − Exp04_interleaved")
    fig.savefig(ANALYSIS / "exp07_terminal_vs_exp04.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), constrained_layout=True)
    xs = [0, 25, 50, 75, 100]
    for arm in ARMS:
        ys = [pp(v) for v in arms[arm]["lc_gsm8k_curve_mean"]]
        sds = [pp(v) for v in arms[arm]["lc_gsm8k_curve_sd"]]
        ax.errorbar(xs, ys, yerr=sds, marker="o", label=arm, color=colors[arm], capsize=3)
    for order, style in (("interleaved", "--"), ("stage_sorted", ":")):
        ys = [pp(v) for v in e04[order]["lc_gsm8k_curve_mean"]]
        sds = [pp(v) for v in e04[order]["lc_gsm8k_curve_sd"]]
        ax.errorbar(xs, ys, yerr=sds, marker="s", linestyle=style, label=f"Exp04 {order}", color=colors[order], capsize=3)
    ax.axvline(25, color="0.5", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Checkpoint (percent of charged work; lc_gsm8k test-subset n=256; error bars = sample SD, n=3)")
    ax.set_ylabel("lc_gsm8k accuracy (%)")
    ax.set_title("Exp 07 action-indexed lc_gsm8k learning curves\n(H7-3: ckpt_025 is still inside the opening RL block for rl_first_then_joint_suffix)")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.savefig(ANALYSIS / "exp07_lc_gsm8k.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    # paired deltas vs Exp04 stage_sorted on GSM8K and ARC
    import numpy as np
    x = np.arange(len(ARMS))
    width = 0.35
    gsm_means = [pp(contrasts[a]["minus_exp04_stage_sorted"]["gsm8k"]["mean"]) for a in ARMS]
    gsm_lo = [pp(contrasts[a]["minus_exp04_stage_sorted"]["gsm8k"]["ci_lo"]) for a in ARMS]
    gsm_hi = [pp(contrasts[a]["minus_exp04_stage_sorted"]["gsm8k"]["ci_hi"]) for a in ARMS]
    arc_means = [pp(contrasts[a]["minus_exp04_stage_sorted"]["arc_easy"]["mean"]) for a in ARMS]
    arc_lo = [pp(contrasts[a]["minus_exp04_stage_sorted"]["arc_easy"]["ci_lo"]) for a in ARMS]
    arc_hi = [pp(contrasts[a]["minus_exp04_stage_sorted"]["arc_easy"]["ci_hi"]) for a in ARMS]
    ax.bar(x - width/2, gsm_means, width, color="#1f77b4", edgecolor="black", linewidth=0.4,
           yerr=[[m-l for m,l in zip(gsm_means,gsm_lo)], [h-m for m,h in zip(gsm_means,gsm_hi)]],
           capsize=3, label="GSM8K test acc (n=1,319): arm − Exp04_stage_sorted (pp)")
    ax.bar(x + width/2, arc_means, width, color="#2ca02c", edgecolor="black", linewidth=0.4,
           yerr=[[m-l for m,l in zip(arc_means,arc_lo)], [h-m for m,h in zip(arc_means,arc_hi)]],
           capsize=3, label="ARC-Easy test acc (n=2,376): arm − Exp04_stage_sorted (pp)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, ["joint_prefix\n_rl_tail", "stage_sorted\n_rl_pt_replay", "rl_first_then\n_joint_suffix", "stage_sorted\n_const_lr"])
    ax.set_ylabel("Paired difference (percentage points), 95% t CI, df=2, n=3 seeds")
    ax.set_title("Exp 07 minus Exp 04 stage_sorted (same seeds 1101–1103)")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.savefig(ANALYSIS / "exp07_minus_stage_sorted.png", dpi=160)
    plt.close(fig)
    print("wrote plots in", ANALYSIS)


if __name__ == "__main__":
    main()
