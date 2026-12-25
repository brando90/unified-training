#!/usr/bin/env python3
"""Analyze Exp 16 mechanistic runs (H16-1 within-RL LR isolation, H16-2 KL anchoring)."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from scipy import stats


def _paired_summary(diffs: list[float]) -> dict[str, Any]:
    n = len(diffs)
    mean = statistics.fmean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tcrit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else float("nan")
    ci = [mean - tcrit * se, mean + tcrit * se] if n > 1 else [mean, mean]
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    return {"n": n, "mean": mean, "sd": sd, "ci95": ci, "pos": pos, "neg": neg, "diffs": diffs}


def _load_cell(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "eval" / "full_100" / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    trace_path = run_dir / "mech_trace.jsonl"
    kls: list[float] = []
    nlls: list[float] = []
    if trace_path.exists():
        for line in trace_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("rl_kl_to_ref_mean") is not None:
                kls.append(float(row["rl_kl_to_ref_mean"]))
            if row.get("rl_policy_nll_mean") is not None:
                nlls.append(float(row["rl_policy_nll_mean"]))
    m1_path = run_dir / "eval" / "exp16_m1_nll.json"
    m1 = json.loads(m1_path.read_text()) if m1_path.exists() else {}
    return {
        "gsm8k": summary.get("gsm8k", {}).get("acc"),
        "math500": summary.get("math500", {}).get("acc"),
        "arc_easy": summary.get("arc_easy", {}).get("acc_norm"),
        "mmlu": summary.get("mmlu", {}).get("acc"),
        "neg_nll_tok": (-float(m1["nll_tok_mean"])) if "nll_tok_mean" in m1 else None,
        "kl_final_10": statistics.fmean(kls[-10:]) if kls else None,
        "kl_mean": statistics.fmean(kls) if kls else None,
        "policy_nll_final_10": statistics.fmean(nlls[-10:]) if nlls else None,
        "n_rl_trace_rows": len(kls),
    }


def analyze(runs_root: Path, seeds: list[int]) -> dict[str, Any]:
    arms = ("stage_sorted_logged", "stage_sorted_rl_const_lr", "stage_sorted_rl_kl002")
    cells: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in arms}
    for arm in arms:
        for s in seeds:
            d = runs_root / f"{arm}_s{s}"
            if d.exists():
                cells[arm][s] = _load_cell(d)

    out: dict[str, Any] = {"seeds": seeds, "cells": cells, "contrasts": {}}

    # H16-1: stage_sorted_rl_const_lr - stage_sorted_logged
    if all(s in cells["stage_sorted_logged"] and s in cells["stage_sorted_rl_const_lr"] for s in seeds):
        diffs_gsm = [
            100.0 * (cells["stage_sorted_rl_const_lr"][s]["gsm8k"] - cells["stage_sorted_logged"][s]["gsm8k"])
            for s in seeds
            if cells["stage_sorted_rl_const_lr"][s]["gsm8k"] is not None
            and cells["stage_sorted_logged"][s]["gsm8k"] is not None
        ]
        if len(diffs_gsm) == len(seeds):
            stat = _paired_summary(diffs_gsm)
            verdict = "SUPPORTED" if (stat["neg"] == len(seeds) and stat["ci95"][1] < -2.0) else "REFUTED_OR_INCONCLUSIVE"
            out["contrasts"]["H16_1_rl_const_lr_minus_logged_gsm8k_pp"] = {**stat, "verdict": verdict}

    # H16-2: stage_sorted_rl_kl002 - stage_sorted_logged
    if all(s in cells["stage_sorted_logged"] and s in cells["stage_sorted_rl_kl002"] for s in seeds):
        for metric, scale, key in [
            ("gsm8k", 100.0, "H16_2_kl002_minus_logged_gsm8k_pp"),
            ("arc_easy", 100.0, "H16_2_kl002_minus_logged_arc_easy_pp"),
            ("neg_nll_tok", 1.0, "H16_2_kl002_minus_logged_neg_nll_tok"),
            ("kl_final_10", 1.0, "H16_2_kl002_minus_logged_kl_final_10"),
        ]:
            diffs = [
                scale * (cells["stage_sorted_rl_kl002"][s][metric] - cells["stage_sorted_logged"][s][metric])
                for s in seeds
                if cells["stage_sorted_rl_kl002"][s][metric] is not None
                and cells["stage_sorted_logged"][s][metric] is not None
            ]
            if len(diffs) == len(seeds):
                out["contrasts"][key] = _paired_summary(diffs)

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1101, 1102, 1103])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res = analyze(a.runs_root, a.seeds)
    txt = json.dumps(res, indent=2)
    if a.out:
        a.out.write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
