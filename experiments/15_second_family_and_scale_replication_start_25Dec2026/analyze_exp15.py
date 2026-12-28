#!/usr/bin/env python3
"""Analyze Exp 15 Part A (Qwen2.5-3B) and Part B (ibm-granite/granite-3.3-2b-base)."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

T_CRIT_95 = {1: 12.706204736432095, 2: 4.302652729911275, 3: 3.182446305284263, 4: 2.7764451051977987, 5: 2.5705818366147395}


def _ci95(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    m = statistics.fmean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = T_CRIT_95[n - 1] if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "lo": m - tc * se, "hi": m + tc * se, "pos": sum(v > 0 for v in vals)}


def _read_summary(path: Path) -> dict[str, Any]:
    s = json.loads(path.read_text())
    arc = s["arc_easy"]
    return {
        "gsm8k": 100.0 * s["gsm8k"]["acc"],
        "math500": 100.0 * s["math500"]["acc"],
        "arc_easy": 100.0 * arc.get("acc_norm", arc["acc"]),
        "arc_easy_raw": 100.0 * arc.get("acc_raw", arc["acc"]),
        "mmlu": 100.0 * s["mmlu"]["acc"],
        "wikitext_nll": float(s["wikitext"]["nll_per_token"]),
        "pref": 100.0 * s["pref"]["acc"],
    }


def _verdict(g: dict[str, Any], n: int) -> str:
    if g["pos"] == n and g["lo"] > 0.0:
        return "REPLICATES"
    if g["pos"] == 0 and g["hi"] < 0.0:
        return "REVERSES"
    return "ATTENUATED_OR_INCONCLUSIVE"


def analyze(runs_root: Path, seeds: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": seeds, "bases": {}, "arms": {}, "contrasts": {}, "verdicts": {}}
    for bname in ("base_3b", "base_granite"):
        bp = runs_root / bname / "eval" / "full_000" / "summary.json"
        if bp.exists():
            out["bases"][bname] = _read_summary(bp)

    arm_names = (
        "interleaved_3b",
        "stage_sorted_3b",
        "interleaved_3b_lr1e-6",
        "stage_sorted_3b_lr1e-6",
        "interleaved_granite_lr5e-6",
        "stage_sorted_granite_lr5e-6",
        "interleaved_granite_lr1e-6",
        "stage_sorted_granite_lr1e-6",
    )
    for arm in arm_names:
        cells = {}
        for s in seeds:
            p = runs_root / f"{arm}_s{s}" / "eval" / "full_100" / "summary.json"
            if p.exists():
                cells[s] = _read_summary(p)
        out["arms"][arm] = cells

    pairs = [
        ("H15_A1", "stage_sorted_3b", "interleaved_3b"),
        ("H15_A2", "stage_sorted_3b", "interleaved_3b_lr1e-6"),
        ("H15_A3", "stage_sorted_3b_lr1e-6", "interleaved_3b_lr1e-6"),
        ("H15_B1", "stage_sorted_granite_lr5e-6", "interleaved_granite_lr5e-6"),
        ("H15_B2", "stage_sorted_granite_lr5e-6", "interleaved_granite_lr1e-6"),
        ("H15_B3", "stage_sorted_granite_lr1e-6", "interleaved_granite_lr1e-6"),
    ]
    for hid, a_arm, b_arm in pairs:
        if all(s in out["arms"][a_arm] and s in out["arms"][b_arm] for s in seeds):
            cdict = {}
            for m in ("gsm8k", "math500", "arc_easy", "arc_easy_raw", "mmlu", "wikitext_nll", "pref"):
                diffs = [out["arms"][a_arm][s][m] - out["arms"][b_arm][s][m] for s in seeds]
                cdict[m] = _ci95(diffs)
            out["contrasts"][hid] = cdict
            out["verdicts"][hid] = _verdict(cdict["gsm8k"], len(seeds))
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
