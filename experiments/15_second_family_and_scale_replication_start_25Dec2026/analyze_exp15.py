#!/usr/bin/env python3
"""Analyze Exp 15 Part A (Qwen2.5-3B 2x scale replication: stage_sorted vs interleaved + base)."""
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
    return {
        "gsm8k": 100.0 * s["gsm8k"]["acc"],
        "math500": 100.0 * s["math500"]["acc"],
        "arc_easy": 100.0 * s["arc_easy"]["acc_norm"],
        "arc_easy_raw": 100.0 * s["arc_easy"].get("acc_raw", s["arc_easy"]["acc_norm"]),
        "mmlu": 100.0 * s["mmlu"]["acc"],
        "wikitext_nll": float(s["wikitext"]["nll_per_token"]),
        "pref": 100.0 * s["pref"]["acc"],
    }


def analyze(runs_root: Path, seeds: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": seeds, "base": None, "arms": {}, "contrasts": {}}
    bp = runs_root / "base_3b" / "eval" / "full_000" / "summary.json"
    if bp.exists():
        out["base"] = _read_summary(bp)
    for arm in ("interleaved_3b", "stage_sorted_3b"):
        cells = {}
        for s in seeds:
            p = runs_root / f"{arm}_s{s}" / "eval" / "full_100" / "summary.json"
            if p.exists():
                cells[s] = _read_summary(p)
        out["arms"][arm] = cells
    if all(s in out["arms"]["interleaved_3b"] and s in out["arms"]["stage_sorted_3b"] for s in seeds):
        for m in ("gsm8k", "math500", "arc_easy", "arc_easy_raw", "mmlu", "wikitext_nll", "pref"):
            diffs = [out["arms"]["stage_sorted_3b"][s][m] - out["arms"]["interleaved_3b"][s][m] for s in seeds]
            out["contrasts"][f"stage_sorted_minus_interleaved_{m}"] = _ci95(diffs)
        g = out["contrasts"]["stage_sorted_minus_interleaved_gsm8k"]
        if g["pos"] == len(seeds) and g["lo"] > 0.0:
            verdict = "REPLICATES_AT_2X_SCALE"
        elif g["pos"] == 0 and g["hi"] < 0.0:
            verdict = "REVERSES"
        else:
            verdict = "ATTENUATED_OR_INCONCLUSIVE"
        out["verdict_H15_A1"] = verdict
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
