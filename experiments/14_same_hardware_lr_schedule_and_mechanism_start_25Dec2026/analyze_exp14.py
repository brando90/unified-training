#!/usr/bin/env python3
"""Analyze Exp 14 (same-hardware H100_SXM5 equal-LR and second microbatch schedule)."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
from pathlib import Path

T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582}
SEEDS = (1101, 1102, 1103)
ARMS = ("interleaved_lr1e-6", "stage_sorted_lr1e-6", "interleaved_sched2", "stage_sorted_sched2")
BENCHES = ("gsm8k", "math500", "mmlu", "arc_easy", "pref")


def signflip_p(diffs: list[float]) -> float:
    obs = abs(sum(diffs))
    signs = list(itertools.product((1, -1), repeat=len(diffs)))
    hits = sum(abs(sum(s * d for s, d in zip(sg, diffs))) >= obs - 1e-12 for sg in signs)
    return hits / len(signs)


def paired_summary(diffs: list[float]) -> dict:
    n = len(diffs)
    mean = st.mean(diffs)
    sd = st.stdev(diffs) if n > 1 else 0.0
    half = T975[n - 1] * sd / (n ** 0.5) if n > 1 else 0.0
    return {
        "n": n,
        "diffs": diffs,
        "mean": mean,
        "sd": sd,
        "lo": mean - half,
        "hi": mean + half,
        "n_pos": sum(d > 0 for d in diffs),
        "p_signflip": signflip_p(diffs),
    }


def load_exp14_runs(runs_dir: Path) -> dict[str, dict]:
    cells = {}
    for arm in ARMS:
        for s in SEEDS:
            tag = f"{arm}_s{s}"
            d = runs_dir / tag
            summary_p = d / "eval" / "full_100" / "summary.json"
            done_p = d / "CELL_DONE"
            if not (done_p.exists() and summary_p.exists()):
                continue
            j = json.loads(summary_p.read_text(encoding="utf-8"))
            env = json.loads((d / "env.json").read_text(encoding="utf-8")) if (d / "env.json").exists() else {}
            rec = json.loads((d / "receipt.json").read_text(encoding="utf-8")) if (d / "receipt.json").exists() else {}
            cells[tag] = {
                "arm": arm,
                "seed": s,
                "gpu": env.get("gpu", j.get("device")),
                "metrics": {b: j[b]["acc"] * 100.0 for b in BENCHES},
                "wikitext_nll": j["wikitext"]["nll_per_token"],
                "work_total": rec.get("work_total"),
                "wall_s": rec.get("wall_s"),
                "exposure": rec.get("exposure"),
            }
    return cells


def _verdict_4pp(s: dict) -> str:
    if s["n_pos"] == s["n"] and s["lo"] >= 4.0:
        return "CONFIRMED"
    if s["n_pos"] == s["n"] and s["lo"] > 0.0:
        return "WEAKENED"
    return "REFUTED_OR_NULL"


def _verdict_gt0(s: dict) -> str:
    if s["n_pos"] == s["n"] and s["lo"] >= 4.0:
        return "PASS_STRONG"
    if s["n_pos"] == s["n"] and s["lo"] > 0.0:
        return "PASS"
    return "WEAKENED_OR_NULL"


def analyze(runs_dir: Path, exp04_summaries: Path | None = None) -> dict:
    cells = load_exp14_runs(runs_dir)
    expected = [f"{a}_s{s}" for a in ARMS for s in SEEDS]
    missing = [t for t in expected if t not in cells]
    out: dict = {
        "denominator": {"expected": len(expected), "complete": len(cells), "missing": missing},
        "cells": cells,
        "contrasts": {},
        "verdicts": {},
    }
    if not missing:
        for name, a, b, vfn in [
            ("H14_A1_stage_sorted_lr1e6_minus_interleaved_lr1e6", "stage_sorted_lr1e-6", "interleaved_lr1e-6", _verdict_gt0),
            ("H14_B_stage_sorted_sched2_minus_interleaved_sched2", "stage_sorted_sched2", "interleaved_sched2", _verdict_4pp),
        ]:
            c = {
                bench: paired_summary([cells[f"{a}_s{s}"]["metrics"][bench] - cells[f"{b}_s{s}"]["metrics"][bench] for s in SEEDS])
                for bench in BENCHES
            }
            c["wikitext_nll"] = paired_summary([cells[f"{a}_s{s}"]["wikitext_nll"] - cells[f"{b}_s{s}"]["wikitext_nll"] for s in SEEDS])
            out["contrasts"][name] = c
            out["verdicts"][name] = vfn(c["gsm8k"])
    if exp04_summaries and exp04_summaries.exists() and all(f"interleaved_lr1e-6_s{s}" in cells for s in SEEDS):
        d03 = json.loads(exp04_summaries.read_text(encoding="utf-8"))
        c04 = d03["exp04"]
        c_a2 = {
            bench: paired_summary([
                c04[f"stage_sorted_s{s}"]["full"][bench]["acc"] * 100.0 - cells[f"interleaved_lr1e-6_s{s}"]["metrics"][bench]
                for s in SEEDS
            ])
            for bench in BENCHES
        }
        c_a2["wikitext_nll"] = paired_summary([
            c04[f"stage_sorted_s{s}"]["full"]["wikitext"]["nll_per_token"] - cells[f"interleaved_lr1e-6_s{s}"]["wikitext_nll"]
            for s in SEEDS
        ])
        out["contrasts"]["H14_A2_exp04_stage_sorted_lr5e6_minus_interleaved_lr1e6_same_h100"] = c_a2
        out["verdicts"]["H14_A2_exp04_stage_sorted_lr5e6_minus_interleaved_lr1e6_same_h100"] = _verdict_4pp(c_a2["gsm8k"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--exp04-summaries", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = analyze(a.runs_dir, a.exp04_summaries)
    a.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res["denominator"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
