#!/usr/bin/env python3
"""Analyze Exp 14 (AMENDMENT_01: 16 Sherlock H100_SXM5 cells, confirmatory n=6 H14-A2 + temporal anchor)."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
from pathlib import Path

T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582}
SEEDS3 = (1101, 1102, 1103)
SEEDS6 = (1101, 1102, 1103, 1104, 1105, 1106)
BENCHES = ("gsm8k", "math500", "mmlu", "arc_easy", "pref")
EXPECTED_TAGS = (
    [f"interleaved_lr1e-6_s{s}" for s in SEEDS6]
    + [f"stage_sorted_lr1e-6_s{s}" for s in SEEDS3]
    + [f"interleaved_sched2_s{s}" for s in SEEDS3]
    + [f"stage_sorted_sched2_s{s}" for s in SEEDS3]
    + ["anchor_stage_sorted_s1101"]
)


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
    for tag in EXPECTED_TAGS:
        d = runs_dir / tag
        summary_p = d / "eval" / "full_100" / "summary.json"
        done_p = d / "CELL_DONE"
        if not (done_p.exists() and summary_p.exists()):
            continue
        j = json.loads(summary_p.read_text(encoding="utf-8"))
        env = json.loads((d / "env.json").read_text(encoding="utf-8")) if (d / "env.json").exists() else {}
        rec = json.loads((d / "receipt.json").read_text(encoding="utf-8")) if (d / "receipt.json").exists() else {}
        arm, seed_str = tag.rsplit("_s", 1)
        cells[tag] = {
            "arm": arm,
            "seed": int(seed_str),
            "gpu": env.get("gpu", j.get("device")),
            "metrics": {b: j[b]["acc"] * 100.0 for b in BENCHES},
            "wikitext_nll": j["wikitext"]["nll_per_token"],
            "work_total": rec.get("work_total"),
            "wall_s": rec.get("wall_s"),
            "exposure": rec.get("exposure"),
        }
    return cells


def _verdict_4pp(s: dict, require_p05: bool = False) -> str:
    p_ok = (not require_p05) or (s["p_signflip"] <= 0.05)
    if s["n_pos"] == s["n"] and s["lo"] >= 4.0 and p_ok:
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


def analyze(
    runs_dir: Path,
    exp04_summaries: Path | None = None,
    exp08_metrics: Path | None = None,
) -> dict:
    cells = load_exp14_runs(runs_dir)
    missing = [t for t in EXPECTED_TAGS if t not in cells]
    out: dict = {
        "denominator": {"expected": len(EXPECTED_TAGS), "complete": len(cells), "missing": missing},
        "cells": cells,
        "contrasts": {},
        "verdicts": {},
        "temporal_anchor": None,
    }
    for name, a, b, vfn in [
        ("H14_A1_stage_sorted_lr1e6_minus_interleaved_lr1e6", "stage_sorted_lr1e-6", "interleaved_lr1e-6", _verdict_gt0),
        ("H14_B_stage_sorted_sched2_minus_interleaved_sched2", "stage_sorted_sched2", "interleaved_sched2", _verdict_4pp),
    ]:
        if all(f"{a}_s{s}" in cells and f"{b}_s{s}" in cells for s in SEEDS3):
            c = {
                bench: paired_summary([cells[f"{a}_s{s}"]["metrics"][bench] - cells[f"{b}_s{s}"]["metrics"][bench] for s in SEEDS3])
                for bench in BENCHES
            }
            c["wikitext_nll"] = paired_summary([cells[f"{a}_s{s}"]["wikitext_nll"] - cells[f"{b}_s{s}"]["wikitext_nll"] for s in SEEDS3])
            out["contrasts"][name] = c
            out["verdicts"][name] = vfn(c["gsm8k"])

    if exp04_summaries and exp04_summaries.exists():
        c04 = json.loads(exp04_summaries.read_text(encoding="utf-8"))["exp04"]
        if "anchor_stage_sorted_s1101" in cells:
            hist_gsm = c04["stage_sorted_s1101"]["full"]["gsm8k"]["acc"] * 100.0
            new_gsm = cells["anchor_stage_sorted_s1101"]["metrics"]["gsm8k"]
            drift = new_gsm - hist_gsm
            out["temporal_anchor"] = {
                "exp04_stage_sorted_s1101_gsm8k": hist_gsm,
                "exp14_anchor_stage_sorted_s1101_gsm8k": new_gsm,
                "drift_pp": drift,
                "within_2pp": abs(drift) <= 2.0,
            }
        if all(f"interleaved_lr1e-6_s{s}" in cells for s in SEEDS3):
            c_a2_3 = {
                bench: paired_summary([
                    c04[f"stage_sorted_s{s}"]["full"][bench]["acc"] * 100.0 - cells[f"interleaved_lr1e-6_s{s}"]["metrics"][bench]
                    for s in SEEDS3
                ])
                for bench in BENCHES
            }
            c_a2_3["wikitext_nll"] = paired_summary([
                c04[f"stage_sorted_s{s}"]["full"]["wikitext"]["nll_per_token"] - cells[f"interleaved_lr1e-6_s{s}"]["wikitext_nll"]
                for s in SEEDS3
            ])
            out["contrasts"]["H14_A2_n3_exp04_stage_sorted_lr5e6_minus_interleaved_lr1e6"] = c_a2_3
            out["verdicts"]["H14_A2_n3_exp04_stage_sorted_lr5e6_minus_interleaved_lr1e6"] = _verdict_4pp(c_a2_3["gsm8k"])

        if exp08_metrics and exp08_metrics.exists() and all(f"interleaved_lr1e-6_s{s}" in cells for s in SEEDS6):
            c08 = {(x["arm"], x["seed"]): x for x in json.loads(exp08_metrics.read_text(encoding="utf-8"))["cells"]}
            def ss_val(s: int, b: str) -> float:
                if s <= 1103:
                    return c04[f"stage_sorted_s{s}"]["full"][b]["acc"] * 100.0
                return c08[("stage_sorted", s)]["benches"][b]["acc"] * 100.0
            c_a2_6 = {
                bench: paired_summary([ss_val(s, bench) - cells[f"interleaved_lr1e-6_s{s}"]["metrics"][bench] for s in SEEDS6])
                for bench in BENCHES
            }
            out["contrasts"]["H14_A2_confirmatory_n6_stage_sorted_lr5e6_minus_interleaved_lr1e6"] = c_a2_6
            out["verdicts"]["H14_A2_confirmatory_n6_stage_sorted_lr5e6_minus_interleaved_lr1e6"] = _verdict_4pp(
                c_a2_6["gsm8k"], require_p05=True
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--exp04-summaries", type=Path, default=None)
    ap.add_argument("--exp08-metrics", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = analyze(a.runs_dir, a.exp04_summaries, a.exp08_metrics)
    a.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"denominator": res["denominator"], "verdicts": res["verdicts"], "temporal_anchor": res["temporal_anchor"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
