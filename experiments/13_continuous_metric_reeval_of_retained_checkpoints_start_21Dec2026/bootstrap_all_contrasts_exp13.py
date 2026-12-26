#!/usr/bin/env python3
"""Compute n=1,319 paired item-bootstrap 95% CIs for ALL Exp 13 primary contrasts (C1-C6).

Uses the exact same item_level() + exp13_metrics.item_bootstrap() routine as analyze_exp13.py
so C1 reproduces analysis_exp13_corrected_v1.json bit-for-bit, and C2-C6 close the item-level
uncertainty gap across all six headline contrasts (0 raw completions stored in output JSON).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analyze_exp13 as A  # noqa: E402


def compute_all_bootstraps(data_dir: Path) -> dict:
    tags = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    cells = {t: A.load(data_dir, t) for t in tags}
    ev = {t: c for t, c in cells.items() if c is not None and "m3" in c["m"] and c["items"] is not None}

    contrast_pairs = {
        "C1_stage_sorted_minus_interleaved_pooled6": (
            [(f"exp04_stage_sorted_s{s}", f"exp04_interleaved_s{s}") for s in A.SEEDS04]
            + [(f"exp08_stage_sorted_s{s}", f"exp08_interleaved_s{s}") for s in A.SEEDS08]
        ),
        "C2_stage_sorted_minus_joint_prefix_rl_tail": [
            (f"exp08_stage_sorted_s{s}", f"exp08_joint_prefix_rl_tail_s{s}") for s in A.SEEDS08
        ],
        "C3_jr1_minus_sequential": [(f"exp03_jr1_s{s}", f"exp03_sequential_s{s}") for s in A.SEEDS03],
        "C4_jr1_minus_replay": [(f"exp03_jr1_s{s}", f"exp03_replay_s{s}") for s in A.SEEDS03],
        "C5_aioli_minus_replay": [(f"exp03_aioli_s{s}", f"exp03_replay_s{s}") for s in A.SEEDS03],
        "C6_replay_minus_sequential": [(f"exp03_replay_s{s}", f"exp03_sequential_s{s}") for s in A.SEEDS03],
    }

    out = {"n_cells_loaded": len(ev), "contrasts": {}}
    for name, pairs in contrast_pairs.items():
        out["contrasts"][name] = {"n_seeds": len(pairs), "item_bootstrap": A.item_level(ev, pairs)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = compute_all_bootstraps(a.data)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k, v in res["contrasts"].items():
        ib = v["item_bootstrap"]
        print(
            f"{k:44s} n={v['n_seeds']} strict={ib['strict_em']['mean']:+.2f}[{ib['strict_em']['lo']:+.2f},{ib['strict_em']['hi']:+.2f}] "
            f"pr={ib['pass_rate']['mean']:+.2f}[{ib['pass_rate']['lo']:+.2f},{ib['pass_rate']['hi']:+.2f}] "
            f"nll={ib['nll_tok']['mean']:+.3f}[{ib['nll_tok']['lo']:+.3f},{ib['nll_tok']['hi']:+.3f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
