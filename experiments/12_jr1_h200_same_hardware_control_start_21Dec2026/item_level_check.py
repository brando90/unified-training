#!/usr/bin/env python3
"""Post hoc item-level seed-spread check for Exp 12 (added 12-22-2026 after the light QA; not part of the PREREG decision rules).

Question: are the six J-R1 H200 cells (Exp 12) distinct models whose GSM8K totals just happen to agree (842-846 of 1,319),
or near-duplicate evaluations? Inputs are the per-item GSM8K files `items_gsm8k.jsonl` of the six Exp 12 `jr1h200` cells and of
the six Exp 10 `seq5e6` cells. They are raw per-item dumps and are NOT committed (they stay on SNAP); their sha256 sums are printed
so the run can be audited. Usage: python3 item_level_check.py <dir> where <dir> holds J200_s<seed>.jsonl and S200_s<seed>.jsonl
(copies of the host files: runs/12/jr1h200_s<seed>/eval/full_100/items_gsm8k.jsonl and runs/10/seq5e6_s<seed>/eval/full_100/items_gsm8k.jsonl)."""
import hashlib, itertools, json, math, os, statistics as st, sys

SEEDS = range(1101, 1107)
d = sys.argv[1]


def load(prefix):
    out = {}
    for s in SEEDS:
        path = os.path.join(d, f"{prefix}_s{s}.jsonl")
        print(f"sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}  {prefix}_s{s}.jsonl")
        out[s] = {r["id"]: int(bool(r["correct"])) for r in map(json.loads, open(path))}
        assert len(out[s]) == 1319
    return out


def summarize(name, D):
    ids = sorted(D[1101])
    assert all(sorted(D[s]) == ids for s in SEEDS)
    tot = [sum(D[s].values()) for s in SEEDS]
    k = [sum(D[s][i] for s in SEEDS) for i in ids]
    hist = [k.count(j) for j in range(7)]
    dis = [sum(D[a][i] != D[b][i] for i in ids) for a, b in itertools.combinations(SEEDS, 2)]
    print(f"{name}: correct per seed {tot} (min {min(tot)}, max {max(tot)}, SD {st.stdev(tot):.2f} items = {100 * st.stdev(tot) / 1319:.2f} pp)")
    print(f"  items correct in k of 6 seeds, k = 0..6: {hist}; unstable items (1 to 5 of 6): {1319 - hist[0] - hist[6]}")
    print(f"  pairwise disagreeing items over the 15 seed pairs: min {min(dis)}, mean {st.mean(dis):.1f} ({100 * st.mean(dis) / 1319:.1f}%), max {max(dis)}")
    var_indep = sum((x / 6) * (1 - x / 6) for x in k)
    print(f"  crude reference: SD of the total if every item were an independent draw at its empirical rate {math.sqrt(var_indep):.2f} items (observed {st.stdev(tot):.2f})")
    return k


J, S = load("J200"), load("S200")
kj, ks = summarize("J-R1 on H200 (Exp 12)", J), summarize("sequential lr 5e-6 on H200 (Exp 10)", S)
print("items solved by at least 5 of 6 J-R1 cells and at most 1 of 6 sequential cells:", sum(a >= 5 and b <= 1 for a, b in zip(kj, ks)),
      "; the reverse:", sum(a <= 1 and b >= 5 for a, b in zip(kj, ks)))
