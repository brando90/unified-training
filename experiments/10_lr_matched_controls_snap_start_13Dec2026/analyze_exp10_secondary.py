"""Exp 10 registered secondary endpoint (WikiText-103 NLL per token) and compute accounting. Added 12-20-2026 after the mega QA.
PREREG.md lists WikiText NLL as a secondary metric for the two contrasts (H10-A1, H10-B1) and promises GPU-hours as shared-GPU wall
time x 1 GPU; the first analysis (analyze_exp10.py) reported neither. CPU only; reads the committed cells and the pinned Exp 03/04
reference file. No number in analysis_output.json changes. Lower NLL is better, so a positive contrast means the first arm is worse.

Usage: python3 analyze_exp10_secondary.py [<runs10_dir>]      (prints; writes secondary_output.json for a complete run)
"""
import hashlib, json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_exp10 import PLAN, REF, REF_SHA, ci, signflip   # same pinned reference, interval and exact sign-flip code as the primary analysis

ARMS_A = ["jr1", "aioli", "smooth_joint", "fixed_joint", "replay", "sequential"]
ARMS_B = ["stage_sorted", "interleaved"]


def load_cell(runs, name, s):
    d = os.path.join(runs, f"{name}_s{s}")
    p = os.path.join(d, "eval", "full_100", "summary.json")
    if not (os.path.exists(p) and os.path.exists(os.path.join(d, "CELL_DONE"))): return None
    j = json.load(open(p))
    r = json.load(open(os.path.join(d, "receipt.json")))
    return {"nll": j["wikitext"]["nll_per_token"], "eval_wall_s": j["wall_s"], "train_wall_s": r["wall_s"]}


def contrast(d):
    m, lo, hi = ci(d)
    return {"mean": m, "lo": lo, "hi": hi, "p": signflip(d), "n": len(d), "positive": sum(x > 0 for x in d)}


def main(runs, out_json=None):
    raw = open(REF, "rb").read(); assert hashlib.sha256(raw).hexdigest() == REF_SHA, "reference hash"
    ref = json.loads(raw)
    nll3 = lambda m, s: ref["exp03"][f"{m}_s{s}"]["full"]["wikitext"]["nll_per_token"]
    nll4 = lambda o, s: ref["exp04"][f"{o}_s{s}"]["full"]["wikitext"]["nll_per_token"]
    cells = {(n, s): load_cell(runs, n, s) for n, s in PLAN}
    got = {k: v for k, v in cells.items() if v}
    out = {"cells": {f"{n}_s{s}": v for (n, s), v in got.items()}}
    print(f"== Cells present: {len(got)}/{len(PLAN)} ==")
    sa = [s for s in range(1101, 1107) if ("seq5e6", s) in got]
    print(f"== Secondary (A): Exp 03 arm - sequential_lr5e-6, WikiText NLL per token, n={len(sa)} (positive = first arm worse) ==")
    out["A"] = {}
    for m in ARMS_A:
        if len(sa) < 2: break
        c = contrast([nll3(m, s) - got[("seq5e6", s)]["nll"] for s in sa]); out["A"][m] = c
        print(f"  {m:12s} {c['mean']:+.6f} [{c['lo']:+.6f}, {c['hi']:+.6f}] p={c['p']:.4f} ({c['positive']}/{c['n']} worse)")
    sb = [s for s in range(1101, 1104) if ("int1e6", s) in got]
    print(f"== Secondary (B): Exp 04 arm - interleaved_lr1e-6, WikiText NLL per token, n={len(sb)} ==")
    out["B"] = {}
    for o in ARMS_B:
        if len(sb) < 2: break
        c = contrast([nll4(o, s) - got[("int1e6", s)]["nll"] for s in sb]); out["B"][o] = c
        print(f"  {o:12s} {c['mean']:+.6f} [{c['lo']:+.6f}, {c['hi']:+.6f}] p={c['p']:.4f} ({c['positive']}/{c['n']} worse)")
    print("== Hardware anchors, WikiText NLL (H200 - H100, seed 1101; no pre-registered threshold for NLL) ==")
    out["anchors"] = {}
    for name, m in [("anchor_seq1e6", "sequential"), ("anchor_replay", "replay")]:
        if (name, 1101) in got:
            out["anchors"][m] = got[(name, 1101)]["nll"] - nll3(m, 1101); print(f"  {name}: {out['anchors'][m]:+.6f}")
    print("== Compute (wall time of one GPU shared with other users' jobs, not dedicated GPU-hours) ==")
    out["compute_h"] = {}
    for arm in ["seq5e6", "anchor_seq1e6", "anchor_replay", "int1e6"]:
        v = [c for (n, _), c in got.items() if n == arm]
        if not v: continue
        tr = [c["train_wall_s"] / 3600 for c in v]; ev = [c["eval_wall_s"] / 3600 for c in v]
        out["compute_h"][arm] = {"cells": len(v), "train_h_mean": st.mean(tr), "eval_h_mean": st.mean(ev), "total_h": sum(tr) + sum(ev)}
        print(f"  {arm:14s} cells={len(v)}  train {st.mean(tr):.2f} h/cell  full eval {st.mean(ev):.2f} h/cell  total {sum(tr) + sum(ev):.2f} h")
    tot = sum(sum(c["train_wall_s"] + c["eval_wall_s"] for c in [v]) for v in got.values()) / 3600
    out["compute_h"]["all_cells_total_h"] = tot; print(f"  all {len(got)} cells: {tot:.2f} h (excludes the lc_050 suite and queueing)")
    if out_json is None and len(got) == len(PLAN): out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "secondary_output.json")
    elif out_json is None: print(f"NOTE: partial data ({len(got)}/{len(PLAN)}); secondary_output.json not written")
    if out_json is not None:
        with open(out_json, "w") as fh: json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "collected", "runs10"))
