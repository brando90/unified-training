#!/usr/bin/env python3
"""Exp 13 analysis: contrasts, verdicts per the PREREG (section 5 and 6). Reads <data>/<tag>/{metrics.json,items_exp13.json.gz}.
Usage: python3 analyze_exp13.py --data DIR --out analysis_exp13.json"""
import argparse, gzip, json, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import exp13_metrics as M

SEEDS04, SEEDS08, SEEDS03 = [1101, 1102, 1103], [1104, 1105, 1106], [1101, 1102, 1103, 1104, 1105, 1106]
METHODS03 = ["jr1", "replay", "sequential", "aioli", "fixed_joint", "smooth_joint"]
# metric key -> (label, getter on metrics dict; all oriented so that higher = better; accuracies in percentage points)
METRICS = {
    "strict_em":      ("strict exact match (M0), pp",            lambda m: 100 * m["m3"]["strict_acc"]),
    "nll_tok":        ("item NLL per token (M1), nats, negated",  lambda m: -m["m1"]["nll_tok_item_mean"]),
    "nll_ans":        ("answer-token NLL (M1), nats, negated",    lambda m: -m["m1"]["nll_ans_item_mean"]),
    "pass_rate":      ("mean pass rate k=8 (M2), pp",             lambda m: 100 * m["m2"]["mean_pass_rate"]),
    "pass8":          ("pass@8 (M2), pp",                         lambda m: 100 * m["m2"]["pass8"]),
    "maj8":           ("majority@8 (M2), pp",                     lambda m: 100 * m["m2"]["maj8"]),
    "lenient":        ("lenient accuracy (M3), pp",               lambda m: 100 * m["m3"]["lenient_acc"]),
    "extractable":    ("extractable fraction (M3), pp",           lambda m: 100 * m["m3"]["extractable_frac"]),
    "acc_extractable": ("accuracy among extractable (M3), pp",    lambda m: 100 * m["m3"]["acc_among_extractable"]),
}
REQUIRED = ["nll_tok", "pass_rate", "lenient", "acc_extractable"]
ITEM_KEYS = {"strict_em": ("strict", 100), "pass_rate": ("rate", 100), "lenient": ("lenient", 100), "nll_tok": ("nll_tok", -1)}


def load(data, tag):
    d = Path(data) / tag
    if not (d / "metrics.json").exists(): return None
    m = json.load(open(d / "metrics.json"))
    ip = d / "items_exp13.json.gz"
    items = json.load(gzip.open(ip, "rt")) if ip.exists() else None
    return {"m": m, "items": items, "tag": tag}


def parity_ok(cell):
    r = cell["m"].get("m0", {}).get("rescore_matches")
    return r is True


def contrast(data, name, pairs, cells, metrics=METRICS):
    """pairs: list of (tagA, tagB). Returns per-metric stats, or not-evaluable reason."""
    miss = [t for p in pairs for t in p if cells.get(t) is None]
    bad = [t for p in pairs for t in p if cells.get(t) is not None and not parity_ok(cells[t])]
    if miss or bad: return {"name": name, "evaluable": False, "missing": sorted(set(miss)), "parity_failed": sorted(set(bad))}
    out = {"name": name, "evaluable": True, "n": len(pairs), "pairs": pairs, "metrics": {}}
    for k, (label, g) in metrics.items():
        d = [g(cells[a]["m"]) - g(cells[b]["m"]) for a, b in pairs]
        mean, lo, hi = M.t_ci(d)
        out["metrics"][k] = {"label": label, "diffs": d, "mean": mean, "lo": lo, "hi": hi, "p_signflip": M.signflip_p(d), "class": M.classify(lo, hi),
                             "n_positive": sum(x > 0 for x in d)}
    paper = out["metrics"]["strict_em"]["class"]
    out["paper_class"] = paper
    rel = {}
    for k, v in out["metrics"].items():
        c = v["class"]
        rel[k] = ("survives" if c == paper else "attenuated" if (paper != "0" and c == "0") else "reverses" if paper != "0" else "new")
    out["relation"] = rel
    req = [rel[k] for k in REQUIRED]
    out["verdict"] = "FAILS" if any(r == "reverses" for r in req) or not any(r == "survives" for r in req) else ("SURVIVES" if all(r == "survives" for r in req) else "PARTIAL")
    s = out["metrics"]["strict_em"]["mean"]
    if paper in "+-" and abs(s) > 1e-12:
        rl = out["metrics"]["lenient"]["mean"] / s; re_ = out["metrics"]["acc_extractable"]["mean"] / s
        out["format"] = {"lenient_over_strict": rl, "acc_extractable_over_strict": re_, "format_driven": bool(rl < 0.5 or re_ < 0.5)}
    return out


def item_level(cells, pairs):
    """Secondary: item-level paired bootstrap of the seed-averaged per-item difference (C1)."""
    res = {}
    ids0 = cells[pairs[0][0]]["items"]["ids"]
    for a, b in pairs:
        for t in (a, b):
            if cells[t]["items"]["ids"] != ids0: raise SystemExit(f"item ids differ for {t}")
    for k, (field, scale) in ITEM_KEYS.items():
        n = len(ids0)
        diff = [0.0] * n
        for a, b in pairs:
            va, vb = cells[a]["items"][field], cells[b]["items"][field]
            for i in range(n): diff[i] += scale * (float(va[i]) - float(vb[i])) / len(pairs)
        mean, lo, hi = M.item_bootstrap(diff)
        res[k] = {"mean": mean, "lo": lo, "hi": hi, "class": M.classify(lo, hi), "n_items": n}
    return res


def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** .5; sy = sum((b - my) ** 2 for b in y) ** .5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tags = sorted(p.name for p in Path(a.data).iterdir() if p.is_dir())
    cells = {t: load(a.data, t) for t in tags}
    R = {"cells": {}, "contrasts": {}, "gate": {}}
    for t, c in cells.items():
        if c is None: continue
        m = c["m"]; env = m.get("env", {})
        R["cells"][t] = {"gpu": env.get("gpu"), "m0": m.get("m0"), "parity_ok": parity_ok(c) if "m0" in m else None}
        if "m3" in m:
            R["cells"][t].update({k: g(m) for k, (_, g) in METRICS.items()}); R["cells"][t]["mean_gen_tokens_greedy"] = m["m3"]["mean_gen_tokens_greedy"]
    ev = {t: c for t, c in cells.items() if c is not None and "m3" in c["m"]}
    C = R["contrasts"]
    c1 = [(f"exp04_stage_sorted_s{s}", f"exp04_interleaved_s{s}") for s in SEEDS04] + [(f"exp08_stage_sorted_s{s}", f"exp08_interleaved_s{s}") for s in SEEDS08]
    C["C1_stage_sorted_minus_interleaved_pooled6"] = contrast(a.data, "C1", c1, ev)
    C["C1a_exp04_only"] = contrast(a.data, "C1a (exp04 seeds only, n=3, descriptive)", c1[:3], ev)
    C["C1b_exp08_only"] = contrast(a.data, "C1b (exp08 seeds only, n=3, descriptive)", c1[3:], ev)
    C["C2_stage_sorted_minus_joint_prefix_rl_tail"] = contrast(a.data, "C2", [(f"exp08_stage_sorted_s{s}", f"exp08_joint_prefix_rl_tail_s{s}") for s in SEEDS08], ev)
    for nm, A, B in [("C3", "jr1", "sequential"), ("C4", "jr1", "replay"), ("C5", "aioli", "replay"), ("C6", "replay", "sequential")]:
        C[f"{nm}_{A}_minus_{B}"] = contrast(a.data, nm, [(f"exp03_{A}_s{s}", f"exp03_{B}_s{s}") for s in SEEDS03], ev)
    for meth in METHODS03:
        C[f"C7_{meth}_minus_base"] = contrast(a.data, f"C7 {meth} - base", [(f"exp03_{meth}_s{s}", "exp03_base") for s in SEEDS03], ev)
    if C["C1_stage_sorted_minus_interleaved_pooled6"]["evaluable"]:
        R["item_bootstrap_C1"] = item_level(ev, c1)
        dtok = [ev[x]["m"]["m3"]["mean_gen_tokens_greedy"] - ev[y]["m"]["m3"]["mean_gen_tokens_greedy"] for x, y in c1]
        R["C1_token_gap_per_seed"] = dtok
        R["C1_corr_strict_diff_vs_token_diff"] = pearson(C["C1_stage_sorted_minus_interleaved_pooled6"]["metrics"]["strict_em"]["diffs"], dtok)
        gp = [(ev[x]["m"]["env"]["gpu"], ev[y]["m"]["env"]["gpu"]) for x, y in c1]
        R["C1_gpu_pairs"] = gp; R["C1_pairs_same_gpu"] = sum(p == q for p, q in gp)
    if "base_8shot" in cells and cells["base_8shot"] is not None: R["m4_base_8shot"] = cells["base_8shot"]["m"]["m4"]
    R["n_cells_evaluated"] = len(ev); R["n_parity_ok"] = sum(parity_ok(c) for c in ev.values())
    json.dump(R, open(a.out, "w"), indent=1)
    print(f"cells with M3: {len(ev)}; parity ok: {R['n_parity_ok']}")
    for k, v in C.items():
        print(k, "NOT EVALUABLE" if not v["evaluable"] else f"{v['verdict']} paper={v['paper_class']} strict={v['metrics']['strict_em']['mean']:+.2f} nll={-v['metrics']['nll_tok']['mean']:+.3f}")


if __name__ == "__main__":
    main()
