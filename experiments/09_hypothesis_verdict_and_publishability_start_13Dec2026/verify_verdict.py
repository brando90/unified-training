"""Recompute every headline number in results.md from committed raw cell JSON (CPU only, no training).

Inputs (sha256 pinned; script aborts on mismatch):
  experiments/03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json  (Exp 03 + Exp 04)
  experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/collect/cell_metrics.json (Exp 07)
Usage: python3 verify_verdict.py  (run from repo root or this folder)
"""
import hashlib, itertools, json, os, statistics as st, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
F03 = "experiments/03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json"
F07 = "experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/collect/cell_metrics.json"
PIN = {F03: "b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816",
       F07: "395e733376a7347be9ca0eae6557264da38993bf4cb6ad8b757c2551fb0c6fd1"}
T975 = {2: 4.302653, 5: 2.570582}  # two-sided 95% Student t quantiles
BENCH = ["gsm8k", "math500", "mmlu", "arc_easy"]


def load(rel):
    raw = open(os.path.join(ROOT, rel), "rb").read()
    h = hashlib.sha256(raw).hexdigest()
    if h != PIN[rel]:
        sys.exit(f"HASH MISMATCH {rel}: {h}")
    return json.loads(raw)


def ci(xs):
    n = len(xs); m = st.mean(xs)
    if n < 2:
        return m, m, m
    half = T975[n - 1] * st.stdev(xs) / n ** 0.5
    return m, m - half, m + half


def signflip_p(d):
    obs = abs(sum(d)); hits = 0; tot = 0
    for s in itertools.product([1, -1], repeat=len(d)):
        tot += 1; hits += abs(sum(a * b for a, b in zip(s, d))) >= obs - 1e-12
    return hits / tot


def acc(cell, b):
    return cell["full"][b]["acc"] * 100


def fmt(m, lo, hi):
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def exp03(d):
    c = d["exp03"]; base = c["base"]
    seeds = range(1101, 1107)
    meth = ["sequential", "replay", "fixed_joint", "smooth_joint", "aioli", "jr1"]
    out = {"base": {b: acc(base, b) for b in BENCH}}
    print("== Exp 03 (Qwen2.5-1.5B, 6 seeds, W=3.2e7) ==")
    print("base", {b: round(v, 2) for b, v in out["base"].items()})
    for m in meth:
        row = {b: ci([acc(c[f"{m}_s{s}"], b) for s in seeds]) for b in BENCH}
        out[m] = row
        print(f"{m:13s}", "  ".join(f"{b} {row[b][0]:.2f} [{row[b][1]:.2f}, {row[b][2]:.2f}]" for b in BENCH))
    for a, b in [("jr1", "sequential"), ("replay", "sequential"), ("aioli", "sequential"), ("smooth_joint", "sequential"), ("fixed_joint", "sequential"),
                 ("jr1", "replay"), ("jr1", "aioli"), ("fixed_joint", "replay"),
                 ("smooth_joint", "replay"), ("aioli", "replay")]:
        dg = [acc(c[f"{a}_s{s}"], "gsm8k") - acc(c[f"{b}_s{s}"], "gsm8k") for s in seeds]
        da = [acc(c[f"{a}_s{s}"], "arc_easy") - acc(c[f"{b}_s{s}"], "arc_easy") for s in seeds]
        print(f"  {a}-{b}: GSM8K {fmt(*ci(dg))} p={signflip_p(dg):.5f} ({sum(x>0 for x in dg)}/6)  ARC {fmt(*ci(da))}")
    for m in meth:
        dv = [acc(c[f"{m}_s{s}"], "arc_easy") - out["base"]["arc_easy"] for s in seeds]
        dm = [acc(c[f"{m}_s{s}"], "math500") - out["base"]["math500"] for s in seeds]
        print(f"  {m}-base: ARC {fmt(*ci(dv))}  MATH500 {fmt(*ci(dm))}")
    return out


def exp04(d):
    c = d["exp04"]; seeds = range(1101, 1104)
    print("== Exp 04 (matched microbatches, lr 5e-6, 3 seeds) ==")
    for b in BENCH:
        dd = [acc(c[f"stage_sorted_s{s}"], b) - acc(c[f"interleaved_s{s}"], b) for s in seeds]
        print(f"  stage_sorted-interleaved {b}: {fmt(*ci(dd))} ({sum(x>0 for x in dd)}/3)")
    return c


def arm_line(tag, vals_by_bench, base):
    parts = []
    for b, xs in vals_by_bench.items():
        m, lo, hi = ci(xs)
        parts.append(f"{b} {m:.2f} [{lo:.2f}, {hi:.2f}] (dBase {m - base[b]:+.2f})")
    print(f"  {tag:40s}", "  ".join(parts))


def exp07(e, c04, base):
    cells = {(x["arm"], x["seed"]): x for x in e["cells"]}
    S = range(1101, 1104); B3 = ["gsm8k", "math500", "arc_easy"]
    print("== Exp 04/07 arm means [95% t-CI] and mean - base (base = Exp 03 untouched model) ==")
    for a in ["interleaved", "stage_sorted"]:
        arm_line(f"exp04 {a}", {b: [acc(c04[f"{a}_s{s}"], b) for s in S] for b in B3}, base)
    for arm in sorted({a for a, _ in cells}):
        arm_line(f"exp07 {arm}", {b: [cells[(arm, s)]["full"][b] * 100 for s in S] for b in B3}, base)
    print("== Exp 07 paired contrasts vs Exp 04 controls (3 seeds) ==")
    for arm in sorted({a for a, _ in cells}):
        for ref in ["interleaved", "stage_sorted"]:
            dg = [cells[(arm, s)]["full"]["gsm8k"] * 100 - acc(c04[f"{ref}_s{s}"], "gsm8k") for s in S]
            da = [cells[(arm, s)]["full"]["arc_easy"] * 100 - acc(c04[f"{ref}_s{s}"], "arc_easy") for s in S]
            print(f"  {arm}-{ref}: GSM8K {fmt(*ci(dg))}  ARC {fmt(*ci(da))}")


if __name__ == "__main__":
    d = load(F03); e = load(F07)
    base = exp03(d)["base"]; c04 = exp04(d); exp07(e, c04, base)
    print("OK: hashes matched, all numbers recomputed from raw cells")
