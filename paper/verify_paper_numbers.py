"""Independently recompute the paper numbers that experiments/09_*/verify_verdict.py does not cover:
Exp 08 pooled n=6 (historical seeds 1101-1103 from Exp 04/07 + fresh 1104-1106), preference-accuracy ranges, and
controller DPO-loss diagnostics, and Exp 10 arms, anchors and contrasts. Inputs are sha256-pinned; it aborts on mismatch. Usage: python3 paper/verify_paper_numbers.py"""
import importlib.util, json, os, statistics as st
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
spec = importlib.util.spec_from_file_location("vv", os.path.join(ROOT, "experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/verify_verdict.py"))
vv = importlib.util.module_from_spec(spec); spec.loader.exec_module(vv)
F08 = "experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/collect/cell_metrics.json"
vv.PIN[F08] = "5054c80a9b7b446ae93f4ff25c131cb53d4ff1a140432163edd1b4e4924c0e38"
d03, d07, d08 = vv.load(vv.F03), vv.load(vv.F07), vv.load(F08)
B = ["gsm8k", "math500", "mmlu", "arc_easy"]; base = {b: vv.acc(d03["exp03"]["base"], b) for b in B}
c04 = d03["exp04"]; c07 = {(x["arm"], x["seed"]): x for x in d07["cells"]}; c08 = {(x["arm"], x["seed"]): x for x in d08["cells"]}
def val(arm, s, b):
    if s >= 1104: return c08[(arm, s)]["benches"][b]["acc"] * 100
    if arm == "joint_prefix_rl_tail": return c07[(arm, s)]["full"][b] * 100
    return vv.acc(c04[f"{arm}_s{s}"], b)
S6 = range(1101, 1107); arms = ["interleaved", "stage_sorted", "joint_prefix_rl_tail"]
print("== Exp 08 pooled n=6: arm means [95% one-sample t-CI] ==")
for a in arms:
    print(f"  {a:22s}", "  ".join(f"{b} {vv.fmt(*vv.ci([val(a, s, b) for s in S6]))}" for b in B))
print("== Exp 08 pooled n=6: paired contrasts [95% t-CI], exact sign-flip p ==")
for x, y in [("stage_sorted", "interleaved"), ("joint_prefix_rl_tail", "stage_sorted"), ("joint_prefix_rl_tail", "interleaved")]:
    for b in B:
        dd = [val(x, s, b) - val(y, s, b) for s in S6]
        print(f"  {x}-{y} {b}: {vv.fmt(*vv.ci(dd))} p={vv.signflip_p(dd):.5f} ({sum(v > 0 for v in dd)}/6 positive)")
fr = [val("stage_sorted", s, "gsm8k") - val("interleaved", s, "gsm8k") for s in range(1104, 1107)]
print(f"  fresh-only stage_sorted-interleaved gsm8k: {vv.fmt(*vv.ci(fr))}")
print("== Exp 08 pooled n=6: arm - base [95% t-CI] ==")
for a in arms:
    print(f"  {a}-base", "  ".join(f"{b} {vv.fmt(*vv.ci([val(a, s, b) - base[b] for s in S6]))}" for b in ["math500", "arc_easy"]))
print("== Preference accuracy (unnormalized), Exp 03 ==")
e3 = d03["exp03"]; meth = ["sequential", "replay", "fixed_joint", "smooth_joint", "aioli", "jr1"]
pc = {m: [e3[f"{m}_s{s}"]["full"]["pref"]["acc"] * 100 for s in S6] for m in meth}
means = [st.mean(v) for v in pc.values()]; cells = [x for v in pc.values() for x in v]
print(f"  base {e3['base']['full']['pref']['acc']*100:.2f}; arm means {min(means):.2f}-{max(means):.2f}; cells {min(cells):.2f}-{max(cells):.2f}")
allc = {}
for k, v in c04.items():
    if k.rsplit("_s", 1)[0] in ("interleaved", "stage_sorted"): allc.setdefault("exp04 " + k.rsplit("_s", 1)[0], []).append(v["full"]["pref"]["acc"] * 100)
for (arm, s), x in c07.items(): allc.setdefault("exp07 " + arm, []).append(x["full"]["pref"] * 100)
for (arm, s), x in c08.items(): allc.setdefault("exp08fresh " + arm, []).append(x["benches"]["pref"]["acc"] * 100)
for m, v in pc.items(): allc["exp03 " + m] = v
am = [st.mean(v) for v in allc.values()]; ac = [x for v in allc.values() for x in v]
print(f"  all Exp 03/04/07/08 arms ({len(allc)} arm groups, {len(ac)} cells): arm means {min(am):.2f}-{max(am):.2f}; cells {min(ac):.2f}-{max(ac):.2f}")
print("== Controller DPO validation loss (last controller update vs initial), Exp 03 ==")
for m in ["jr1", "aioli"]:
    r = [e3[f"{m}_s{s}"]["receipt"] for s in S6]
    last = [x["controller"]["last_update"]["validation"]["dpo"] for x in r]; init = r[0]["initial_validation"]["dpo"]
    print(f"  {m}: initial {init:.3f}; mean last {st.mean(last):.3f}; lower in {sum(v < init for v in last)}/6")

# ---- Exp 10 (LR-matched controls, SNAP H200): recomputed from the collected per-cell eval summaries ----
import hashlib
E10 = os.path.join(ROOT, "experiments/10_lr_matched_controls_snap_start_13Dec2026")
PLAN10 = [("seq5e6", s) for s in range(1101, 1107)] + [("anchor_seq1e6", 1101), ("anchor_replay", 1101)] + [("int1e6", s) for s in range(1101, 1104)]
h = hashlib.sha256(); e10 = {}
for n, s in PLAN10:
    d = os.path.join(E10, "collected/runs10", f"{n}_s{s}"); assert os.path.exists(os.path.join(d, "CELL_DONE")), (n, s)
    raw = open(os.path.join(d, "eval/full_100/summary.json"), "rb").read(); h.update(raw)
    j = json.loads(raw); e10[(n, s)] = {b: j[b]["acc"] * 100 for b in B}
print("== Exp 10: 11/11 cells CELL_DONE; sha256 of the 11 summary.json files concatenated in plan order ==")
PIN10 = "4291b2d26e30d835b26f230b6231189e802068e652d8e02e0b264b438756d7d8"
assert h.hexdigest() == PIN10, "Exp 10 summary hash mismatch"
print("  ", h.hexdigest(), "(matches pin)")
print("== Exp 10 arm means [95% one-sample t-CI] ==")
for n, ss in [("seq5e6", range(1101, 1107)), ("int1e6", range(1101, 1104))]:
    print(f"  {n:8s} n={len(ss)}", "  ".join(f"{b} {vv.fmt(*vv.ci([e10[(n, s)][b] for s in ss]))}" for b in B))
print("== Exp 10 anchors (H200) vs Exp 03 H100 seed 1101 ==")
for n, m in [("anchor_seq1e6", "sequential"), ("anchor_replay", "replay")]:
    print(f"  {n}: H200 gsm8k {e10[(n,1101)]['gsm8k']:.2f} vs H100 {vv.acc(e3[m+'_s1101'], 'gsm8k'):.2f}; diff {e10[(n,1101)]['gsm8k']-vv.acc(e3[m+'_s1101'], 'gsm8k'):+.2f}")
print("== Exp 10 H10-A1: Exp03 arm - sequential_lr5e-6 (GSM8K, n=6) ==")
for m in ["jr1", "aioli", "smooth_joint", "fixed_joint", "replay", "sequential"]:
    dd = [vv.acc(e3[f"{m}_s{s}"], "gsm8k") - e10[("seq5e6", s)]["gsm8k"] for s in S6]
    print(f"  {m:12s} {vv.fmt(*vv.ci(dd))} p={vv.signflip_p(dd):.5f} ({sum(v > 0 for v in dd)}/6 positive)")
dd = [vv.acc(e3[f"jr1_s{s}"], "arc_easy") - e10[("seq5e6", s)]["arc_easy"] for s in S6]
print(f"  secondary jr1-seq5e6 arc_easy {vv.fmt(*vv.ci(dd))} ({sum(v > 0 for v in dd)}/6 positive)")
print("== Exp 10 H10-B1: Exp04 arm - interleaved_lr1e-6 (GSM8K, n=3) ==")
for o in ["stage_sorted", "interleaved"]:
    dd = [vv.acc(c04[f"{o}_s{s}"], "gsm8k") - e10[("int1e6", s)]["gsm8k"] for s in range(1101, 1104)]
    print(f"  {o:12s} {vv.fmt(*vv.ci(dd))} ({sum(v > 0 for v in dd)}/3 positive)")
for b in ["math500", "mmlu", "arc_easy"]:
    dd = [vv.acc(c04[f"stage_sorted_s{s}"], b) - e10[("int1e6", s)][b] for s in range(1101, 1104)]
    print(f"  secondary stage_sorted-int1e6 {b}: {vv.fmt(*vv.ci(dd))}")
print("OK: hashes matched; numbers recomputed from raw cells")
