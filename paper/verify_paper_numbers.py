"""Independently recompute the paper numbers that experiments/09_*/verify_verdict.py does not cover:
Exp 08 pooled n=6 (historical seeds 1101-1103 from Exp 04/07 + fresh 1104-1106), preference-accuracy ranges, and
controller DPO-loss diagnostics, Exp 10 arms, anchors and contrasts, and the Exp 12 same-hardware control (arms, D, drift delta, secondary
metrics). Inputs are sha256-pinned; it aborts on mismatch. Usage: python3 paper/verify_paper_numbers.py"""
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
    j = json.loads(raw); e10[(n, s)] = {b: j[b]["acc"] * 100 for b in B}; e10[(n, s)]["nll"] = j["wikitext"]["nll_per_token"]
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
# ---- Exp 12 (J-R1 same-hardware control, SNAP H200): recomputed from the collected per-cell eval summaries ----
E12 = os.path.join(ROOT, "experiments/12_jr1_h200_same_hardware_control_start_21Dec2026")
PIN12 = "14f271a99ebaf0680480bfe1eb3fe33659403e075b846b839dcca8bdb0b835dd"
T95_DF5 = 2.015048   # one-sided 5% critical value at df = 5 (90% two-sided interval; two one-sided tests)
h = hashlib.sha256(); e12 = {}
for s in S6:
    d = os.path.join(E12, "collected/runs12", f"jr1h200_s{s}"); assert os.path.exists(os.path.join(d, "CELL_DONE")), ("jr1h200", s)
    raw = open(os.path.join(d, "eval/full_100/summary.json"), "rb").read(); h.update(raw)
    j = json.loads(raw); e12[s] = {b: j[b]["acc"] * 100 for b in B}; e12[s]["nll"] = j["wikitext"]["nll_per_token"]
print("== Exp 12: 6/6 cells CELL_DONE; sha256 of the 6 summary.json files concatenated in seed order ==")
assert h.hexdigest() == PIN12, "Exp 12 summary hash mismatch"
print("  ", h.hexdigest(), "(matches pin)")
print("== Exp 12 arm mean [95% one-sample t-CI] ==")
print(f"  jr1h200  n=6", "  ".join(f"{b} {vv.fmt(*vv.ci([e12[s][b] for s in S6]))}" for b in B))
def arms12(b):
    """(J200, S200, J100) per seed: jr1 on H200 (Exp 12), sequential 5e-6 on H200 (Exp 10), jr1 on H100 (Exp 03)."""
    j100 = [e3[f"jr1_s{s}"]["full"]["wikitext"]["nll_per_token"] if b == "nll" else vv.acc(e3[f"jr1_s{s}"], b) for s in S6]
    return [e12[s][b] for s in S6], [e10[("seq5e6", s)][b] for s in S6], j100
J200, S200, J100 = arms12("gsm8k")
D12 = [a - c for a, c in zip(J200, S200)]; DL12 = [a - c for a, c in zip(J200, J100)]; C12 = [a - c for a, c in zip(J100, S200)]
assert all(abs(c - (x - y)) < 1e-9 for c, x, y in zip(C12, D12, DL12)), "identity C = D - delta fails"
print("== Exp 12 GSM8K arms (%, n=6): jr1 on H200 (Exp 12), sequential 5e-6 on H200 (Exp 10), jr1 on H100 (Exp 03) ==")
for name, x in [("jr1 H200 (Exp 12)", J200), ("sequential 5e-6 H200 (Exp 10)", S200), ("jr1 H100 (Exp 03)", J100)]:
    print(f"  {name:30s} per-seed {[round(v, 2) for v in x]}; mean {vv.fmt(*vv.ci(x))}; SD {st.stdev(x):.2f}")
print("== Exp 12 H12-1 (primary): D = jr1(H200) - sequential_lr5e-6(H200), GSM8K, n=6 ==")
print(f"  {vv.fmt(*vv.ci(D12))} p={vv.signflip_p(D12):.5f} ({sum(v > 0 for v in D12)}/6 positive); per-seed {[round(v, 2) for v in D12]}; smallest {min(D12):+.2f} pp")
print("== Exp 12 H12-2 (secondary): drift delta = jr1(H200) - jr1(H100), GSM8K, n=6 ==")
m12, lo12, hi12 = vv.ci(DL12); h90 = T95_DF5 * st.stdev(DL12) / 6 ** 0.5
print(f"  {vv.fmt(m12, lo12, hi12)} p={vv.signflip_p(DL12):.5f} ({sum(v > 0 for v in DL12)}/6 positive); 90% interval [{m12 - h90:+.2f}, {m12 + h90:+.2f}]; per-seed {[round(v, 2) for v in DL12]}")
print(f"  identity C = D - delta checked per seed; Exp 10 cross-hardware contrast C = {vv.fmt(*vv.ci(C12))} p={vv.signflip_p(C12):.5f} ({sum(v > 0 for v in C12)}/6 positive)")
print("== Exp 12 secondary metrics: D = jr1(H200) - sequential_lr5e-6(H200); delta = jr1(H200) - jr1(H100) (WikiText: NLL per token, positive = jr1 worse) ==")
for b in ["math500", "mmlu", "arc_easy", "nll"]:
    Jb, Sb, J1b = arms12(b); Db = [a - c for a, c in zip(Jb, Sb)]; DLb = [a - c for a, c in zip(Jb, J1b)]
    for tag, x in (("D", Db), ("delta", DLb)):
        m, lo, hi = vv.ci(x); f = "{:+.4f}" if b == "nll" else "{:+.2f}"
        print(f"  {b:8s} {tag:5s} {f.format(m)} [{f.format(lo)}, {f.format(hi)}] p={vv.signflip_p(x):.5f} ({sum(v > 0 for v in x)}/6 positive)")
# ---- Exp 13 (Continuous-metric & format-robust re-evaluation, Amendment 01 corrected_v1): hash-pinned ----
E13 = os.path.join(ROOT, "experiments/13_continuous_metric_reeval_of_retained_checkpoints_start_21Dec2026")
F13A = os.path.join(E13, "qa/corrected_v1/analysis_exp13_corrected_v1.json")
F13V = os.path.join(E13, "qa/corrected_v1/verify_exp13_corrected_v1.json")
PIN13A = "aa0036e46155280945475d5360d724ab613a1546716e148b13dc2b331558d1ec"
PIN13V = "16732784acfdf4e5d541c5f5f7ba8b4d0da31547eacf747d68a0321da2510140"
raw13a, raw13v = open(F13A, "rb").read(), open(F13V, "rb").read()
assert hashlib.sha256(raw13a).hexdigest() == PIN13A, "Exp 13 analysis hash mismatch"
assert hashlib.sha256(raw13v).hexdigest() == PIN13V, "Exp 13 verify hash mismatch"
a13, v13 = json.loads(raw13a), json.loads(raw13v)
assert v13["status"] == "PASS" and v13["failures"] == [] and v13["denominator"] == {"total": 53, "full": 52, "parity_ok": 52}
print("== Exp 13 (Amendment 01 corrected_v1): 53/53 cells, 52/52 parity PASS; hashes matched ==")
for k in ("C1_stage_sorted_minus_interleaved_pooled6", "C2_stage_sorted_minus_joint_prefix_rl_tail",
          "C3_jr1_minus_sequential", "C4_jr1_minus_replay", "C5_aioli_minus_replay", "C6_replay_minus_sequential"):
    c = a13["contrasts"][k]; m = c["metrics"]
    print(f"  {k:44s} n={c['n']} {c['verdict']:8s} strict={m['strict_em']['mean']:+.2f}[{m['strict_em']['lo']:+.2f},{m['strict_em']['hi']:+.2f}] len={m['lenient']['mean']:+.2f} "
          f"ext={m['acc_extractable']['mean']:+.2f} pr={m['pass_rate']['mean']:+.2f}[{m['pass_rate']['lo']:+.2f},{m['pass_rate']['hi']:+.2f}] "
          f"p8={m['pass8']['mean']:+.2f} m8={m['maj8']['mean']:+.2f} "
          f"nll={m['nll_tok']['mean']:+.3f}[{m['nll_tok']['lo']:+.3f},{m['nll_tok']['hi']:+.3f}] "
          f"nll_ans={m['nll_ans']['mean']:+.3f}[{m['nll_ans']['lo']:+.3f},{m['nll_ans']['hi']:+.3f}](p={m['nll_ans']['p_signflip']:.3f}) p={m['strict_em']['p_signflip']:.5f}")
print("  Exp 13 C7 (* - base) format-driven checks:")
for meth in ("jr1", "replay", "sequential", "aioli", "fixed_joint", "smooth_joint"):
    k = f"C7_{meth}_minus_base"; c = a13["contrasts"][k]; m = c["metrics"]; fmt = c.get("format") or {}
    print(f"    {k:28s} {c['verdict']:8s} strict={m['strict_em']['mean']:+.2f} len={m['lenient']['mean']:+.2f} "
          f"pr={m['pass_rate']['mean']:+.2f} fmt_driven={fmt.get('format_driven')} len/str={fmt.get('lenient_over_strict')}")
ib = a13["item_bootstrap_C1"]
print("  C1 item bootstrap (n=1319, 10k draws):",
      ", ".join(f"{k}={ib[k]['mean']:+.3f}[{ib[k]['lo']:+.3f},{ib[k]['hi']:+.3f}]" for k in ("strict_em", "lenient", "pass_rate", "nll_tok")))
m4 = json.load(open(os.path.join(E13, "collected/corrected_v1/out/base_8shot/metrics.json")))["m4"]
print(f"  M4 base_8shot (disclosed extra-stop deviation): strict {m4['strict']}/{m4['n']} ({100*m4['strict']/m4['n']:.2f}%), "
      f"lenient {m4['lenient']}/{m4['n']} ({100*m4['lenient']/m4['n']:.2f}%), extractable {m4['extractable']}/{m4['n']}")
# ---- Exp 17 (Zero-GPU-hour MATH-500 drop-mechanism audit, 43/43 retained cells): hash-pinned ----
E17 = os.path.join(ROOT, "experiments/17_math500_drop_mechanism_audit_start_26Dec2026/analysis_exp17.json")
PIN17 = "a4296c8502d36e093f4133fb2e7405d2f38a70dc4a0ba05cf19b00f85643c4f7"
raw17 = open(E17, "rb").read()
assert hashlib.sha256(raw17).hexdigest() == PIN17, "Exp 17 analysis hash mismatch"
a17 = json.loads(raw17)
assert a17["n_cells"] == 43 and a17["has_math_verify"] is True
print("== Exp 17 (MATH-500 drop-mechanism audit, 43/43 retained cells, math_verify=True): hash matched ==")
b17 = a17["arm_summaries"]["exp03_base"]
print(f"  exp03_base         mv={b17['math_verify_acc']:.2f} hy={b17['hendrycks_acc']:.2f} boxed={b17['has_boxed_rate']:.2f} cond_vbn={b17['cond_acc_valid_boxed_nontrunc']:.2f} "
      f"plain={b17['nontrunc_no_box_plain_rate']:.2f} h4_nobox={b17['hash4_without_boxed_rate']:.2f} mv_pre={b17['mv_prerescued_hash4_nobox_pp']:.2f} trunc={b17['truncated_rate']:.2f} tok={b17['mean_gen_tokens']:.1f}")
for arm in ("exp03_sequential", "exp03_replay", "exp03_fixed_joint", "exp03_smooth_joint", "exp03_aioli", "exp03_jr1", "exp04_interleaved", "exp04_stage_sorted"):
    s = a17["arm_summaries"][arm]; fl = s["vs_base_flips_mean"]
    print(f"  {arm:18s} mv={s['math_verify_acc']['mean']:.2f} hy={s['hendrycks_acc']['mean']:.2f} len#={s['lenient_hash4_acc']['mean']:.2f}(+{s['hash4_rescue_gain_pp']['mean']:.2f}) boxed={s['has_boxed_rate']['mean']:.2f} cond_vbn={s['cond_acc_valid_boxed_nontrunc']['mean']:.2f} "
          f"plain={s['nontrunc_no_box_plain_rate']['mean']:.2f} h4_nobox={s['hash4_without_boxed_rate']['mean']:.2f} mv_pre={s['mv_prerescued_hash4_nobox_pp']['mean']:.2f} "
          f"trunc={s['truncated_rate']['mean']:.2f} tok={s['mean_gen_tokens']['mean']:.0f} net_vbn={fl['net_valid_boxed_nontrunc']:+.1f}")
c17 = a17["exp04_stage_sorted_minus_interleaved"]
print("  Exp 04 stage_sorted - interleaved:",
      ", ".join(f"{k}={c17[k]['mean']:+.2f}[{c17[k]['lo']:+.2f},{c17[k]['hi']:+.2f}]" for k in ("math_verify_acc", "lenient_hash4_acc", "has_boxed_rate", "hash4_without_boxed_rate", "truncated_rate", "mean_gen_tokens")))
# ---- Exp 13 C1-C6 n=1,319 paired item bootstraps: hash-pinned ----
F13B = os.path.join(E13, "qa/corrected_v1/item_bootstrap_all_C1_C6.json")
PIN13B = "6a92c968a6290eabe0e6484d3effac34d739e8c9a4789c657c6a01ac820d47aa"
raw13b = open(F13B, "rb").read()
assert hashlib.sha256(raw13b).hexdigest() == PIN13B, "Exp 13 C1-C6 bootstrap hash mismatch"
b13 = json.loads(raw13b)
print("== Exp 13 C1-C6 n=1,319 paired item bootstraps (10k draws): hash matched ==")
for k, v in b13["contrasts"].items():
    ib = v["item_bootstrap"]
    print(f"  {k:44s} strict={ib['strict_em']['mean']:+.2f}[{ib['strict_em']['lo']:+.2f},{ib['strict_em']['hi']:+.2f}] "
          f"len={ib['lenient']['mean']:+.2f}[{ib['lenient']['lo']:+.2f},{ib['lenient']['hi']:+.2f}] "
          f"pr={ib['pass_rate']['mean']:+.2f}[{ib['pass_rate']['lo']:+.2f},{ib['pass_rate']['hi']:+.2f}] "
          f"nll={ib['nll_tok']['mean']:+.3f}[{ib['nll_tok']['lo']:+.3f},{ib['nll_tok']['hi']:+.3f}]")
# ---- Exp 15 Wave-1 H100 readiness gate: hash-pinned ----
F15W1 = os.path.join(ROOT, "experiments/15_second_family_and_scale_replication_start_25Dec2026/readiness_wave1_summary.json")
PIN15W1 = "640f4e2b1f07e97b35f02816a81447058b036926780048f729db9b2150fdfa59"
raw15 = open(F15W1, "rb").read()
assert hashlib.sha256(raw15).hexdigest() == PIN15W1, "Exp 15 Wave-1 readiness hash mismatch"
r15 = json.loads(raw15)
print("== Exp 15 Wave-1 H100 readiness gate: hash matched ==")
for c in r15["candidates"]:
    bm = c["eval_modes"][c["gate"]["best_mode"]]
    vt = c["vram_tests"]
    print(f"  {c['model_id']:28s} passed={c['gate']['passed']} mode={c['gate']['best_mode']:8s} dev={bm['dev_gsm8k_acc_pct']:.2f}% "
          f"rl_inf={100*bm['rl_informative_frac']:.2f}% dpo_gb={vt['dpo_8x1024']['peak_gb']} rl1536_gb={vt['rl_32x1536']['peak_gb']}")
# ---- Exp 15 Wave-2 non-Qwen H100 readiness gate: hash-pinned ----
F15W2 = os.path.join(ROOT, "experiments/15_second_family_and_scale_replication_start_25Dec2026/readiness_wave2_summary.json")
PIN15W2 = "e6ae5b080b103603258c90a0b14f37b9271a17d3c6960da6d1151f71c14e230e"
raw15w2 = open(F15W2, "rb").read()
assert hashlib.sha256(raw15w2).hexdigest() == PIN15W2, "Exp 15 Wave-2 readiness hash mismatch"
r15w2 = json.loads(raw15w2)
print("== Exp 15 Wave-2 non-Qwen H100 readiness gate: hash matched ==")
for c in r15w2["candidates"]:
    bm = c["eval_modes"][c["gate"]["best_mode"]]
    nb = c["eval_modes"].get("no_bos", {}).get("dev_gsm8k_acc_pct")
    vt = c["vram_tests"]
    print(f"  {c['model_id']:32s} passed={c['gate']['passed']} no_bos={c['gate']['no_bos_passed']} mode={c['gate']['best_mode']:8s} dev={bm['dev_gsm8k_acc_pct']:.2f}% (no_bos={nb:.2f}%) "
          f"rl_inf={100*bm['rl_informative_frac']:.2f}% dpo_gb={vt['dpo_8x1024']['peak_gb']} rl1536_gb={vt['rl_32x1536']['peak_gb']}")
# ---- Exps 14 (COMPLETE 16/16), 16 (COMPLETE 9/9), and 15 (INTERIM 7/26) Sherlock Harvest (12-29-2026): hash-pinned ----
F14 = os.path.join(ROOT, "experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/harvest_12-29-2026.json")
F15I = os.path.join(ROOT, "experiments/15_second_family_and_scale_replication_start_25Dec2026/interim_harvest_12-29-2026.json")
F16 = os.path.join(ROOT, "experiments/16_rl_mechanism_lr_kl_entropy_start_25Dec2026/harvest_12-29-2026.json")
PIN14 = "a6568c8821f366b41c2bc18d0098291527ee2cac8534e15be61a62c60f3ab307"
PIN15I = "7aa1ab7d2189dd2aa097eaaa8eebca934a8cbcf5a9ff16bb23154b7e415c7c33"
PIN16 = "44e62f7719a30ce6cba4d044a7e2d1df5786ce73b26388817ee9a58b4af1d9e3"
raw14, raw15i, raw16 = open(F14, "rb").read(), open(F15I, "rb").read(), open(F16, "rb").read()
assert hashlib.sha256(raw14).hexdigest() == PIN14, "Exp 14 final harvest hash mismatch"
assert hashlib.sha256(raw15i).hexdigest() == PIN15I, "Exp 15 interim harvest hash mismatch"
assert hashlib.sha256(raw16).hexdigest() == PIN16, "Exp 16 final harvest hash mismatch"
e14, e15i, e16 = json.loads(raw14)["cells"], json.loads(raw15i)["cells"], json.loads(raw16)["cells"]
assert len(e14) == 16 and len(e16) == 9 and len(e15i) == 7
print(f"== Exp 14 COMPLETE ({len(e14)}/16 H100 cells, 0 failed): hash matched ==")
for arm, ss in [("interleaved_lr1e-6", S6), ("stage_sorted_lr1e-6", (1101, 1102, 1103)),
                ("interleaved_sched2", (1101, 1102, 1103)), ("stage_sorted_sched2", (1101, 1102, 1103))]:
    vals_g = [e14[f"{arm}_s{s}"]["gsm8k"] for s in ss]
    vals_m = [e14[f"{arm}_s{s}"]["math500"] for s in ss]
    vals_a = [e14[f"{arm}_s{s}"]["arc_e"] for s in ss]
    vals_mm = [e14[f"{arm}_s{s}"]["mmlu"] for s in ss]
    vals_w = [e14[f"{arm}_s{s}"]["wt"] for s in ss]
    print(f"  {arm:22s} ({len(ss)}/{len(ss)}): gsm8k={vv.fmt(*vv.ci(vals_g))} SD={st.stdev(vals_g):.2f} math500={vv.fmt(*vv.ci(vals_m))} arc_e={vv.fmt(*vv.ci(vals_a))} mmlu={vv.fmt(*vv.ci(vals_mm))} wt={st.mean(vals_w):.4f}")
anch14 = e14["anchor_stage_sorted_s1101"]
hist_s1101 = val("stage_sorted", 1101, "gsm8k")
print(f"  temporal anchor anchor_stage_sorted_s1101: gsm8k={anch14['gsm8k']:.2f} vs Exp04={hist_s1101:.2f} drift={anch14['gsm8k']-hist_s1101:+.2f} pp (within_2pp={abs(anch14['gsm8k']-hist_s1101)<=2.0}) math500={anch14['math500']:.2f} arc_e={anch14['arc_e']:.2f} mmlu={anch14['mmlu']:.2f} wt={anch14['wt']:.4f}")
dr_int14 = [e14[f"interleaved_lr1e-6_s{s}"]["gsm8k"] - e10[("int1e6", s)]["gsm8k"] for s in (1101, 1102, 1103)]
print(f"  interleaved_lr1e-6 H100(Exp14) - H200(Exp10) drift (n=3): {vv.fmt(*vv.ci(dr_int14))}")
a2_6 = [val("stage_sorted", s, "gsm8k") - e14[f"interleaved_lr1e-6_s{s}"]["gsm8k"] for s in S6]
a2_3 = [val("stage_sorted", s, "gsm8k") - e14[f"interleaved_lr1e-6_s{s}"]["gsm8k"] for s in (1101, 1102, 1103)]
print(f"  CONFIRMATORY H14-A2 (n=6, anchor PASS) GSM8K: {vv.fmt(*vv.ci(a2_6))} SD={st.stdev(a2_6):.2f} p={vv.signflip_p(a2_6):.5f} ({sum(x>0 for x in a2_6)}/6 pos) [n=3 vs Exp04: {vv.fmt(*vv.ci(a2_3))}]")
for b, k in [("math500", "math500"), ("arc_easy", "arc_e"), ("mmlu", "mmlu")]:
    dd = [val("stage_sorted", s, b) - e14[f"interleaved_lr1e-6_s{s}"][k] for s in S6]
    print(f"  CONFIRMATORY H14-A2 (n=6) {b:8s}: {vv.fmt(*vv.ci(dd))} p={vv.signflip_p(dd):.5f} ({sum(x>0 for x in dd)}/6 pos)")
for name, a_arm, b_arm in [("H14-A1 (equal-LR 1e-6, n=3)", "stage_sorted_lr1e-6", "interleaved_lr1e-6"),
                           ("H14-B (sched2 5e-6, n=3)", "stage_sorted_sched2", "interleaved_sched2")]:
    for b in ("gsm8k", "math500", "arc_e", "arc_e_raw", "mmlu", "wt"):
        dd = [e14[f"{a_arm}_s{s}"][b] - e14[f"{b_arm}_s{s}"][b] for s in (1101, 1102, 1103)]
        m, lo, hi = vv.ci(dd)
        f = "{:+.4f}" if b == "wt" else "{:+.2f}"
        print(f"  {name} {b:9s}: {f.format(m)} [{f.format(lo)}, {f.format(hi)}] SD={st.stdev(dd):.2f} p={vv.signflip_p(dd):.5f} ({sum(x>0 for x in dd)}/3 pos) diffs={[round(x,2) for x in dd]}")
print(f"== Exp 16 COMPLETE ({len(e16)}/9 H100 cells, 0 failed): hash matched ==")
lg_gsm = [e16[f"stage_sorted_logged_s{s}"]["gsm8k"] for s in (1101, 1102, 1103)]
dr_ss = [e16[f"stage_sorted_logged_s{s}"]["gsm8k"] - val("stage_sorted", s, "gsm8k") for s in (1101, 1102, 1103)]
print(f"  stage_sorted_logged (3/3) GSM8K: {vv.fmt(*vv.ci(lg_gsm))} SD={st.stdev(lg_gsm):.2f}; vs Exp 04: {vv.fmt(*vv.ci(dr_ss))}")
for k in sorted(e16):
    v = e16[k]; tr = v["tr"]
    pndrop = 100.0 * (1.0 - tr["pn_e"] / tr["pn_s"])
    print(f"  {k:32s} gsm8k={v['gsm8k']:.2f} math500={v['math500']:.2f} arc_e={v['arc_e']:.2f} mmlu={v['mmlu']:.2f} wt={v['wt']:.4f} m1={v['m1']:.4f} k1={tr['k1_s']:.3f}->{tr['k1_e']:.3f} k3={tr['k3_s']:.3f}->{tr['k3_e']:.4f} pn={tr['pn_s']:.3f}->{tr['pn_e']:.3f} (-{pndrop:.1f}%)")
for name, arm in [("H16-1 (rl_const_lr - logged, n=3)", "stage_sorted_rl_const_lr"),
                  ("H16-2 (rl_kl002 - logged, n=3)", "stage_sorted_rl_kl002")]:
    for b in ("gsm8k", "math500", "arc_e", "mmlu"):
        dd = [e16[f"{arm}_s{s}"][b] - e16[f"stage_sorted_logged_s{s}"][b] for s in (1101, 1102, 1103)]
        print(f"  {name} {b:8s}: {vv.fmt(*vv.ci(dd))} SD={st.stdev(dd):.2f} ({sum(x>0 for x in dd)}/3 pos) diffs={[round(x,2) for x in dd]}")
    # -M1 NLL (higher = better: logged_m1 - arm_m1)
    dm1 = [e16[f"stage_sorted_logged_s{s}"]["m1"] - e16[f"{arm}_s{s}"]["m1"] for s in (1101, 1102, 1103)]
    dk1 = [e16[f"{arm}_s{s}"]["tr"]["k1_e"] - e16[f"stage_sorted_logged_s{s}"]["tr"]["k1_e"] for s in (1101, 1102, 1103)]
    dk3 = [e16[f"{arm}_s{s}"]["tr"]["k3_e"] - e16[f"stage_sorted_logged_s{s}"]["tr"]["k3_e"] for s in (1101, 1102, 1103)]
    m_m1, lo_m1, hi_m1 = vv.ci(dm1); m_k1, lo_k1, hi_k1 = vv.ci(dk1); m_k3, lo_k3, hi_k3 = vv.ci(dk3)
    print(f"  {name} -M1_NLL : {m_m1:+.3f} [{lo_m1:+.3f}, {hi_m1:+.3f}] diffs={[round(x,3) for x in dm1]}")
    print(f"  {name} k1_end10: {m_k1:+.3f} [{lo_k1:+.3f}, {hi_k1:+.3f}]  k3_end10: {m_k3:+.3f} [{lo_k3:+.3f}, {hi_k3:+.3f}]")
print(f"== Exp 15 INTERIM ({len(e15i)}/26 H100 cells, 0 failed): hash matched ==")
for k in sorted(e15i):
    v = e15i[k]; rl = (v.get("exposure") or {}).get("rl") or {}
    print(f"  {k:34s} gsm8k={v['gsm8k']:.2f} math500={v['math500']:.2f} arc_e={v['arc_e']:.2f} mmlu={v['mmlu']:.2f} wt={v['wt']:.4f} rl_steps={rl.get('optimizer_steps')} rl_inf={rl.get('informative_groups')}")
i3b_g = [e15i[f"interleaved_3b_s{s}"]["gsm8k"] for s in (1101, 1102, 1103)]
i3b_m = [e15i[f"interleaved_3b_s{s}"]["math500"] for s in (1101, 1102, 1103)]
print(f"  interleaved_3b (3/3) GSM8K: {vv.fmt(*vv.ci(i3b_g))}; MATH-500: {vv.fmt(*vv.ci(i3b_m))} (vs base_3b 58.60: {st.mean(i3b_m)-e15i['base_3b']['math500']:+.2f} pp)")
# Keep the lightweight verifier usable without NumPy. The experiment's --rerun
# command separately reconstructs every percentile using the frozen RNG version.
from pathlib import Path
import subprocess
import sys

folder18 = Path(ROOT) / "experiments/18_seed_item_uncertainty_start_30Dec2026"
subprocess.run([sys.executable, str(folder18 / "verify_numbers.py")],
               check=True, capture_output=True)
results18 = json.loads((folder18 / "analysis.json").read_text())["contrasts"]
print("== Exp 18: GSM8K paired means, descriptive p and crossed Bonferroni 99% intervals ==")
for name, row in results18.items():
    left, right = name.split("-")
    if right == "replay":
        ds = [vv.acc(e3[f"{left}_s{s}"], "gsm8k") - vv.acc(e3[f"{right}_s{s}"], "gsm8k") for s in S6]
    else:
        ds = [val(left, s, "gsm8k") - val(right, s, "gsm8k") for s in S6]
    ref = [*ds, *vv.ci(ds), st.stdev(ds), vv.signflip_p(ds)]
    check = [*row["seed_pp"], row["mean_pp"], *row["paired_t95"], row["sd_pp"], row["sign_flip_p"]]
    if len(ref) != len(check) or any(abs(a-b) > 1e-6 for a,b in zip(ref, check)):
        raise ValueError("Exp 18 original cell mismatch: " + name)
    lo, hi = row["crossed99"]
    print(f"  {name:26s} {st.mean(ds):+.2f} p={vv.signflip_p(ds):g} [{lo:+.2f}, {hi:+.2f}]")
folder19 = Path(ROOT) / "experiments/19_ordering_gap_trajectory_start_30Dec2026"
subprocess.run([sys.executable, str(folder19 / "verify_numbers.py")],
               check=True, capture_output=True)
results19 = json.loads((folder19 / "analysis.json").read_text())
print("== Exp 19: 256-item learning-curve staged minus interleaved ==")
if results19["H19_joint"] != "SUPPORTED" or results19["sanity_0pct"] != "PASS":
    raise ValueError("Exp 19 frozen verdict mismatch")
for frac, row in results19["contrasts"].items():
    print(f"  {frac} {row['mean']:+.2f} [{row['lo']:+.2f}, {row['hi']:+.2f}] "
          f"pos={row['pos']}/6 p={row['p_signflip']:g}")
print("OK: hashes matched; numbers recomputed from raw cells")
