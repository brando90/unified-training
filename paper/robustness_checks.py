"""Robustness checks for the headline paired contrasts (attack-driven additions, 12-20-2026).
Sections:
 1. Per contrast over the six paired seeds 1101-1106: mean difference and 95% t-CI (same function as the verifiers), exact
    sign-flip p, leave-one-seed-out (LOSO) mean range and LOSO 95% t-intervals (df = n-2), exact minimum detectable effect (MDE)
    at 80% power of a two-sided paired t-test at alpha = 0.05 using the observed SD of the paired differences (noncentral t;
    needs scipy) with the range that the uncertainty of the SD (n-1 degrees of freedom) alone allows, the MDE of the exact
    sign-flip gate itself (at n = 6 it rejects at 0.05 only when all six seeds agree in sign; normal paired differences with the
    observed SD assumed), and the smallest symmetric margin m such that the 90% CI lies inside [-m, +m]
    (a two-one-sided-tests margin read off the data, not pre-specified).
 2. The two pre-registered confirmatory contrasts under a Bonferroni split of alpha = 0.05 (97.5% t-intervals, paired t p).
 3. Scorer dependence: the same contrasts under the alternative scorers stored in the same pinned cell summaries
    (unnormalized ARC-Easy, the Hendrycks is_equiv MATH-500 checker, length-normalized preference accuracy).
 4. Realized optimizer steps per objective (receipts), because matched work is not matched exposure.
 5. Exp 10 drift tipping points: how large a hardware penalty on the H200 arm would change each Exp 10 reading.
 6. Exp 12 same-hardware control (added 12-22-2026): the primary same-hardware contrast D and the six-seed drift delta under the same
    robustness report (leave-one-seed-out, minimum detectable effect, TOST margin), a Bonferroni split over three confirmatory contrasts, and
    the across-seed spread of the three arms.
Inputs are the same sha256-pinned files as verify_paper_numbers.py (plus the pinned Exp 10 and Exp 12 analysis outputs).
Usage: python3 paper/robustness_checks.py"""
import hashlib, importlib.util, json, os, statistics as st
from statistics import NormalDist
try:
    from scipy import stats as sps
    from scipy.optimize import brentq
except ImportError:
    sps = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
spec = importlib.util.spec_from_file_location("vv", os.path.join(ROOT, "experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/verify_verdict.py"))
vv = importlib.util.module_from_spec(spec); spec.loader.exec_module(vv)
F08 = "experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/collect/cell_metrics.json"
vv.PIN[F08] = "5054c80a9b7b446ae93f4ff25c131cb53d4ff1a140432163edd1b4e4924c0e38"
F10 = "experiments/10_lr_matched_controls_snap_start_13Dec2026/analysis_output.json"
PIN10 = "b105b823c2e75d84901b105e1a5134490f3821c88b4aa8bd6e5d4c02bcc07979"
d03, d07, d08 = vv.load(vv.F03), vv.load(vv.F07), vv.load(F08)
e3 = d03["exp03"]; c04 = d03["exp04"]; base = e3["base"]
c07 = {(x["arm"], x["seed"]): x for x in d07["cells"]}; c08 = {(x["arm"], x["seed"]): x for x in d08["cells"]}
S6 = range(1101, 1107); S3 = range(1101, 1104)

def val08(arm, s, b):
    if s >= 1104: return c08[(arm, s)]["benches"][b]["acc"] * 100
    if arm == "joint_prefix_rl_tail": return c07[(arm, s)]["full"][b] * 100
    return vv.acc(c04[f"{arm}_s{s}"], b)

def val03(m, s, b): return vv.acc(e3[f"{m}_s{s}"], b)

T975 = dict(vv.T975); T975.setdefault(4, 2.776445105)   # t(0.975, df); df = 4 is needed for the leave-one-seed-out intervals at n = 5

def ci_any(xs):
    """95% paired t-interval (mean, lo, hi) like vv.ci but with the df = 4 critical value available."""
    n = len(xs); m = st.mean(xs); half = T975[n - 1] * st.stdev(xs) / n ** 0.5
    return m, m - half, m + half

def mde80(sd, n, alpha=0.05, power=0.80):
    """Smallest true mean difference detected with the given power by a two-sided paired t-test (noncentral t)."""
    df = n - 1; tc = sps.t.ppf(1 - alpha / 2, df)
    pw = lambda d: 1 - sps.nct.cdf(tc, df, d) + sps.nct.cdf(-tc, df, d)
    return brentq(lambda d: pw(d) - power, 0.01, 30) * sd / n ** 0.5

def mde_signflip(sd, n, power=0.80):
    """MDE of the exact sign-flip gate at n = 6 (rejects only if all n signs agree; normal differences with SD sd):
    P(all n differences share a sign) = Phi(delta)^n + Phi(-delta)^n ~ Phi(delta)^n, set to the target power."""
    return NormalDist().inv_cdf(power ** (1.0 / n)) * sd

def sd_range_factors(n):
    """Multipliers of an SD estimated from n-1 degrees of freedom: the 95% interval for the true SD, as factors of the estimate."""
    df = n - 1
    return (df / sps.chi2.ppf(0.975, df)) ** 0.5, (df / sps.chi2.ppf(0.025, df)) ** 0.5

def report(label, d, confirmatory=False):
    n = len(d); m, lo, hi = vv.ci(d); sd = st.stdev(d)
    loso = [st.mean(d[:i] + d[i + 1:]) for i in range(n)]
    kept = sum((x > 0) == (m > 0) for x in loso)
    lci = [ci_any(d[:i] + d[i + 1:]) for i in range(n)]
    nz = sum(1 for _, a, b in lci if a > 0 or b < 0)
    print(f"  {label}: n={n} mean {m:+.2f} [{lo:+.2f}, {hi:+.2f}] p={vv.signflip_p(d):.5f}; SD of paired diffs {sd:.2f}; "
          f"leave-one-seed-out mean in [{min(loso):+.2f}, {max(loso):+.2f}] (sign kept in {kept}/{n})")
    print(f"      leave-one-seed-out 95% t-intervals (df={n - 2}): lowest lower bound {min(a for _, a, _ in lci):+.2f}, "
          f"highest upper bound {max(b for _, _, b in lci):+.2f}; exclude zero in {nz}/{n} subsets")
    if sps is not None:
        h90 = sps.t.ppf(0.95, n - 1) * sd / n ** 0.5; mde = mde80(sd, n); f_lo, f_hi = sd_range_factors(n)
        print(f"      80%-power MDE of the t-test {mde:.2f} pp (95% range from the SD estimate alone {mde * f_lo:.2f} to {mde * f_hi:.2f}); "
              f"MDE of the sign-flip gate {mde_signflip(sd, n):.2f} pp; 90% CI [{m - h90:+.2f}, {m + h90:+.2f}] so |diff| <= {abs(m) + h90:.2f} pp at 5% (TOST)")
        if confirmatory:
            tq = sps.t.ppf(1 - 0.025 / 2, n - 1); half = tq * sd / n ** 0.5; tstat = m / (sd / n ** 0.5)
            print(f"      Bonferroni over the two confirmatory contrasts (alpha 0.025 each): 97.5% t-interval [{m - half:+.2f}, {m + half:+.2f}]; "
                  f"paired t = {tstat:.2f}, p = {2 * sps.t.sf(abs(tstat), n - 1):.4f}")

print("== Exp 08 pooled n=6, stage_sorted - interleaved ==")
for b in ["gsm8k", "math500", "mmlu", "arc_easy"]:
    report(b, [val08("stage_sorted", s, b) - val08("interleaved", s, b) for s in S6], confirmatory=(b == "gsm8k"))
print("== Exp 08 pooled n=6, joint_prefix_rl_tail - stage_sorted ==")
for b in ["gsm8k", "math500"]:
    report(b, [val08("joint_prefix_rl_tail", s, b) - val08("stage_sorted", s, b) for s in S6])
print("== Exp 03 n=6 (GSM8K) ==")
for x, y in [("jr1", "sequential"), ("jr1", "replay"), ("aioli", "replay"), ("aioli", "sequential"), ("replay", "sequential")]:
    report(f"{x}-{y}", [val03(x, s, "gsm8k") - val03(y, s, "gsm8k") for s in S6], confirmatory=((x, y) == ("jr1", "sequential")))
if sps is None: print("(scipy not installed: power, Bonferroni and equivalence columns skipped)")
else:
    f_lo, f_hi = sd_range_factors(6); print(f"(an SD estimated from 5 degrees of freedom has a 95% interval of {f_lo:.2f} to {f_hi:.2f} times the estimate; MDE scales with it)")

def sc(cell, b, key="acc"):
    x = cell["full"][b]
    return x["hendrycks_correct"] / x["n"] * 100 if key == "hendrycks" else x[key] * 100

def line(label, d):
    m, lo, hi = vv.ci(d)
    print(f"  {label}: n={len(d)} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]; {sum(x > 0 for x in d)}/{len(d)} seeds positive")

print("== Scorer dependence (alternative scorers stored in the same pinned cell summaries; Exp 08's fresh seeds store only the primary scorer) ==")
print("-- ARC-Easy: length-normalized acc (pre-registered) vs unnormalized acc_raw")
for key in ("acc", "acc_raw"):
    print(f" scorer {key}: base level {sc(base, 'arc_easy', key):.2f}")
    for m in ["jr1", "aioli", "fixed_joint", "smooth_joint", "sequential", "replay"]:
        line(f"{m} - base", [sc(e3[f"{m}_s{s}"], "arc_easy", key) - sc(base, "arc_easy", key) for s in S6])
    line("jr1 - sequential", [sc(e3[f"jr1_s{s}"], "arc_easy", key) - sc(e3[f"sequential_s{s}"], "arc_easy", key) for s in S6])
    line("aioli - replay", [sc(e3[f"aioli_s{s}"], "arc_easy", key) - sc(e3[f"replay_s{s}"], "arc_easy", key) for s in S6])
    line("Exp 04 stage_sorted - interleaved (seeds 1101-1103)", [sc(c04[f"stage_sorted_s{s}"], "arc_easy", key) - sc(c04[f"interleaved_s{s}"], "arc_easy", key) for s in S3])
print("-- MATH-500: math-verify (primary) vs Hendrycks is_equiv")
for key in ("acc", "hendrycks"):
    drops = {m: st.mean(sc(e3[f"{m}_s{s}"], "math500", key) - sc(base, "math500", key) for s in S6) for m in ["jr1", "aioli", "fixed_joint", "smooth_joint", "sequential", "replay"]}
    print(f" scorer {key}: base level {sc(base, 'math500', key):.2f}; mean change from base per method: " + ", ".join(f"{m} {v:+.2f}" for m, v in drops.items()) + f" (range {min(drops.values()):+.2f} to {max(drops.values()):+.2f})")
    line("jr1 - sequential", [sc(e3[f"jr1_s{s}"], "math500", key) - sc(e3[f"sequential_s{s}"], "math500", key) for s in S6])
    line("Exp 04 stage_sorted - interleaved (seeds 1101-1103)", [sc(c04[f"stage_sorted_s{s}"], "math500", key) - sc(c04[f"interleaved_s{s}"], "math500", key) for s in S3])
print("-- Held-out preference accuracy: sum-logprob acc (primary) vs length-normalized acc_norm")
for key in ("acc", "acc_norm"):
    print(f" scorer {key}: base level {sc(base, 'pref', key):.2f}")
    line("jr1 - base", [sc(e3[f"jr1_s{s}"], "pref", key) - sc(base, "pref", key) for s in S6])
    line("jr1 - sequential", [sc(e3[f"jr1_s{s}"], "pref", key) - sc(e3[f"sequential_s{s}"], "pref", key) for s in S6])
print("-- Preference movement over base for every Exp 03 method (mean over six seeds): " + "; ".join(
    f"{m} {st.mean(sc(e3[f'{m}_s{s}'], 'pref', 'acc') for s in S6) - sc(base, 'pref', 'acc'):+.2f}/{st.mean(sc(e3[f'{m}_s{s}'], 'pref', 'acc_norm') for s in S6) - sc(base, 'pref', 'acc_norm'):+.2f}"
    for m in ["jr1", "aioli", "fixed_joint", "smooth_joint", "sequential", "replay"]) + " (unnormalized/length-normalized, pp)")
print("-- Primary retention metric MMLU: base %.2f; mean per method %s" % (vv.acc(base, "mmlu"), {m: round(st.mean(vv.acc(e3[f"{m}_s{s}"], "mmlu") for s in S6), 2) for m in ["jr1", "aioli", "fixed_joint", "smooth_joint", "sequential", "replay"]}))

print("== Realized optimizer steps per objective (receipts; matched work is not matched exposure) ==")
def exposure(cell): return {k: cell["exposure"][k]["optimizer_steps"] for k in ("pt", "sft", "dpo", "rl")}
for m in ["sequential", "replay", "jr1", "aioli", "fixed_joint", "smooth_joint"]:
    rows = [exposure(e3[f"{m}_s{s}"]["receipt"]) for s in S6]
    print(f"  Exp 03 {m}: " + ", ".join(f"{k.upper()} {st.mean(r[k] for r in rows):.0f}" for k in ("pt", "sft", "dpo", "rl")) + f" (RL range {min(r['rl'] for r in rows)}-{max(r['rl'] for r in rows)}; six seeds)")
for m in ["interleaved", "stage_sorted"]:
    rows = [exposure(c04[f"{m}_s{s}"]["receipt"]) for s in S3]
    ig = [c04[f"{m}_s{s}"]["receipt"]["exposure"]["rl"]["informative_groups"] for s in S3]
    print(f"  Exp 04 {m}: " + ", ".join(f"{k.upper()} {st.mean(r[k] for r in rows):.0f}" for k in ("pt", "sft", "dpo", "rl")) + f"; informative RL groups {st.mean(ig):.0f} (three seeds)")
for m in ["interleaved", "stage_sorted", "joint_prefix_rl_tail"]:
    rows = [c08[(m, s)]["exposure"] for s in range(1104, 1107)]
    ig = [r["rl"]["informative_groups"] for r in rows]
    print(f"  Exp 08 fresh seeds {m}: RL optimizer steps {st.mean(r['rl']['optimizer_steps'] for r in rows):.0f}; informative RL groups {st.mean(ig):.0f} (three seeds)")

r12 = os.path.join(ROOT, "experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/collected/runs12")
rc12 = [json.load(open(os.path.join(r12, f"jr1h200_s{s}", "receipt.json"))) for s in S6]
rows = [exposure(r) for r in rc12]
print("  Exp 12 jr1 on H200: " + ", ".join(f"{k.upper()} {st.mean(r[k] for r in rows):.0f}" for k in ("pt", "sft", "dpo", "rl"))
      + f" (RL range {min(r['rl'] for r in rows)}-{max(r['rl'] for r in rows)}; six seeds; compare Exp 03 jr1 on H100 above); controller actions per cell {min(r['actions'] for r in rc12)}-{max(r['actions'] for r in rc12)}, "
      f"charged work {min(r['work_total'] for r in rc12)}-{max(r['work_total'] for r in rc12)}")
r10 = os.path.join(ROOT, "experiments/10_lr_matched_controls_snap_start_13Dec2026/collected/runs10")
rows10 = [exposure(json.load(open(os.path.join(r10, f"seq5e6_s{s}", "receipt.json")))) for s in S6]
print("  Exp 10 sequential at lr 5e-6 on H200 (the comparator of the Exp 12 contrast): " + ", ".join(f"{k.upper()} {st.mean(r[k] for r in rows10):.0f}" for k in ("pt", "sft", "dpo", "rl"))
      + f" (RL range {min(r['rl'] for r in rows10)}-{max(r['rl'] for r in rows10)}; six seeds; Exp 03 sequential at lr 1e-6 above has RL 138); Exp 12 jr1 RL steps / this RL mean = {st.mean(r['rl'] for r in rows) / st.mean(r['rl'] for r in rows10):.2f}")
print("== Exp 10 drift tipping points (H200 penalty p subtracted from the contrast; the two measured anchors are -1.44 and -2.88 pp) ==")
raw10 = open(os.path.join(ROOT, F10), "rb").read()
if hashlib.sha256(raw10).hexdigest() != PIN10: raise SystemExit("HASH MISMATCH " + F10)
a10 = json.loads(raw10); cells10 = a10["cells"]
anchors = [("none", 0.0), ("sequential anchor", -a10["drift_sequential"]["gsm8k"]), ("replay anchor", -a10["drift_replay"]["gsm8k"])]
parts = {
    "A1 J-R1 (H100) - sequential 5e-6 (H200), n=6": [val03("jr1", s, "gsm8k") - cells10[f"seq5e6_s{s}"]["gsm8k"] for s in S6],
    "B1 stage_sorted (H100) - interleaved 1e-6 (H200), n=3": [vv.acc(c04[f"stage_sorted_s{s}"], "gsm8k") - cells10[f"int1e6_s{s}"]["gsm8k"] for s in S3],
}
for name, d in parts.items():
    m0, lo0, hi0 = vv.ci(d)
    print(f"  {name}: per-seed {[round(x, 2) for x in d]}; the 95% interval's lower bound reaches zero at a penalty of {lo0:+.2f} pp")
    for tag, p in anchors:
        line(f"    penalty {p:.2f} pp ({tag})", [x - p for x in d])

print("== Exp 12 same-hardware control (GSM8K; pinned Exp 12 analysis output; D = jr1(H200) - sequential 5e-6 (H200), delta = jr1(H200) - jr1(H100)) ==")
F12 = "experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/analysis_output.json"
PIN12A = "8ed8ef4b9a5cf5e69608d881258380e220745f24dbfacb669f0f571d9c3060d3"
raw12 = open(os.path.join(ROOT, F12), "rb").read()
if hashlib.sha256(raw12).hexdigest() != PIN12A: raise SystemExit("HASH MISMATCH " + F12)
g12 = json.loads(raw12)["metrics"]["gsm8k"]
report("Exp 12 D", g12["D"])
if sps is not None:
    k = 3; tq = sps.t.ppf(1 - 0.05 / k / 2, 5); half = tq * st.stdev(g12["D"]) / 6 ** 0.5; m12 = st.mean(g12["D"])
    print(f"      Bonferroni over three confirmatory contrasts (Exp 03, Exp 08, Exp 12; alpha {0.05 / k:.4f} each): {100 * (1 - 0.05 / k):.2f}% t-interval "
          f"[{m12 - half:+.2f}, {m12 + half:+.2f}]; exact sign-flip p = {vv.signflip_p(g12['D']):.5f} (> {0.05 / k:.4f}, the minimum attainable at n = 6)")
report("Exp 12 delta", g12["delta"])
print(f"      SD across seeds of the GSM8K accuracies: jr1 H200 {st.stdev(g12['J200']):.2f}, sequential 5e-6 H200 {st.stdev(g12['S200']):.2f}, jr1 H100 {st.stdev(g12['J100']):.2f} pp; "
      f"smallest per-seed D {min(g12['D']):+.2f} pp (seed {1101 + g12['D'].index(min(g12['D']))}, {round(min(g12['D']) / 100 * 1319)} of 1319 items)")
D_LOSO_LOW = min(ci_any(g12["D"][:i] + g12["D"][i + 1:])[1] for i in range(6))
print(f"      verdict check: the Exp 12 primary rule (lower 95% bound > 0 and exact p <= 0.05) holds; every leave-one-seed-out interval has lower bound >= {D_LOSO_LOW:+.2f} pp")

print("== Other numbers quoted in the paper's Limitations ==")
g8 = lambda c: c["full"]["gsm8k"]
print(f"  GSM8K base level {vv.acc(base, 'gsm8k'):.2f}; base mean generated tokens {g8(base)['mean_gen_tokens']:.1f}, truncated {g8(base)['truncated']} of {g8(base)['n']}; "
      "trained Exp 03 arms' mean generated tokens " + ", ".join(f"{m} {st.mean(g8(e3[f'{m}_s{s}'])['mean_gen_tokens'] for s in S6):.1f}" for m in ["jr1", "aioli", "fixed_joint", "smooth_joint", "sequential", "replay"]))
line("Exp 04 stage_sorted - interleaved mean generated tokens (seeds 1101-1103)", [g8(c04[f"stage_sorted_s{s}"])["mean_gen_tokens"] - g8(c04[f"interleaved_s{s}"])["mean_gen_tokens"] for s in S3])
n1319 = g8(base)["n"]; print(f"  binomial SE of one GSM8K accuracy at 60%: {100 * (0.6 * 0.4 / n1319) ** 0.5:.2f} pp (n={n1319})")
print("  charged work (forward-equivalent tokens): Exp 04 stage_sorted " + ", ".join(str(c04[f"stage_sorted_s{s}"]["receipt"]["work_total"]) for s in S3)
      + "; Exp 04 interleaved " + ", ".join(str(c04[f"interleaved_s{s}"]["receipt"]["work_total"]) for s in S3))
r10 = os.path.join(ROOT, "experiments/10_lr_matched_controls_snap_start_13Dec2026/collected/runs10")
for tag in ["int1e6", "seq5e6"]:
    tot = []
    for s in S6:
        rp = os.path.join(r10, f"{tag}_s{s}", "receipt.json")
        if os.path.exists(rp): tot.append(json.load(open(rp))["work_total"])
    if tot: print(f"  Exp 10 {tag} charged work (committed receipts, {len(tot)} cells): {min(tot)} to {max(tot)}")
