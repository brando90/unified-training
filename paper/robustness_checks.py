"""Robustness checks for the headline paired contrasts (attack-driven additions, 12-20-2026).
For each contrast over the six paired seeds 1101-1106: mean difference and 95% t-CI (same function as the verifiers),
leave-one-seed-out range of the mean, exact minimum detectable effect (MDE) at 80% power for a two-sided paired t-test at
alpha = 0.05 using the observed SD of the paired differences (noncentral t; needs scipy), and the smallest symmetric margin m
such that the 90% CI lies inside [-m, +m] (the equivalence margin a two-one-sided-tests procedure at 5% could claim).
Inputs are the same sha256-pinned files as verify_paper_numbers.py. Usage: python3 paper/robustness_checks.py"""
import importlib.util, os, statistics as st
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
d03, d07, d08 = vv.load(vv.F03), vv.load(vv.F07), vv.load(F08)
e3 = d03["exp03"]; c04 = d03["exp04"]; c07 = {(x["arm"], x["seed"]): x for x in d07["cells"]}; c08 = {(x["arm"], x["seed"]): x for x in d08["cells"]}
S6 = range(1101, 1107)

def val08(arm, s, b):
    if s >= 1104: return c08[(arm, s)]["benches"][b]["acc"] * 100
    if arm == "joint_prefix_rl_tail": return c07[(arm, s)]["full"][b] * 100
    return vv.acc(c04[f"{arm}_s{s}"], b)

def val03(m, s, b): return vv.acc(e3[f"{m}_s{s}"], b)

def mde80(sd, n, alpha=0.05, power=0.80):
    """Smallest true mean difference detected with the given power by a two-sided paired t-test (noncentral t)."""
    df = n - 1; tc = sps.t.ppf(1 - alpha / 2, df)
    pw = lambda d: 1 - sps.nct.cdf(tc, df, d) + sps.nct.cdf(-tc, df, d)
    return brentq(lambda d: pw(d) - power, 0.01, 30) * sd / n ** 0.5

def report(label, d):
    n = len(d); m, lo, hi = vv.ci(d); sd = st.stdev(d)
    loso = [st.mean(d[:i] + d[i + 1:]) for i in range(n)]
    kept = sum((x > 0) == (m > 0) for x in loso)
    line = (f"  {label}: n={n} mean {m:+.2f} [{lo:+.2f}, {hi:+.2f}] p={vv.signflip_p(d):.5f}; SD of paired diffs {sd:.2f}; "
            f"leave-one-seed-out mean in [{min(loso):+.2f}, {max(loso):+.2f}] (sign kept in {kept}/{n})")
    if sps is not None:
        h90 = sps.t.ppf(0.95, n - 1) * sd / n ** 0.5
        line += f"; 80%-power MDE {mde80(sd, n):.2f} pp; 90% CI [{m - h90:+.2f}, {m + h90:+.2f}] so |diff| <= {abs(m) + h90:.2f} pp at 5% (TOST)"
    print(line)

print("== Exp 08 pooled n=6, stage_sorted - interleaved ==")
for b in ["gsm8k", "math500", "mmlu", "arc_easy"]:
    report(b, [val08("stage_sorted", s, b) - val08("interleaved", s, b) for s in S6])
print("== Exp 08 pooled n=6, joint_prefix_rl_tail - stage_sorted ==")
for b in ["gsm8k", "math500"]:
    report(b, [val08("joint_prefix_rl_tail", s, b) - val08("stage_sorted", s, b) for s in S6])
print("== Exp 03 n=6 (GSM8K) ==")
for x, y in [("jr1", "sequential"), ("jr1", "replay"), ("aioli", "replay"), ("aioli", "sequential"), ("replay", "sequential")]:
    report(f"{x}-{y}", [val03(x, s, "gsm8k") - val03(y, s, "gsm8k") for s in S6])
if sps is None: print("(scipy not installed: power and equivalence columns skipped)")
