"""Figure 1: Exp 08 pooled (n=6) endpoints and paired contrasts. Reads experiments/08_*/analysis/analysis_final.json.
Usage: python3 make_fig1.py  -> figs/fig1_exp08.pdf"""
import json, glob, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = json.load(open(glob.glob("../experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/analysis/analysis_final.json")[0]))
assert A["audit"]["exp08_metrics_sha256"].startswith("5054c80a") and A["audit"]["all_9_complete"]
P = A["cohorts"]["pooled_n6"]; base = A["base"]
benches = [("gsm8k", "GSM8K"), ("math500", "MATH-500"), ("arc_easy", "ARC-Easy")]
arms = [("interleaved", "interleaved", "#4C72B0"), ("stage_sorted", "staged", "#DD8452"), ("joint_prefix_rl_tail", "joint prefix + RL tail", "#55A868")]
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.4, 1.2]}, constrained_layout=True)
w = 0.26
for j, (a, lab, col) in enumerate(arms):
    m = P["arms"][a]["metrics"]
    xs = [i + (j - 1) * w for i in range(len(benches))]
    mu = [100 * m[b]["mean"] for b, _ in benches]
    err = [[100 * (m[b]["mean"] - m[b]["ci_lo"]) for b, _ in benches], [100 * (m[b]["ci_hi"] - m[b]["mean"]) for b, _ in benches]]
    ax1.bar(xs, mu, w, yerr=err, capsize=2, color=col, label=lab)
for i, (b, _) in enumerate(benches):
    ax1.hlines(100 * base[b], i - 1.5 * w, i + 1.5 * w, colors="k", linestyles="--", lw=1, label="untouched base" if i == 0 else None)
ax1.set_xticks(range(len(benches))); ax1.set_xticklabels([t for _, t in benches]); ax1.set_ylim(30, 88)
ax1.set_ylabel("test accuracy (%)"); ax1.set_title("(a) arm means, n=6 seeds, 95% t-CI"); ax1.grid(True, alpha=0.3); ax1.legend(fontsize=7, loc="upper center", ncol=4, columnspacing=0.8, handlelength=1.2)
c = P["pairwise"]["stage_sorted_minus_interleaved"]["metrics"]
for i, (b, _) in enumerate(benches):
    ps = [100 * v for v in c[b]["per_seed"].values()]
    # dodge: spread the per-seed points horizontally (by seed order) and use transparency + outline so none overlap
    jit = [0.10 + 0.07 * (k - (len(ps) - 1) / 2) for k in range(len(ps))]
    ax2.scatter([i + 0.22 + j for j in jit], ps, s=16, color="gray", alpha=0.65, edgecolors="k", linewidths=0.4, zorder=3)
    ax2.errorbar(i - 0.08, 100 * c[b]["mean"], yerr=[[100 * (c[b]["mean"] - c[b]["ci_lo"])], [100 * (c[b]["ci_hi"] - c[b]["mean"])]], fmt="o", color="k", capsize=3)
ax2.axhline(0, color="k", lw=0.8); ax2.set_xticks([i + 0.2 for i in range(len(benches))]); ax2.set_xticklabels([t for _, t in benches], fontsize=8); ax2.set_xlim(-0.35, 2.85)
ax2.set_ylabel("staged $-$ interleaved (pp)"); ax2.set_title("(b) paired difference, n=6"); ax2.grid(True, alpha=0.3)
fig.savefig("figs/fig1_exp08.pdf"); print("wrote figs/fig1_exp08.pdf")
