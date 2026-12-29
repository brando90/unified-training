"""Figure 2: Complete Exp 14 (16/16) order x LR / second-schedule generalization and Exp 16 (9/9) within-RL LR & KL mechanism.
Usage: python3 make_fig2.py -> figs/fig2_mechanism_exp14_exp16.pdf"""
import hashlib
import json
import os
import statistics as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
F04 = os.path.join(ROOT, "experiments/03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json")
F08 = os.path.join(ROOT, "experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/collect/cell_metrics.json")
F14 = os.path.join(ROOT, "experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/harvest_12-29-2026.json")
F16 = os.path.join(ROOT, "experiments/16_rl_mechanism_lr_kl_entropy_start_25Dec2026/harvest_12-29-2026.json")

assert hashlib.sha256(open(F14, "rb").read()).hexdigest() == "a6568c8821f366b41c2bc18d0098291527ee2cac8534e15be61a62c60f3ab307"
assert hashlib.sha256(open(F16, "rb").read()).hexdigest() == "44e62f7719a30ce6cba4d044a7e2d1df5786ce73b26388817ee9a58b4af1d9e3"

d03 = json.load(open(F04))
c04 = d03["exp04"]
c08 = {(x["arm"], x["seed"]): x for x in json.load(open(F08))["cells"]}
e14 = json.load(open(F14))["cells"]
e16 = json.load(open(F16))["cells"]

base_gsm = d03["exp03"]["base"]["full"]["gsm8k"]["acc"] * 100.0
base_math = d03["exp03"]["base"]["full"]["math500"]["acc"] * 100.0

T975 = {2: 4.302652729911275, 5: 2.5705818366147395}


def mean_ci(vals):
    m = st.mean(vals)
    sd = st.stdev(vals)
    half = T975[len(vals) - 1] * sd / (len(vals) ** 0.5)
    return m, half


def ss5e6(s):
    if s <= 1103:
        return c04[f"stage_sorted_s{s}"]["full"]["gsm8k"]["acc"] * 100.0
    return c08[("stage_sorted", s)]["benches"]["gsm8k"]["acc"] * 100.0


def int5e6(s):
    if s <= 1103:
        return c04[f"interleaved_s{s}"]["full"]["gsm8k"]["acc"] * 100.0
    return c08[("interleaved", s)]["benches"]["gsm8k"]["acc"] * 100.0


S3 = (1101, 1102, 1103)
S6 = (1101, 1102, 1103, 1104, 1105, 1106)

plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.15, 1.15]}, constrained_layout=True)

# Panel (a): Exp 14 + Exp 08 GSM8K across Schedule & Peak-LR Regimes (H100)
groups = [
    ("Sched 1\nlr 5e-6\n(n=6)", [int5e6(s) for s in S6], [ss5e6(s) for s in S6], "+10.12 pp*"),
    ("Sched 1\nlr 1e-6\n(n=6 / n=3)", [e14[f"interleaved_lr1e-6_s{s}"]["gsm8k"] for s in S6], [e14[f"stage_sorted_lr1e-6_s{s}"]["gsm8k"] for s in S3], "+1.09 pp n.s."),
    ("Sched 2\nlr 5e-6\n(n=3)", [e14[f"interleaved_sched2_s{s}"]["gsm8k"] for s in S3], [e14[f"stage_sorted_sched2_s{s}"]["gsm8k"] for s in S3], "+9.60 pp"),
]
w = 0.30
for i, (lab, iv, sv, delta_txt) in enumerate(groups):
    im, ie = mean_ci(iv)
    sm, se = mean_ci(sv)
    ax1.bar(i - w / 2, im, w, yerr=ie, capsize=2.5, color="#4C72B0", alpha=0.9, label="interleaved" if i == 0 else None)
    ax1.bar(i + w / 2, sm, w, yerr=se, capsize=2.5, color="#DD8452", alpha=0.9, label="stage_sorted" if i == 0 else None)
    for k, v in enumerate(iv):
        ax1.scatter(i - w / 2 + (k - (len(iv) - 1) / 2) * 0.03, v, s=11, color="#1F3B63", zorder=4, alpha=0.8)
    for k, v in enumerate(sv):
        ax1.scatter(i + w / 2 + (k - (len(sv) - 1) / 2) * 0.04, v, s=11, color="#7A3E12", zorder=4, alpha=0.8)
    top = max(max(iv), max(sv), sm + se) + 1.0
    ax1.text(i, top, delta_txt, ha="center", va="bottom", fontsize=7.3, fontweight="bold")

# Anchor point on Sched 1 lr 5e-6
ax1.scatter(0 + w / 2 + 0.12, e14["anchor_stage_sorted_s1101"]["gsm8k"], marker="D", s=26, color="#2CA02C", edgecolor="k", linewidths=0.5, zorder=5, label="Exp 14 anchor (+1.29 pp)")
ax1.axhline(base_gsm, color="k", ls="--", lw=0.9, label="base (60.58%)")
ax1.set_xticks(range(len(groups)))
ax1.set_xticklabels([g[0] for g in groups], fontsize=8)
ax1.set_ylim(54, 86)
ax1.set_ylabel("GSM8K test acc. (%, n=1,319)")
ax1.set_title("(a) Exp 14 (16/16): staged $-$ interleaved", fontsize=8.6)
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=6.5, loc="upper center", ncol=2, columnspacing=0.6, handlelength=1.1, framealpha=0.92)

# Panel (b): Exp 16 (9/9 complete) Causal Within-RL LR & KL Mechanism
arms16 = [
    ("logged\n(cos, KL=0)", "stage_sorted_logged", "#DD8452"),
    ("rl_const_lr\n(5e-6 RL)", "stage_sorted_rl_const_lr", "#C44E52"),
    ("rl_kl002\n(cos, KL=0.02)", "stage_sorted_rl_kl002", "#55A868"),
]
ax2_r = ax2.twinx()
w2 = 0.24
for i, (lab, key, col) in enumerate(arms16):
    gsm_v = [e16[f"{key}_s{s}"]["gsm8k"] for s in S3]
    math_v = [e16[f"{key}_s{s}"]["math500"] for s in S3]
    m1_v = [e16[f"{key}_s{s}"]["m1"] for s in S3]
    ax2.bar(i - w2, st.mean(gsm_v), w2, color="#4C72B0", alpha=0.88, label="GSM8K (%)" if i == 0 else None)
    ax2.bar(i, st.mean(math_v), w2, color="#8172B3", alpha=0.88, label="MATH-500 (%)*" if i == 0 else None)
    for k, v in enumerate(gsm_v):
        ax2.scatter(i - w2 + (k - 1) * 0.04, v, s=12, color="#1F3B63", zorder=5)
    for k, v in enumerate(math_v):
        ax2.scatter(i + (k - 1) * 0.04, v, s=12, color="#3D2B6B", zorder=5)
    ax2_r.bar(i + w2, st.mean(m1_v), w2, color="#C44E52", alpha=0.75, hatch="///", edgecolor="#7A1C1F", linewidth=0.5, label="M1 gold NLL (nats)" if i == 0 else None)
    for k, v in enumerate(m1_v):
        ax2_r.scatter(i + w2 + (k - 1) * 0.04, v, s=12, color="#5C0E10", zorder=6)

ax2.axhline(base_math, color="#8172B3", ls=":", lw=0.95, label="base MATH-500 (45.2%)")
ax2.set_xticks(range(len(arms16)))
ax2.set_xticklabels([a[0] for a in arms16], fontsize=7.8)
ax2.set_ylim(0, 102)
ax2_r.set_ylim(0, 7.6)
ax2.set_ylabel("GSM8K (1,319) / MATH-500 (500) (%)")
ax2_r.set_ylabel("M1 gold rationale NLL (nats, lower=closer)", color="#7A1C1F", fontsize=7.8)
ax2_r.tick_params(axis="y", labelcolor="#7A1C1F", labelsize=7.8)
ax2.set_title("(b) Exp 16 (9/9, n=3): Within-RL LR & KL", fontsize=8.6)
ax2.grid(True, alpha=0.3)

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=6.3, loc="upper center", ncol=2, columnspacing=0.6, handlelength=1.1, framealpha=0.92)

out_pdf = os.path.join(os.path.dirname(__file__), "figs", "fig2_mechanism_exp14_exp16.pdf")
fig.savefig(out_pdf)
print("wrote", out_pdf)
