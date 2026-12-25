# Exp 13 Results: Continuous-Metric and Format-Robust Re-Evaluation of Retained Checkpoints

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/13_continuous_metric_reeval_of_retained_checkpoints_start_21Dec2026/results.md>
**Status:** COMPLETE & INDEPENDENTLY VERIFIED (Amendment 01 CPU rescore + `verify_exp13.py --require-rescoring` **PASS**, `53/53` manifest cells, `52/52` full-metric cells with `52/52` item-level parity, `0` failures).
**Last updated:** 12-25-2026 (`America/Los_Angeles`)
**Code & evidence hashes:** [`SHA256SUMS.txt`](SHA256SUMS.txt); verified analysis [`qa/corrected_v1/analysis_exp13_corrected_v1.json`](qa/corrected_v1/analysis_exp13_corrected_v1.json) (`sha256: aa0036e46155280945475d5360d724ab613a1546716e148b13dc2b331558d1ec`); independent verification report [`qa/corrected_v1/verify_exp13_corrected_v1.json`](qa/corrected_v1/verify_exp13_corrected_v1.json) (`sha256: 16732784acfdf4e5d541c5f5f7ba8b4d0da31547eacf747d68a0321da2510140`).

## 1. Bottom Line (Mechanistic Divergence Between Accuracy and Reference Likelihood)

Re-evaluating all `52` retained final checkpoints (`Exps 03, 04, 08` + untouched `Qwen/Qwen2.5-1.5B` base) on Grade School Math 8K (GSM8K) test (`n = 1,319`) under four non-exact-match metrics — item-mean per-token gold negative log-likelihood (NLL, M1), `k = 8` sampled pass-rate / pass@8 / majority@8 (`T = 0.7`, M2), lenient & extractable format splits (M3), and an 8-shot base control (M4) — yields two decisive conclusions:

1. **The headline `+10.12 pp` staging advantage (`C1: stage_sorted - interleaved`, pooled `n = 6`) is NOT a format or greedy-parser artifact.** It survives lenient accuracy (`+10.02 pp [+7.31, +12.73]`, `lenient/strict = 0.990`), accuracy among extractable outputs (`+9.93 pp [+7.22, +12.64]`, `ratio = 0.982`), `k = 8` sampled mean pass-rate (`+14.27 pp [+12.50, +16.04]`, `p = 0.03125`), `pass@8` (`+3.23 pp [+1.41, +5.06]`), and `majority@8` (`+7.10 pp [+5.87, +8.33]`), and is confirmed by the `n = 1,319` item bootstrap (`strict_em +10.12 [+8.64, +11.60]`, `pass_rate +14.27 [+13.28, +15.27]`, `lenient +10.02 [+8.55, +11.50]`).
2. **Per-token gold rationale NLL REVERSES wherever concentrated late reinforcement learning (RL) improves reasoning accuracy.** Under the pre-registered `higher = better` (`-NLL`) orientation, `stage_sorted - interleaved` is **`-0.464 nats [-0.571, -0.357]`** (`p = 0.03125`, `6/6` seeds worse gold NLL for `stage_sorted`; item bootstrap `-0.464 [-0.475, -0.453]`), causing C1's strict four-metric pre-registered verdict to be **`FAILS`**. The exact same NLL reversal appears in Exp 03 wherever staged replay beats another arm (`C6 replay - sequential`: strict EM `+5.04 pp`, pass-rate `+7.51 pp`, `-NLL = -0.070 nats [-0.101, -0.038]`; `C4 jr1 - replay`: strict EM `-2.14 pp`, pass-rate `-3.05 pp`, `-NLL = +0.090 nats [+0.058, +0.122]`), whereas final answer-token NLL (`-nll_ans`) does **not** reverse (`C1: -0.007 nats [-0.026, +0.012]`, `p = 0.375`). As a *post hoc* explanation (not causally isolated here, since policy entropy and KL divergence were not logged), this pattern is consistent with rationale-style off-policy drift under KL-free late RL without SFT anchoring.
3. **Amendment 01 truncation correction changes `0/14` verdicts.** Setting all `1,418` truncated sampled completions across the `52` full cells (including `681` in `exp03_base`) to incorrect and excluding them from majority votes lowers `exp03_base` sampled `pass_rate` from `44.14%` to `43.57%` (`-0.57 pp`, raising all `C7_*_minus_base` pass-rate gaps by `+0.56` to `+0.57 pp`) and shifts `C1` pass-rate by only `-0.005 pp` (`+14.277` → `+14.272 pp`).

## 2. All 12 Frozen Contrasts + 2 Exploratory Sub-Cohorts (Corrected v1)

Subtraction order is always `A - B`. Accuracies are in percentage points (pp); `nll_tok` is oriented `higher = better` (`-NLL` in nats, so negative means `A` has higher/worse gold NLL than `B`). `C1a` and `C1b` were added after `PREREG.md` freeze and are explicitly marked **exploratory** per [`AMENDMENT_01.md`](AMENDMENT_01.md) §2.

| Contrast (`A - B`) | Scope | `n` | Verdict | Strict EM [95% CI] | Lenient | Acc\|Ext | Pass Rate (`k=8`) [95% CI] | Pass@8 | Maj@8 | `-NLL_tok` (nats) [95% CI] | Exact `p` | Format-Driven? |
|---|---|---:|---|---|---|---|---|---|---|---|---:|---|
| **C1** `stage_sorted - interleaved` | Frozen | 6 | **FAILS** (NLL rev.) | `+10.12 [+7.48, +12.76]` | `+10.02` | `+9.93` | `+14.27 [+12.50, +16.04]` | `+3.23` | `+7.10` | **`-0.464 [-0.571, -0.357]`** | `0.03125` | No (`0.990 / 0.982`) |
| **C1a** `stage_sorted - interleaved` (Exp 04) | Exploratory | 3 | FAILS (NLL rev.) | `+10.34 [+6.34, +14.33]` | `+10.21` | `+9.99` | `+14.19 [+9.51, +18.86]` | `+2.50` | `+7.56` | `-0.446 [-0.751, -0.141]` | `0.25000` | No (`0.988 / 0.967`) |
| **C1b** `stage_sorted - interleaved` (Exp 08) | Exploratory | 3 | FAILS (NLL rev.) | `+9.91 [+0.92, +18.89]` | `+9.83` | `+9.88` | `+14.36 [+9.68, +19.04]` | `+3.97` | `+6.65` | `-0.482 [-0.730, -0.234]` | `0.25000` | No (`0.992 / 0.997`) |
| **C2** `stage_sorted - joint_prefix_rl_tail` | Frozen | 3 | **SURVIVES** (`0`) | `+1.54 [-4.67, +7.76]` | `+1.54` | `+1.56` | `+1.70 [-6.08, +9.47]` | `+1.59` | `+0.91` | `-0.074 [-0.193, +0.045]` | `0.50000` | n/a (`paper=0`) |
| **C3** `jr1 - sequential` | Frozen | 6 | **SURVIVES** (`+`) | `+2.91 [+1.34, +4.47]` | `+2.91` | `+2.95` | `+4.46 [+3.74, +5.18]` | `+1.31` | `+1.44` | `+0.020 [+0.016, +0.025]` | `0.03125` | No (`1.000 / 1.014`) |
| **C4** `jr1 - replay` | Frozen | 6 | **FAILS** (NLL rev.) | `-2.14 [-3.43, -0.84]` | `-2.08` | `-2.10` | `-3.05 [-4.65, -1.46]` | `-0.97` | `-2.97` | **`+0.090 [+0.058, +0.122]`** | `0.03125` | No (`0.976 / 0.984`) |
| **C5** `aioli - replay` | Frozen | 6 | **PARTIAL** (`0`) | `-0.61 [-2.77, +1.56]` | `-0.52` | `-0.63` | `-4.98 [-6.26, -3.71]` | `-0.87` | `-2.55` | `+0.087 [+0.057, +0.118]` | `0.62500` | n/a (`paper=0`) |
| **C6** `replay - sequential` | Frozen | 6 | **FAILS** (NLL rev.) | `+5.04 [+3.20, +6.89]` | `+4.99` | `+5.05` | `+7.51 [+6.31, +8.71]` | `+2.29` | `+4.41` | **`-0.070 [-0.101, -0.038]`** | `0.03125` | No (`0.990 / 1.001`) |
| **C7** `jr1 - base` | Frozen | 6 | **PARTIAL** | `+2.62 [+1.53, +3.71]` | `+0.80` | `+6.46` | `+13.36 [+12.89, +13.84]` | `+0.13` | `-0.61` | `+0.099 [+0.096, +0.102]` | `0.03125` | Yes (`len/str = 0.304`) |
| **C7** `replay - base` | Frozen | 6 | **PARTIAL** | `+4.75 [+3.06, +6.44]` | `+2.88` | `+8.56` | `+16.42 [+14.99, +17.84]` | `+1.10` | `+2.36` | `+0.009 [-0.022, +0.040]` | `0.03125` | No (`0.606 / 1.802`) |
| **C7** `sequential - base` | Frozen | 6 | **FAILS** (`0`) | `-0.29 [-0.97, +0.39]` | `-2.11` | `+3.51` | `+8.91 [+8.04, +9.77]` | `-1.19` | `-2.05` | `+0.079 [+0.075, +0.082]` | `0.31250` | n/a (`paper=0`) |
| **C7** `aioli - base` | Frozen | 6 | **SURVIVES** (`+`) | `+4.14 [+3.36, +4.93]` | `+2.36` | `+7.93` | `+11.43 [+11.14, +11.72]` | `+0.23` | `-0.19` | `+0.096 [+0.096, +0.097]` | `0.03125` | No (`0.570 / 1.913`) |
| **C7** `fixed_joint - base` | Frozen | 6 | **SURVIVES** (`+`) | `+3.23 [+2.41, +4.06]` | `+1.43` | `+7.08` | `+10.82 [+10.38, +11.25]` | `+0.24` | `-0.30` | `+0.098 [+0.097, +0.099]` | `0.03125` | Yes (`len/str = 0.441`) |
| **C7** `smooth_joint - base` | Frozen | 6 | **SURVIVES** (`+`) | `+4.02 [+3.15, +4.88]` | `+2.24` | `+7.97` | `+15.86 [+14.77, +16.95]` | `+0.20` | `+1.04` | `+0.089 [+0.087, +0.090]` | `0.03125` | No (`0.557 / 1.982`) |

## 3. C1 Paired Item Bootstrap (`n = 1,319`, 10,000 draws, seed 13) & Length Correlation

| Metric | Mean | 95% Percentile CI | Class |
|---|---:|---|---|
| `strict_em` (pp) | `+10.12` | `[+8.64, +11.60]` | `+` |
| `lenient` (pp) | `+10.02` | `[+8.55, +11.50]` | `+` |
| `pass_rate` (pp, corrected) | `+14.27` | `[+13.28, +15.27]` | `+` |
| `-NLL_tok` (nats) | `-0.464` | `[-0.475, -0.453]` | `-` |

Descriptive per-seed correlation between C1 strict EM gap and mean generated-token gap (`n = 6`): Pearson `r = 0.589`, Spearman `rho = 0.486`, Kendall `tau_b = 0.333`.

## 4. M4 8-Shot Base Control (`base_8shot`, Descriptive)

- **Protocol status:** `DEVIATION_DISCLOSED_NOT_FROZEN_COMPLIANT` (cached generation included the extra stop string `"\nQ:"` beyond the frozen stop `"\n\nQ:"`; CPU rescoring corrected lenient scoring to include the frozen strict-or term, leaving counts unchanged).
- **Scores (`n = 1,319`):** strict `864/1,319` (`65.50%`), lenient `887/1,319` (`67.25%`), extractable `1,241/1,319` (`94.09%`), truncated `49/1,319`, mean generated tokens `130.31`.
- **Compare zero-shot `exp03_base` (`n = 1,319`):** strict `799/1,319` (`60.58%`), lenient `824/1,319` (`62.47%`), extractable `407/1,319` (`30.86%`), corrected sampled `pass_rate` `43.57%` (original `44.14%`), `pass@8` `87.34%`, `maj@8` `72.02%`, mean generated tokens `310.91`.

## 5. Complete Denominators, Per-SKU Sensitivity & Accounting (`AMENDMENT_01.md` §4)

- **Manifest & parity:** `53/53` cells complete (`52` full + `1` M4 `base_8shot`), `52/52` passed both aggregate M0 count parity and item-level M0 parity (`1,319/1,319` stored items per cell). Scorer packages verified on Sherlock: `math-verify==0.9.0`, `latex2sympy2_extended==1.11.0`, `torch==2.6.0+cu124`, `transformers==4.57.6`.
- **Full attempt accounting (all GPU runs retained):** Array `56695172` (`11` completed, `40` OOM failed on 11–12 GB cards, `2` timed out on P100) + resubmission `56709476` (`42/42` completed on 24–32 GB cards) + duplicate array `56727788` (`1` completed `exp03_smooth_joint_s1102`, `2` cancelled) = **`50.9967` GPU wall-hours** across all Slurm attempts. Measured Python wall-time for the `52` full cells by GPU model (M4 `base_8shot` wall time not recorded):
  - `NVIDIA GeForce RTX 3090`: `43` cells, `23.0906` h (`83,126.2` s)
  - `Tesla V100-PCIE-32GB`: `5` cells, `8.5738` h (`30,865.6` s)
  - `Tesla V100S-PCIE-32GB`: `4` cells, `6.2509` h (`22,503.1` s)
  - **Total measured Python wall-time (`52` full cells):** **`37.9152` h** (mixed GPUs; not equated with the frozen 24 H100-hour budget).
- **Same-GPU pair counts per contrast:** `C1: 3/6`, `C1a: 2/3`, `C1b: 1/3`, `C2: 1/3`, `C3: 6/6`, `C4: 4/6`, `C5: 4/6`, `C6: 4/6`, `C7_replay/fixed_joint: 1/6`, `C7_other: 0/6`. On C1, the `3/6` same-GPU RTX 3090 pairs show a slightly *larger* effect (`pass_rate +15.12 pp`, `-NLL_tok -0.518 nats`) than the `3/6` cross-GPU pairs (`+13.43 pp`, `-0.410 nats`), confirming GPU mixing did not manufacture the gap. Full per-pair sensitivity breakdown is stored in [`qa/corrected_v1/verify_exp13_corrected_v1.json`](qa/corrected_v1/verify_exp13_corrected_v1.json).
- **Informational M0(b) greedy regeneration flags (`> 5 / 1,319` cross-SKU difference from H100 stored counts):** Two Phase-1 cells triggered `flag_over_5: true` on RTX 3090 (`exp04_interleaved_s1103`: `+13` items; `exp08_interleaved_s1104`: `-11` items), attributable to cross-SKU greedy tie-breaking; exact M0(a) stored-item parity passed `1,319/1,319` in all `52/52` full cells.
- **Final answer-token NLL (`-nll_ans`) note:** Unlike per-token rationale NLL (`-nll_tok`), final answer-token NLL does *not* reverse in `C1` (`-0.007 nats [-0.026, +0.012]`, `p = 0.375`), `C4` (`-0.001 [-0.008, +0.006]`), or `C6` (`+0.002 [-0.002, +0.005]`), consistent (post hoc) with rationale-style off-policy drift under KL-free late RL without SFT anchoring rather than answer-likelihood collapse.
- **Preserved warnings (disclosed, non-blocking):**
  1. `exp03_smooth_joint_s1106` records `Tesla V100-SXM2-32GB` in `env.json` vs `Tesla V100-PCIE-32GB` in `metrics.env` (both preserved, not silently harmonized).
  2. Cached sample files use positional alignment and lack per-round GPU provenance.
  3. M4 `base_8shot` used the extra stop `"\nQ:"` (`DEVIATION_DISCLOSED_NOT_FROZEN_COMPLIANT`).
  4. Comparing corrected `exp03_smooth_joint_s1102` against the stale 09:31 uncorrected analysis flags a non-GPU aggregate difference solely because Amendment 01 corrected M2 `pass_rate` (`59.913%` → `59.903%`) and added item-level M0 parity fields.
- **CPU rescore provenance:** Sherlock Slurm job `57068260` (`8m46s`, `rescore_exp13.py` `sha256: fae0808c...`) rescored all `53` cells into `/scratch/users/brando9/ut_jr1/exp13/out_corrected_v1` (preserving original `/scratch/users/brando9/ut_jr1/exp13/out` untouched); independent verification ran via `verify_exp13.py --require-rescoring` (`sha256: 3529bf06...`) returning `status: "PASS"`, `failures: []`. All `23/23` unit tests (`test_exp13.py`, `test_rescore_exp13.py`, `test_verify_exp13.py`) pass. Per-item dumps remain on Sherlock scratch and are NOT committed to Git.
