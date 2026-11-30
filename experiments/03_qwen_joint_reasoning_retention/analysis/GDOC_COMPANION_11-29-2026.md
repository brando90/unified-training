# 11-29-2026 — Unified Training: Exp 03 (37/37) & Exp 04 (6/6) Final Results + Exp 07 Launch

**As of:** 11-29-2026
**GitHub repository:** <https://github.com/brando90/unified-training>
**Mega Tech Report PDF:** <https://github.com/brando90/unified-training/blob/main/latex/mega_tech_report.pdf>

## Bottom line

1. **Exp 03 (`37/37` H100 cells complete, `42.09` GPU-h):** On `Qwen/Qwen2.5-1.5B`, `jr1` beats tuned `sequential` on terminal GSM8K (`63.19%` vs `60.29%`; `+2.91 pp [+1.34, +4.47]`, `6/6` seeds, exact sign-flip `p = 0.03125`), while `sequential` finishes slightly below the untouched base (`60.58%`). However, `jr1` fails its pre-registered ARC-Easy retention criterion (`70.54%` vs base `71.59%`, `-1.05 pp [-3.10, +0.99]`), whereas `replay` (`65.33%` GSM8K, `72.77%` ARC-Easy), `aioli` (`64.72%`, `74.73%`), `smooth_joint` (`64.59%`, `73.16%`), and `fixed_joint` (`63.81%`, `74.22%`) pass all four practical criteria and beat `jr1`. MATH-500 drops below the untouched base (`45.20%`) across all six arms (`35.97%–38.93%`).
2. **Exp 04 (`6/6` H100 cells complete, `7.79` GPU-h):** Replaying the **exact same `1,279` microbatches** (`352 PT, 326 SFT, 200 DPO, 401 RL`) at `lr = 5e-6`, `stage_sorted` (`PT -> SFT -> DPO -> RL`) beats `interleaved` by **`+10.34 pp [+6.34, +14.33]` on GSM8K (`73.44%` vs `63.10%`)** and **`+7.53 pp [+3.05, +12.01]` on MATH-500 (`43.60%` vs `36.07%`)** across `3/3` seeds (`p-val = n/a`), using fewer charged tokens (`27.17M` vs `29.21M`), at the cost of `-2.23 pp [-2.92, -1.55]` on ARC-Easy (`66.96%` vs `69.19%`, `-4.63 pp` vs base).
3. **Exp 07 (`12/12` H100 cells queued on Sherlock `54133409_[0-11]`):** Launched to test why `stage_sorted` won Exp 04 (`joint_prefix_rl_tail`, `rl_first_then_joint_suffix`, `stage_sorted_const_lr`) and whether adding light PT replay during the RL tail (`stage_sorted_rl_pt_replay`, `88 PT + 401 RL`) cures the `-4.63 pp` ARC-Easy forgetting while keeping `~73%` GSM8K.

## Exp 03 summary table (`n = 6` seeds, 95% Student's t CI, `df = 5`)

| Method | GSM8K % (`n=1,319`) [95% CI] | MATH-500 % (`n=500`) | MMLU % (`n=14,042`) | ARC-Easy % (`n=2,376`) | WikiText NLL (`n=62`) | Pref % (`n=1,985`) | GSM8K LC AUC % |
|---|---|---|---|---|---|---|---|
| Untouched base (`n=1`) | 60.58 | 45.20 | 60.77 | 71.59 | 2.2167 | 47.56 | - |
| `sequential` (`lr=1e-6`) | 60.29 [59.60, 60.97] | 37.73 | 60.84 | 72.85 | 2.1096 | 47.67 | 51.44 |
| `replay` (`lr=5e-6`) | **65.33** [63.64, 67.02] | 38.30 | 60.88 | 72.77 | **2.0890** | 47.84 | 56.53 |
| `fixed_joint` (`lr=1e-6`) | 63.81 [62.99, 64.64] | 38.53 | 60.84 | 74.22 | 2.1131 | 47.85 | 65.90 |
| `smooth_joint` (`lr=5e-6`) | 64.59 [63.73, 65.46] | 38.03 | **60.91** | 73.16 | 2.0963 | 47.91 | 61.62 |
| `aioli` (`lr=1e-6`) | 64.72 [63.94, 65.50] | **38.93** | 60.90 | **74.73** | 2.1287 | 47.95 | **66.27** |
| `jr1` (`lr=5e-6`) | 63.19 [62.10, 64.28] | 35.97 | 60.89 | 70.54 | 2.1042 | **48.10** | 61.27 |

## Exp 04 summary table (`n = 3` seeds, 95% Student's t CI, `df = 2`, `p-val = n/a`)

| Order | GSM8K % [95% CI] | MATH-500 % [95% CI] | MMLU % [95% CI] | ARC-Easy % [95% CI] | WikiText NLL [95% CI] | Pref % [95% CI] | Action LC AUC % [95% CI] | RL tok/rollout |
|---|---|---|---|---|---|---|---|---|
| `interleaved` | 63.10 [61.22, 64.99] | 36.07 [35.03, 37.10] | 60.97 [60.64, 61.31] | 69.19 [66.72, 71.66] | 2.1036 [2.1032, 2.1040] | 48.31 [48.19, 48.44] | 61.04 [60.24, 61.83] | 98.6 |
| `stage_sorted` | **73.44** [69.14, 77.74] | **43.60** [39.18, 48.02] | 60.87 [60.58, 61.16] | 66.96 [63.87, 70.05] | 2.1080 [2.1078, 2.1082] | 47.89 [47.82, 47.96] | 62.50 [60.08, 64.92] | 138.6 |
| `stage_sorted - interleaved` | **+10.34 [+6.34, +14.33]** | **+7.53 [+3.05, +12.01]** | -0.10 [-0.15, -0.06] | -2.23 [-2.92, -1.55] | +0.0044 [+0.0039, +0.0049] | -0.42 [-0.61, -0.23] | +1.46 [-1.24, +4.17] | +40.0 |

## Critical hypothesis audit (`docs/HYPOTHESIS_AUDIT_11-29-2026.md`)

- **Core thesis ("We Don't Need Post-Training: joint > sequential"):** **FALSE** on LLM reasoning (Exp 04 `stage_sorted` beats matched `interleaved` by `+10.34 pp` GSM8K and `+7.53 pp` MATH-500; Exp 03 `jr1` trails staged `replay` `65.33%` and `aioli` `64.72%`, fails ARC-Easy retention `-1.05 pp`, and Exp 01/02 proposed controller trails `Fixed joint` and ties `Aioli`). Only the **anti-forgetting** sub-claim holds reliably across Exps 03–06, and simple `20% PT` `replay` already achieves retention in Exp 03.

## Canonical files

- Hypothesis audit: <https://github.com/brando90/unified-training/blob/main/docs/HYPOTHESIS_AUDIT_11-29-2026.md>
- Exp 03 results: <https://github.com/brando90/unified-training/blob/main/experiments/03_qwen_joint_reasoning_retention/results.md>
- Exp 04 results: <https://github.com/brando90/unified-training/blob/main/experiments/04_qwen_matched_exposure_schedules/results.md>
- Exp 07 live tracker: <https://github.com/brando90/unified-training/blob/main/experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/results.md>
