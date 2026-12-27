# Exp 16 Results: Causal Isolation of Within-RL Learning Rate, KL Regularization & Policy Entropy/KL Trajectory

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/16_rl_mechanism_lr_kl_entropy_start_25Dec2026/results.md>
**Status:** RUNNING — **`3/9` Sherlock `H100_SXM5` cells complete** (`stage_sorted_logged_s{1101..1103}` all done with `401/401` RL trace rows + `exp16_m1_nll.json`; `0` failed; Slurm array `57077556`, `-t 02:30:00`; `PREREG.md` frozen at `a642f76`).
**Last updated:** 12-27-2026 (`America/Los_Angeles`).

## Denominator & Cell Status (`3/9` complete — INTERIM; NO final verdicts until `9/9`)

| Array | Arm | Seed | RL LR | `beta_KL` | Status | GSM8K (%) | MATH-500 (%) | ARC-E (%) | MMLU (%) | `M1 NLL_tok` (nats) | Final-10 KL (`k1` / `k3`) | Pol NLL (`start -> end10`) |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|---|
| 0 | `stage_sorted_logged` | 1101 | cosine | 0.0 | **DONE** | 74.00 | 41.60 | 69.23 | — | 1.0831 | `0.1652` / `0.1621` | `0.4195 -> 0.1340` |
| 1 | `stage_sorted_logged` | 1102 | cosine | 0.0 | **DONE** | 74.07 | 43.40 | 65.57 | — | 1.1357 | `0.1826` / `0.1276` | `0.5170 -> 0.0937` |
| 2 | `stage_sorted_logged` | 1103 | cosine | 0.0 | **DONE** | 74.22 | 46.60 | 67.68 | — | 1.0787 | `0.2268` / `0.2382` | `0.4959 -> 0.0941` |
| 3 | `stage_sorted_rl_const_lr` | 1101 | `5e-6` | 0.0 | PENDING | — | — | — | — | — | — |
| 4 | `stage_sorted_rl_const_lr` | 1102 | `5e-6` | 0.0 | PENDING | — | — | — | — | — | — |
| 5 | `stage_sorted_rl_const_lr` | 1103 | `5e-6` | 0.0 | PENDING | — | — | — | — | — | — |
| 6 | `stage_sorted_rl_kl002` | 1101 | cosine | 0.02 | PENDING | — | — | — | — | — | — |
| 7 | `stage_sorted_rl_kl002` | 1102 | cosine | 0.02 | PENDING | — | — | — | — | — | — |
| 8 | `stage_sorted_rl_kl002` | 1103 | cosine | 0.02 | PENDING | — | — | — | — | — | — |

## Pre-Registered Contrasts (`analyze_exp16.py`)
- **H16-1 (`stage_sorted_rl_const_lr - stage_sorted_logged`, GSM8K):** awaiting `9/9` cells.
- **H16-2 (`stage_sorted_rl_kl002 - stage_sorted_logged`, gold `-NLL_tok`, ARC-Easy, GSM8K, final-10 KL):** awaiting `9/9` cells.
