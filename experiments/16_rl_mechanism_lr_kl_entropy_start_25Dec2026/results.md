# Exp 16 Results: Causal Isolation of Within-RL Learning Rate, KL Regularization & Policy Entropy/KL Trajectory

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/16_rl_mechanism_lr_kl_entropy_start_25Dec2026/results.md>
**Status:** Pre-registered (`PREREG.md` + QA-hardened Schulman $k_3$ KL + `M1` NLL frozen 12-25-2026 at commit `a642f76` pre-execution); `0/9` Sherlock `H100_SXM5` cells complete (Slurm array `57077556`, `-p gpu -C GPU_SKU:H100_SXM5`, `-t 06:00:00`).
**Last updated:** 12-25-2026 (`America/Los_Angeles`).

## Denominator & Cell Status (`0/9` complete)

| Array | Arm | Seed | RL LR | `beta_KL` | Status | GSM8K (%) | MATH-500 (%) | ARC-E (%) | MMLU (%) | `-NLL_tok` (nats) | Final-10 KL |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `stage_sorted_logged` | 1101 | cosine | 0.0 | PENDING | — | — | — | — | — | — |
| 1 | `stage_sorted_logged` | 1102 | cosine | 0.0 | PENDING | — | — | — | — | — | — |
| 2 | `stage_sorted_logged` | 1103 | cosine | 0.0 | PENDING | — | — | — | — | — | — |
| 3 | `stage_sorted_rl_const_lr` | 1101 | `5e-6` | 0.0 | PENDING | — | — | — | — | — | — |
| 4 | `stage_sorted_rl_const_lr` | 1102 | `5e-6` | 0.0 | PENDING | — | — | — | — | — | — |
| 5 | `stage_sorted_rl_const_lr` | 1103 | `5e-6` | 0.0 | PENDING | — | — | — | — | — | — |
| 6 | `stage_sorted_rl_kl002` | 1101 | cosine | 0.02 | PENDING | — | — | — | — | — | — |
| 7 | `stage_sorted_rl_kl002` | 1102 | cosine | 0.02 | PENDING | — | — | — | — | — | — |
| 8 | `stage_sorted_rl_kl002` | 1103 | cosine | 0.02 | PENDING | — | — | — | — | — | — |

## Pre-Registered Contrasts (`analyze_exp16.py`)
- **H16-1 (`stage_sorted_rl_const_lr - stage_sorted_logged`, GSM8K):** awaiting `9/9` cells.
- **H16-2 (`stage_sorted_rl_kl002 - stage_sorted_logged`, gold `-NLL_tok`, ARC-Easy, GSM8K, final-10 KL):** awaiting `9/9` cells.
