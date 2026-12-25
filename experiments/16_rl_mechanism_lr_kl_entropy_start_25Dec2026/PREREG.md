# Exp 16 PREREG: Causal Isolation of Within-RL Learning Rate, KL Regularization & Policy Entropy/KL Trajectory (frozen 12-25-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/16_rl_mechanism_lr_kl_entropy_start_25Dec2026/PREREG.md>
**Status:** FROZEN before submitting any Exp 16 GPU job on Sherlock.
**Date:** 12-25-2026 (`America/Los_Angeles`).

## 1. Scientific Motivation

Two critical mechanistic gaps remain open after Exps 07 and 13:
1. **Confounded constant-LR arm in Exp 07:** Exp 07 `stage_sorted_const_lr` held `lr = 5e-6` constant across PT, SFT, DPO, *and* RL (`-24.29 pp` GSM8K), so the effect of learning-rate decay *specifically inside the RL stage* was never isolated.
2. **Post-hoc NLL-reversal explanation in Exp 13:** Exp 13 found that `stage_sorted` improves GSM8K by `+10.12 pp` while worsening per-token gold rationale NLL by `-0.464 nats` (without reversing final answer-token NLL `-0.007 nats`), but policy entropy and KL-to-reference were not logged and KL-regularized RL (`beta_KL > 0`) was never tested.

Exp 16 subclasses frozen `jr1.train.Trainer` (`run_mech_exp16.py`, leaving frozen `jr1/train.py` byte-identical) to causally isolate both mechanisms on Sherlock `H100_SXM5` (`Qwen/Qwen2.5-1.5B`, `schedule_jr1_9001.jsonl` `sha256: db3c4c6e...`, `order = stage_sorted`).

## 2. Design & Complete Denominator (`9` Prospective `H100_SXM5` Cells)

| Array Indices | Arm | PT/SFT/DPO LR | RL LR | `beta_KL` (vs `ckpt_000`) | Seeds (`n = 3`) | Cells |
|---|---|---|---|---|---|---:|
| `0..2` | `stage_sorted_logged` | Cosine `5e-6 -> 5e-7` | Cosine (exact Exp 04) | `0.0` | `1101, 1102, 1103` | 3 |
| `3..5` | `stage_sorted_rl_const_lr` | Cosine `5e-6 -> 5e-7` (identical) | **Constant `5e-6` ONLY in RL** | `0.0` | `1101, 1102, 1103` | 3 |
| `6..8` | `stage_sorted_rl_kl002` | Cosine `5e-6 -> 5e-7` (identical) | Cosine (exact Exp 04) | **`0.02`** | `1101, 1102, 1103` | 3 |

Every cell logs per-update `rl_kl_to_ref_mean` and `rl_policy_nll_mean` (Monte Carlo rollout entropy proxy) into `mech_trace.jsonl`, runs the full `jr1.evaluate` suite (GSM8K, MATH-500, MMLU, ARC-Easy, WikiText-103, UltraFeedback), and computes teacher-forced GSM8K gold-rationale NLL (`M1`, `n = 1,319`) on `ckpt_100`.

## 3. Pre-Registered Contrasts & Decision Rules (`n = 3` Paired Seeds, Descriptive 95% Student-$t$ CI)

- **H16-1 (Within-RL LR isolation):** `stage_sorted_rl_const_lr - stage_sorted_logged` on GSM8K (`n = 1,319`).
  - **SUPPORTED (high RL LR alone drives collapse):** `3/3` seeds negative AND 95% CI upper bound `< -2.0 pp`.
  - **WEAKENED / DIRECTION_ONLY:** `3/3` seeds negative AND 95% CI upper bound in `[-2.0, 0)`.
  - **REFUTED (Exp 07 collapse came from PT/SFT/DPO LR, not RL LR):** 95% CI includes `0` or favors `rl_const_lr` (or `< 3/3` negative).
- **H16-2 (Causal KL anchoring test):** `stage_sorted_rl_kl002 - stage_sorted_logged` using Schulman's non-negative $k_3$ KL estimator (`beta_KL = 0.02`, sequence-summed and divided by `len(rewards)` to match `pg_loss` units) on (a) GSM8K gold-rationale `-NLL_tok` (nats, higher = better), (b) ARC-Easy (pp), and (c) GSM8K EM (pp).
  - **CAUSAL NLL-DRIFT RESCUE:** `3/3` seeds improve gold `-NLL_tok` (CI `> 0`) AND `kl_final_10` (mean `rl_kl_to_ref_mean` over the last `10` RL updates, computed over all generated rollouts) is lower in `3/3` seeds.
  - **PARETO IMPROVEMENT (bonus):** ARC-Easy improves by `>= +1.5 pp` (`3/3` seeds) while GSM8K stays within `2.0 pp` of `stage_sorted_logged`.

## 4. Compute Budget & Guardrails
- `9` cells × `~1.4` H100 GPU-hours = `~13` H100 GPU-hours on Sherlock (`$0.00` dollar cost).
- Per-item dumps and raw `log.jsonl` stay on Sherlock scratch; aggregate metrics and `mech_trace.jsonl` summaries are collected cleanly.
