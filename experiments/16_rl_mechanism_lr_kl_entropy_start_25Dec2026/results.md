# Exp 16 Results: Causal Isolation of Within-RL Learning Rate, KL Regularization & Policy Entropy/KL Trajectory

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/16_rl_mechanism_lr_kl_entropy_start_25Dec2026/results.md>
**Status:** RUNNING — **`5/9` Sherlock `H100_SXM5` cells complete** (`stage_sorted_logged_s{1101..1103}` `3/3` DONE; `stage_sorted_rl_const_lr_s{1101..1102}` `2/3` DONE; `_5..8` PENDING; `0` failed; Slurm array `57077556`, `-t 02:30:00`, `--requeue`; `PREREG.md` frozen at `a642f76`).
**Last updated:** 12-28-2026 (`America/Los_Angeles`). Source snapshot: [`interim_harvest_12-28-2026.json`](interim_harvest_12-28-2026.json) (`sha256: c4f707614c29d43a2266437ddc1867d000189dfb0600afa1334dc7723ef9d16c`, Sherlock bridge run `52360721979`).

## Denominator & Cell Status (`5/9` complete — INTERIM; NO FINAL VERDICTS UNTIL `9/9`)

| Array | Arm | Seed | RL LR | `beta_KL` | Status | GSM8K (%) | MATH-500 (%) | ARC-E norm (%) | MMLU (%) | `M1 NLL_tok` (nats) | Final-10 KL (`k1` / `k3`) | Pol NLL (`start10 -> end10`) |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|---|
| 0 | `stage_sorted_logged` | 1101 | cosine | 0.0 | **DONE** | 74.00 | 41.60 | 69.23 | 60.60 | 1.0831 | `0.1652` / `0.1621` | `0.4778 -> 0.1340` |
| 1 | `stage_sorted_logged` | 1102 | cosine | 0.0 | **DONE** | 74.07 | 43.40 | 65.57 | 60.82 | 1.1357 | `0.1826` / `0.1276` | `0.4511 -> 0.0937` |
| 2 | `stage_sorted_logged` | 1103 | cosine | 0.0 | **DONE** | 74.22 | 46.60 | 67.68 | 60.58 | 1.0787 | `0.2268` / `0.2382` | `0.4670 -> 0.0941` |
| 3 | `stage_sorted_rl_const_lr` | 1101 | `5e-6` | 0.0 | **DONE** | **53.60** | 44.20 | **55.72** | 60.37 | **2.3564** | `0.4132` / `0.3676` | `0.4324 -> 0.1275` |
| 4 | `stage_sorted_rl_const_lr` | 1102 | `5e-6` | 0.0 | **DONE** | **0.53** | **2.40** | **58.04** | 60.65 | **5.5175** | `0.2389` / `0.2325` | `0.4567 -> 0.2896` |
| 5 | `stage_sorted_rl_const_lr` | 1103 | `5e-6` | 0.0 | PENDING | — | — | — | — | — | — | — |
| 6 | `stage_sorted_rl_kl002` | 1101 | cosine | 0.02 | PENDING | — | — | — | — | — | — | — |
| 7 | `stage_sorted_rl_kl002` | 1102 | cosine | 0.02 | PENDING | — | — | — | — | — | — | — |
| 8 | `stage_sorted_rl_kl002` | 1103 | cosine | 0.02 | PENDING | — | — | — | — | — | — | — |

## Interim Mechanistic Findings (`5/9`, Strictly Interim Pending `9/9`)
- **`stage_sorted_logged` (`3/3` DONE) reproduces Exp 04 on today's Sherlock H100 stack:** GSM8K mean **`74.10% [73.81, 74.38]`** (`SD = 0.12 pp`, paired shift vs historical Exp 04 `stage_sorted` = `+0.66 pp [-3.73, +5.04]`), with `401/401` RL trace rows showing a 72%–80% drop in Monte Carlo rollout policy NLL (`start10 0.451–0.478 -> end10 0.094–0.134`) and elevated terminal `M1` gold rationale NLL (`1.0787–1.1357` nats); `k1` KL rises across all three seeds (`0.130–0.139 -> 0.165–0.227`), whereas `k3` KL rises on `s1101`/`s1103` (`0.111->0.162`, `0.121->0.238`) and falls on `s1102` (`0.274->0.128`).
- **Interim `H16-1` (`2/3` DONE — `stage_sorted_rl_const_lr - stage_sorted_logged`):** Keeping PT, SFT, and DPO byte-identically cosine while holding LR at `5e-6` **ONLY inside the RL stage** causes severe policy collapse on both completed seeds:
  - Seed `1101`: GSM8K **`-20.39 pp`** (`74.00% -> 53.60%`), ARC-Easy **`-13.51 pp`** (`69.23% -> 55.72%`), `M1` gold NLL **`+1.2733` nats worse** (`1.0831 -> 2.3564`), final-10 KL `k1` `0.1652 -> 0.4132` / `k3` `0.1621 -> 0.3676`.
  - Seed `1102`: GSM8K **`-73.54 pp`** (`74.07% -> 0.53%`), MATH-500 **`-41.00 pp`** (`43.40% -> 2.40%`), ARC-Easy **`-7.53 pp`** (`65.57% -> 58.04%`), `M1` gold NLL **`+4.3818` nats worse** (`1.1357 -> 5.5175`), final-10 KL `k1` `0.2389` / `k3` `0.2325`, work spikes (`27.0M -> 34.7M` tokens from runaway rollouts).
  - **KL non-separation note:** Terminal KL alone does not separate collapsed `s1102` (`k1=0.2389, k3=0.2325`) from healthy `stage_sorted_logged_s1103` (`k1=0.2268, k3=0.2382`), whereas `M1` gold rationale NLL separates them dramatically (`5.5175` vs `1.0787` nats). Final `H16-1` verdict awaits `s1103` (`57077556_5`).
- **Pre-registered `H16-2` (`stage_sorted_rl_kl002 - stage_sorted_logged`):** awaiting `_6..8` (`0/3` complete).
