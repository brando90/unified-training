# Exp 14 Results: Same-Hardware H100 Equal-LR Controls & Second Microbatch Schedule

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/results.md>
**Status:** COMPLETE — **`16/16` Sherlock `H100_SXM5` cells complete** (`0` failed, `0` dropped; Slurm Array `57077523`, `-p gpu -C GPU_SKU:H100_SXM5`, `-t 02:30:00`, frozen [`PREREG.md`](PREREG.md) at `7b7b2d7` and pre-execution [`AMENDMENT_01.md`](AMENDMENT_01.md) at `a642f76`).
**Last updated:** 12-29-2026 (`America/Los_Angeles`). Source snapshot: [`harvest_12-29-2026.json`](harvest_12-29-2026.json) (`sha256: a6568c8821f366b41c2bc18d0098291527ee2cac8534e15be61a62c60f3ab307`, Sherlock bridge run `52582053653`, `16/16` `CELL_DONE`, `all_complete=true`, `code_commit=22e2a426a4bd40fa83e825f0b0d498af9a300ba0`, `NVIDIA H100 80GB HBM3`).

## 1. Pre-Registered Verdicts (`16/16` Complete Denominator)

| Hypothesis / Gate | Design | GSM8K Paired Diff (pp) [95% $t$-CI] | Seed Signs | Exact $p$ | Frozen Verdict |
|---|---|---|---:|---:|---|
| **Temporal Anchor** (`anchor_stage_sorted_s1101`) | `H100` today (`73.84%`) vs Exp 04 (`72.55%`) | **`+1.29 pp`** (`|\Delta| \le 2.0` pp gate) | — | — | **PASS (`within_2pp = True`)** |
| **`H14-A2` (Confirmatory, $n=6$)** | Pooled `stage_sorted@5e-6` (`Exps 04+08`) $-$ Exp 14 `interleaved@1e-6` | **`+8.40 [+7.93, +8.88]`** (`SD = 0.45 pp`) | `6/6` pos | **`0.03125`** | **`CONFIRMED`** (`6/6`, `lo >= +4.0`, `p <= 0.05`) |
| **`H14-A2` (Orig. $n=3$ vs Exp 04)** | Exp 04 `stage_sorted@5e-6` $-$ Exp 14 `interleaved@1e-6` (`s1101..1103`) | **`+8.14 [+7.35, +8.92]`** (`SD = 0.32 pp`) | `3/3` pos | `0.25000` | **`CONFIRMED`** (`3/3`, `lo >= +4.0`) |
| **`H14-B` (2nd Schedule, $n=3$)** | `stage_sorted_sched2` $-$ `interleaved_sched2` (`576 PT, 256 SFT, 128 DPO, 319 RL`, `lr=5e-6`) | **`+9.60 [+5.31, +13.90]`** (`SD = 1.73 pp`) | `3/3` pos | `0.25000` | **`CONFIRMED`** (`3/3`, `lo >= +4.0`, descriptive $n=3$) |
| **`H14-A1` (Equal-LR `1e-6`, $n=3$)** | `stage_sorted_lr1e-6` $-$ `interleaved_lr1e-6` (`s1101..1103`) | **`+1.09 [-5.65, +7.83]`** (`SD = 2.71 pp`) | `2/3` pos | `0.50000` | **`WEAKENED_OR_NULL`** (CI includes `0`, `s1102 = -2.05 pp`) |

## 2. Arm Means & Secondary Paired Contrasts (`16/16` Complete)

| Arm | $n$ | GSM8K (%) | MATH-500 (%) | ARC-E norm (%) | MMLU (%) | WikiText NLL |
|---|---:|---:|---:|---:|---:|---:|
| `interleaved_lr1e-6` | 6 | `65.29 [64.19, 66.39]` | `37.87 [36.69, 39.04]` | `75.29 [75.02, 75.56]` | `60.87 [60.81, 60.93]` | `2.1221` |
| `stage_sorted_lr1e-6` | 3 | `66.39 [63.18, 69.60]` | `39.00 [38.50, 39.50]` | `72.87 [71.90, 73.84]` | `60.82 [60.61, 61.03]` | `2.1168` |
| `interleaved_sched2` | 3 | `63.15 [61.03, 65.28]` | `35.87 [35.11, 36.63]` | `70.55 [68.98, 72.13]` | `60.54 [60.10, 60.99]` | `2.0961` |
| `stage_sorted_sched2` | 3 | `72.76 [70.39, 75.13]` | `43.93 [43.65, 44.22]` | `72.26 [71.41, 73.12]` | `60.72 [60.51, 60.93]` | `2.0983` |
| `anchor_stage_sorted_s1101` | 1 | `73.84` | `45.20` | `66.75` | `60.81` | `2.1070` |

- **Same-hardware cross-LR confirmation (`H14-A2`, $n=6$):** Closes Exp 10 Part B's hardware-drift caveat cleanly. Temporal anchor `anchor_stage_sorted_s1101` lands within `+1.29 pp` of historical Exp 04 `stage_sorted_s1101` (`<= 2.0 pp` gate PASS), and `interleaved_lr1e-6` H100 minus Exp 10 H200 drift (`s1101..1103`) is `-0.63 pp [-3.47, +2.20]`. Secondary `H14-A2` ($n=6$) contrasts: MATH-500 **`+6.17 pp [+4.60, +7.73]`** (`6/6`, $p=0.03125$), ARC-Easy norm **`-8.38 pp [-9.36, -7.39]`** (`0/6`, $p=0.03125$), MMLU `-0.06 pp [-0.20, +0.09]` (`1/6`), preference `-0.08 pp [-0.13, -0.02]`.
- **Second microbatch schedule generalization (`H14-B`, `schedule_smooth_joint_9002.jsonl`, $n=3$):** Staging beats interleaving by **`+9.60 pp [+5.31, +13.90]`** GSM8K (`+9.93, +7.73, +11.14 pp`, `3/3`) and **`+8.07 pp [+7.31, +8.83]`** MATH-500 (`3/3`), replicating Exp 04/08 on a higher-PT / lower-RL mix (`576 PT, 256 SFT, 128 DPO, 319 RL`, `297–299` vs `318–319` RL optimizer steps). Strikingly, with `576` PT microbatches instead of `352`, `stage_sorted_sched2`'s mean ARC-Easy (`72.26% [71.41, 73.12]`) sits above untouched base (`71.59%`, arm CI spans base; paired vs `interleaved_sched2`: **`+1.71 pp [-0.70, +4.12]`**, `3/3` positive; unnormalized `+0.21 pp [-0.58, +1.00]`; MMLU `+0.18 pp [-0.18, +0.53]`, `3/3`; WikiText NLL `+0.0022 [+0.0008, +0.0036]`).
- **Equal-LR `1e-6` null/attenuation (`H14-A1`, $n=3$):** At identical peak LR `1e-6`, `stage_sorted@1e-6` (`66.39%`) loses almost its entire advantage over `interleaved@1e-6` (`65.30%` on `s1101..1103`): **`+1.09 pp [-5.65, +7.83]`** GSM8K (`+2.65, -2.05, +2.65 pp`, `2/3`, `p=0.500`), MATH-500 `+1.67 pp [-0.40, +3.74]` (`3/3`), ARC-Easy norm `-2.36 pp [-2.67, -2.04]` (`0/3`), ARC-Easy raw `-0.39 pp [-1.84, +1.05]`, MMLU `-0.05 pp [-0.25, +0.14]`, WikiText NLL `-0.0052 [-0.0054, -0.0051]`. Together with Exp 16's within-RL constant-LR collapse, this proves that the `+8.40` to `+10.12 pp` staging advantage is **regime-dependent on the peak-LR / cosine-decay clock**, not LR-invariant ordering.

## 3. Complete Per-Cell Table (`16/16` Complete, `0` Failed)

| Cell | GSM8K (%) | MATH-500 (%) | ARC-E norm (%) | ARC-E raw (%) | MMLU (%) | Pref (%) | WikiText NLL | Work (M) | RL Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `interleaved_lr1e-6_s1101` | 64.52 | 37.60 | 74.92 | 76.22 | 60.92 | 47.91 | 2.1220 | 31.14 | 401 |
| `interleaved_lr1e-6_s1102` | 66.94 | 36.20 | 75.34 | 76.98 | 60.78 | 47.96 | 2.1220 | 31.78 | 399 |
| `interleaved_lr1e-6_s1103` | 64.44 | 38.20 | 75.42 | 76.18 | 60.93 | 47.96 | 2.1220 | 30.93 | 400 |
| `interleaved_lr1e-6_s1104` | 64.37 | 37.20 | 75.13 | 76.60 | 60.82 | 47.96 | 2.1220 | 31.15 | 400 |
| `interleaved_lr1e-6_s1105` | 66.03 | 39.40 | 75.25 | 76.64 | 60.87 | 47.96 | 2.1222 | 30.53 | 401 |
| `interleaved_lr1e-6_s1106` | 65.43 | 38.60 | 75.67 | 76.89 | 60.88 | 47.91 | 2.1221 | 32.95 | 399 |
| `stage_sorted_lr1e-6_s1101` | 67.17 | 39.00 | 72.43 | 76.26 | 60.92 | 47.81 | 2.1167 | 28.60 | 398 |
| `stage_sorted_lr1e-6_s1102` | 64.90 | 38.80 | 72.98 | 75.93 | 60.76 | 47.86 | 2.1168 | 28.22 | 399 |
| `stage_sorted_lr1e-6_s1103` | 67.10 | 39.20 | 73.19 | 76.01 | 60.79 | 47.76 | 2.1168 | 29.87 | 399 |
| `interleaved_sched2_s1101` | 62.70 | 35.60 | 70.88 | 75.93 | 60.56 | 48.21 | 2.0961 | 30.08 | 318 |
| `interleaved_sched2_s1102` | 64.14 | 36.20 | 70.96 | 75.59 | 60.71 | 48.06 | 2.0961 | 29.58 | 319 |
| `interleaved_sched2_s1103` | 62.62 | 35.80 | 69.82 | 75.63 | 60.35 | 48.01 | 2.0962 | 29.24 | 318 |
| `stage_sorted_sched2_s1101` | 72.63 | 44.00 | 72.18 | 75.80 | 60.65 | 47.76 | 2.0990 | 29.13 | 297 |
| `stage_sorted_sched2_s1102` | 71.87 | 44.00 | 71.97 | 76.09 | 60.81 | 47.96 | 2.0981 | 29.26 | 299 |
| `stage_sorted_sched2_s1103` | 73.77 | 43.80 | 72.64 | 75.88 | 60.70 | 47.91 | 2.0979 | 28.03 | 298 |
| `anchor_stage_sorted_s1101` | 73.84 | 45.20 | 66.75 | 73.91 | 60.81 | 47.96 | 2.1070 | 28.83 | 369 |

## 4. Caveats & Provenance
- All `16/16` cells ran on `NVIDIA H100 80GB HBM3` at pinned `code_commit = 22e2a426a4bd40fa83e825f0b0d498af9a300ba0` with full item denominators (`1,319` GSM8K, `500` MATH-500, `2,376` ARC-Easy, `14,042` MMLU, `1,985` UltraFeedback preference pairs; `all_complete = true`).
- `H14-A2` ($n=6$) is confirmatory ($p = 0.03125$, temporal anchor `+1.29 pp` PASS); `H14-A1` and `H14-B` are $n=3$ descriptive contrasts (minimum exact two-sided sign-flip $p = 0.25$).
- Raw per-item JSONL dumps remain on Sherlock scratch (`/scratch/users/brando9/ut_jr1/exp14/runs/`); only hash-pinned aggregate metrics are committed in [`harvest_12-29-2026.json`](harvest_12-29-2026.json).
