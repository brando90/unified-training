# Exp 07: `stage_sorted` mechanism & RL-tail PT replay (final results)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/results.md>
**Status:** COMPLETE — `12` of `12` Sherlock `H100_SXM5` cells finished with `CELL_DONE`, `receipt.status=complete`, full-suite `summary.json` (`n` exact on every bench), and pinned schedule/config SHA-256s (failed: `0`; interrupted: `0`; denominator `12` never shrinks).
**Last updated:** 11-30-2026 11:35 AM PT (America/Los_Angeles)

## Denominator & phase status

| Phase | Status | Evidence |
|---|---|---|
| Design & pre-registration | DONE | [PROTOCOL.md](PROTOCOL.md) (frozen at commit `f32cce8`) |
| Schedule build & CPU tests | DONE | `build_schedules.py`, `test_exp07.py` |
| Training / full evaluation | DONE | `12/12` `CELL_DONE`, Slurm array **`54133409_[0-11]`** (`jr1-e07`), trainer code `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`, launch commit `078a31c` |
| Final verification / analysis | DONE | Sherlock collect `jr1_exp07_results_20261130_112322.tgz` (sha256 `394be062965a873791fc7a7e4d27afd7eac53530f5770827f5dbaaf1fe485c25`), [collect/cell_metrics.json](collect/cell_metrics.json) (sha256 `395e733376a7347be9ca0eae6557264da38993bf4cb6ad8b757c2551fb0c6fd1`), [analysis/analysis_final.json](analysis/analysis_final.json) (sha256 `86adab9f382d09cd6d51547e8e47d299a26927e8af079059cba3e894cc6f6bc3`) |

**Hardware:** `NVIDIA H100 80GB HBM3` (`H100_SXM5`, `bf16` compute / `fp32` master), same SKU as Exp 03/04. Array submitted `11-29-2026 18:56:43 PT`; last cell finished `11-30-2026 6:48:51 AM PT`. Wall time from `sacct` is `22.55` H100 GPU-hours (about `1.17–2.63` h/cell; `rl_first_then_joint_suffix` and `stage_sorted_const_lr` ran longer than the cosine joint/stage arms).

The campaign-level `jr1/sherlock/collect.sh` only walks `$JR1_STATE_ROOT/{dev,runs}` (Exp 03/04). Exp 07 outputs live under `/scratch/users/brando9/ut_jr1/exp07/runs/`, and were packed with the same include/exclude rules via [collect_exp07.sh](collect_exp07.sh). Arms are keyed by directory + `(schedule_sha256, config_sha256)` because `cells07.sbatch` passes `--order interleaved` for all four arms (`receipt.method` is `replay_interleaved`). All 12 hashes matched the pinned values (0 flags).

## Headline

At identical `1,279` replay actions and `n=3` paired seeds (`1101–1103`), **putting RL last is enough to keep GSM8K near Exp 04 `stage_sorted` even when PT/SFT/DPO are trained jointly (`H7-1` PASS), but light PT replay in the RL tail does not cure ARC-Easy forgetting (`H7-2` FAIL), running RL first is overwritten by a joint suffix on GSM8K (`H7-3` FAIL on the ARC clause; GSM8K drop holds 3/3), and replacing the cosine clock with constant `5e-6` collapses GSM8K (`H7-4` supported).** Descriptive `95%` Student's t intervals, `df=2`, `p-val=n/a` (minimum two-sided sign-flip `p` at `n=3` is `0.25`).

- **`H7-1` PASS.** `joint_prefix_rl_tail` beats Exp 04 `interleaved` on GSM8K by `+9.38 pp [+7.49, +11.26]` (`+9.33, +8.64, +10.16` pp; `3/3` seeds `> +5.0 pp`) and finishes at `72.48% [71.24, 73.71]`, `0.96 pp` below the published Exp 04 `stage_sorted` mean `73.44%` (all 3 seeds also within `2.0 pp` of `73.44%`). A stricter paired-seed `|d| <= 2.0 pp` vs the Exp 04 `stage_sorted` *cell* is only `2/3` (seed `1102`: `-3.41 pp`). **ARC-Easy is worse, not better:** `61.83% [60.65, 63.00]`, `-5.13 pp [-9.36, -0.91]` vs Exp 04 `stage_sorted` and about `-9.76 pp` below untouched base `71.59%`.
- **`H7-2` FAIL.** `stage_sorted_rl_pt_replay` does **not** raise ARC-Easy by `>= +2.0 pp` vs Exp 04 `stage_sorted` on any seed (`-1.60, +1.94, -2.19` pp; `0/3`). Mean ARC-Easy is `66.34% [62.72, 69.97]`, statistically overlapping Exp 04 `stage_sorted` `66.96%`. GSM8K mean `72.83% [65.17, 80.49]` is within `2.0 pp` of `73.44%`, but the interval is wide because seed `1102` dropped to `69.60%`.
- **`H7-3` FAIL (GSM8K clause holds, ARC clause does not).** `rl_first_then_joint_suffix` drops GSM8K by `-14.25 pp [-17.83, -10.67]` vs Exp 04 `stage_sorted` (`-13.04, -15.85, -13.87` pp; `3/3 >= 5.0 pp`), finishing at `59.19% [57.61, 60.77]` — below Exp 04 `interleaved` `63.10%` and slightly below base `60.58%`. ARC-Easy is above Exp 04 `stage_sorted` on only `2/3` seeds (`+6.19, -1.43, +0.21` pp). At `ckpt_025` (still inside the opening `401`-action RL block) `lc_gsm8k` is mixed: `66.80%, 57.03%, 61.72%` (mean `61.85%`).
- **`H7-4` supported.** `stage_sorted_const_lr - Exp04_stage_sorted` on GSM8K is `-24.29 pp [-40.36, -8.21]` (`-19.11, -31.54, -22.21` pp; `3/3 <= -4.0 pp`). Constant `5e-6` does **not** reproduce Exp 04 `stage_sorted`; the cosine clock is implicated. Two disclosures: `exp07_constant.json` holds `5e-6` during SFT and DPO as well as RL, and seed `1103` had `973/1,319` truncated GSM8K generations (seeds `1101`/`1102` had `36` and `20` truncations and still dropped by more than `19 pp`).

## Terminal means (`n=3` seeds, 95% t CI, `df=2`, `p-val=n/a`)

| Arm | GSM8K % (`n=1,319`) | MATH-500 % (`n=500`) | MMLU % (`n=14,042`) | ARC-Easy % (`n=2,376`) | WikiText NLL (`n=62`) | Pref % (`n=1,985`) | lc_gsm8k AUC % |
|---|---|---|---|---|---|---|---|
| Untouched base | 60.58 | 45.20 | 60.77 | 71.59 | 2.2167 | 47.56 | — |
| Exp 04 `interleaved` | 63.10 [61.22, 64.99] | 36.07 [35.03, 37.10] | 60.97 [60.64, 61.31] | 69.19 [66.72, 71.66] | 2.1036 [2.1032, 2.1040] | 48.31 [48.19, 48.44] | 61.04 |
| Exp 04 `stage_sorted` | 73.44 [69.14, 77.74] | 43.60 [39.18, 48.02] | 60.87 [60.58, 61.16] | 66.96 [63.87, 70.05] | 2.1080 [2.1078, 2.1082] | 47.89 [47.82, 47.96] | 62.50 |
| `joint_prefix_rl_tail` | **72.48 [71.24, 73.71]** | 41.33 [37.32, 45.35] | 60.64 [60.18, 61.11] | 61.83 [60.65, 63.00] | 2.1027 [2.1019, 2.1035] | 48.56 [48.44, 48.69] | 63.44 [62.83, 64.05] |
| `stage_sorted_rl_pt_replay` | 72.83 [65.17, 80.49] | 44.20 [28.21, 60.19] | 60.75 [60.57, 60.93] | 66.34 [62.72, 69.97] | 2.1022 [2.1018, 2.1025] | 48.19 [48.12, 48.27] | 65.10 [64.00, 66.20] |
| `rl_first_then_joint_suffix` | 59.19 [57.61, 60.77] | 34.60 [24.93, 44.27] | 60.89 [60.42, 61.36] | 68.62 [58.37, 78.86] | 2.1063 [2.1060, 2.1066] | 48.01 [47.88, 48.14] | 60.63 [56.34, 64.92] |
| `stage_sorted_const_lr` | 49.15 [37.11, 61.20] | 37.47 [31.54, 43.39] | 60.07 [59.37, 60.77] | 57.60 [49.75, 65.46] | 2.1328 [2.1208, 2.1449] | 48.90 [48.21, 49.59] | 54.12 [52.44, 55.80] |

Paired contrasts vs Exp 04, same seeds, subtraction order stated:

| Contrast (arm − baseline) | GSM8K pp [95% CI] | MATH-500 pp [95% CI] | ARC-Easy pp [95% CI] |
|---|---|---|---|
| `joint_prefix_rl_tail − interleaved` | **+9.38 [+7.49, +11.26]** | +5.27 [+2.03, +8.50] | -7.37 [-11.00, -3.73] |
| `joint_prefix_rl_tail − stage_sorted` | -0.96 [-6.25, +4.33] | -2.27 [-5.93, +1.40] | -5.13 [-9.36, -0.91] |
| `stage_sorted_rl_pt_replay − interleaved` | +9.73 [+2.04, +17.42] | +8.13 [-8.89, +25.16] | -2.85 [-7.73, +2.03] |
| `stage_sorted_rl_pt_replay − stage_sorted` | -0.61 [-12.23, +11.02] | +0.60 [-16.18, +17.38] | -0.62 [-6.16, +4.92] |
| `rl_first_then_joint_suffix − stage_sorted` | **-14.25 [-17.83, -10.67]** | -9.00 [-23.09, +5.09] | +1.66 [-8.30, +11.61] |
| `stage_sorted_const_lr − stage_sorted` | **-24.29 [-40.36, -8.21]** | -6.13 [-15.37, +3.10] | -9.36 [-14.12, -4.59] |

Mean charged work: `joint_prefix_rl_tail` `26.82M`, `stage_sorted_rl_pt_replay` `28.82M`, `stage_sorted_const_lr` `37.31M`, `rl_first_then_joint_suffix` `43.09M` (the RL-first arm charged far more tokens).

## Plots

- ![Terminal metrics vs Exp 04](analysis/exp07_terminal_vs_exp04.png)
- ![lc_gsm8k learning curves](analysis/exp07_lc_gsm8k.png)
- ![Arm − Exp 04 stage_sorted](analysis/exp07_minus_stage_sorted.png)

## All 12 cells (verified `H100_SXM5`, full denominators)

| Cell | Array task | GSM8K | MATH-500 | MMLU | ARC-Easy | WikiText NLL | Pref | lc_gsm8k AUC | lc_gsm8k @25% | Charged work | `sacct` elapsed | GSM8K truncations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `joint_prefix_rl_tail_s1101` | 0 | 0.7301 | 0.4280 | 0.6085 | 0.6212 | 2.1025 | 0.4851 | 0.6348 | 0.5859 | 26,737,280 | 01:10:11 | 2 |
| `joint_prefix_rl_tail_s1102` | 4 | 0.7202 | 0.3960 | 0.6048 | 0.6208 | 2.1025 | 0.4861 | 0.6318 | 0.5742 | 26,870,800 | 01:15:23 | 2 |
| `joint_prefix_rl_tail_s1103` | 8 | 0.7240 | 0.4160 | 0.6061 | 0.6128 | 2.1031 | 0.4856 | 0.6367 | 0.5586 | 26,848,944 | 01:17:29 | 3 |
| `stage_sorted_rl_pt_replay_s1101` | 1 | 0.7574 | 0.4220 | 0.6082 | 0.6498 | 2.1021 | 0.4821 | 0.6528 | 0.6016 | 28,228,096 | 01:26:20 | 1 |
| `stage_sorted_rl_pt_replay_s1102` | 5 | 0.6960 | 0.5140 | 0.6073 | 0.6789 | 2.1021 | 0.4821 | 0.6543 | 0.6016 | 30,198,976 | 01:39:58 | 11 |
| `stage_sorted_rl_pt_replay_s1103` | 9 | 0.7316 | 0.3900 | 0.6068 | 0.6616 | 2.1023 | 0.4816 | 0.6460 | 0.5898 | 28,033,896 | 01:21:05 | 7 |
| `rl_first_then_joint_suffix_s1101` | 2 | 0.5951 | 0.3020 | 0.6080 | 0.7277 | 2.1062 | 0.4796 | 0.6147 | 0.6680 | 43,146,800 | 02:31:21 | 11 |
| `rl_first_then_joint_suffix_s1102` | 6 | 0.5959 | 0.3600 | 0.6110 | 0.6452 | 2.1063 | 0.4801 | 0.5864 | 0.5703 | 41,571,096 | 02:25:56 | 13 |
| `rl_first_then_joint_suffix_s1103` | 10 | 0.5845 | 0.3760 | 0.6075 | 0.6856 | 2.1065 | 0.4806 | 0.6177 | 0.6172 | 44,544,768 | 02:37:45 | 7 |
| `stage_sorted_const_lr_s1101` | 3 | 0.5345 | 0.3640 | 0.6040 | 0.5657 | 2.1383 | 0.4877 | 0.5430 | 0.4844 | 33,954,096 | 02:01:28 | 36 |
| `stage_sorted_const_lr_s1102` | 7 | 0.4390 | 0.3580 | 0.5989 | 0.5509 | 2.1291 | 0.4872 | 0.5337 | 0.4844 | 38,222,720 | 02:18:32 | 20 |
| `stage_sorted_const_lr_s1103` | 11 | 0.5011 | 0.4020 | 0.5993 | 0.6115 | 2.1311 | 0.4922 | 0.5469 | 0.5000 | 39,742,656 | 02:27:27 | **973** |

**Sources:** `collect/cell_metrics.json` (sha256 `395e733376a7347be9ca0eae6557264da38993bf4cb6ad8b757c2551fb0c6fd1`), `analysis/analysis_final.json` (sha256 `86adab9f382d09cd6d51547e8e47d299a26927e8af079059cba3e894cc6f6bc3`), Sherlock archive `/scratch/users/brando9/ut_jr1/exp07/collect/jr1_exp07_results_20261130_112322.tgz` (sha256 `394be062965a873791fc7a7e4d27afd7eac53530f5770827f5dbaaf1fe485c25`, 419 files, 21,125,820 bytes). Exp 04 baselines from `../03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json` (sha256 `b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816`). Model/harness: `Qwen/Qwen2.5-1.5B` (`8faed761...`), `jr1.train --replay-schedule` + `jr1_eval_cell` (HF backend), `H100_SXM5`.

**TLDR-end:** [unified-training: Exp 07] All 12/12 H100 cells complete (22.55 GPU-h). H7-1 PASS: joint prefix + RL tail keeps GSM8K at 72.48% [71.24, 73.71], +9.38 pp vs Exp 04 interleaved, within 2 pp of stage_sorted 73.44%, but ARC-Easy falls to 61.83%. H7-2 FAIL: RL-tail PT replay does not cure ARC forgetting (0/3 seeds ≥ +2 pp). H7-3 FAIL on ARC (GSM8K drop 3/3, ARC recovery only 2/3). H7-4 supported: constant 5e-6 drops GSM8K 24.29 pp vs cosine stage_sorted (3/3).
**Snapshot:**
```text
Cells: 12/12 COMPLETE (Slurm 54133409_[0-11], H100_SXM5, 22.55 GPU-h)
H7-1 PASS  joint_prefix_rl_tail GSM8K 72.48% [71.24, 73.71]  (+9.38 pp vs interleaved; ARC 61.83%)
H7-2 FAIL  stage_sorted_rl_pt_replay ARC 66.34% (0/3 seeds >= +2 pp vs stage_sorted)
H7-3 FAIL  rl_first GSM8K 59.19% (3/3 drop >= 5 pp); ARC above stage_sorted only 2/3
H7-4 SUPPORTED  const_lr GSM8K 49.15%; d = -24.29 pp vs stage_sorted, 3/3 <= -4.0 pp
```
