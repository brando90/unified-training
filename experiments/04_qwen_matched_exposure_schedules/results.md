# Matched exposure and objective ordering: final results

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/04_qwen_matched_exposure_schedules/results.md>
**Status:** COMPLETE — 6 of 6 prospective cells verified (`0` failed, `0` interrupted, `0` unstarted). Schedule sha256 `db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`, frozen protocol v1, `H100_SXM5`, code commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`.
**Last updated:** 11-29-2026

## Bottom line

With **identical objective microbatches** (`schedule_jr1_9001.jsonl`: `1,279` actions = `352 PT, 326 SFT, 200 DPO, 401 RL`), identical `lr = 5e-6` cosine clock, and `Qwen/Qwen2.5-1.5B` on Sherlock `H100_SXM5` (`n = 3` paired seeds `1101–1103`, descriptive, `p-val = n/a`), **`stage_sorted` (`PT -> SFT -> DPO -> RL`) dramatically outperforms `interleaved` on both reasoning benchmarks in `3/3` seeds: `+10.34 pp [+6.34, +14.33]` on GSM8K (`73.44%` vs `63.10%`) and `+7.53 pp [+3.05, +12.01]` on MATH-500 (`43.60%` vs `36.07%`)**, using *fewer* total charged tokens (`27.17M` vs `29.21M`). However, `stage_sorted` suffers **stronger ARC-Easy forgetting** (`66.96%` vs `69.19%`, `-2.23 pp [-2.92, -1.55]`; `-4.63 pp` below untouched base `71.59%`). This directly falsifies the hypothesis that interleaving beats staging once objective exposure is matched at `lr=5e-6`, and motivates [Exp 07](../07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/README.md) to isolate why `stage_sorted` wins (`RL-last` recency vs pure stage sorting vs cosine-LR decay) and whether light PT replay during the RL tail cures the ARC-Easy drop while keeping `~73%` GSM8K.

## Complete denominator & phase status

`experiments/04_qwen_matched_exposure_schedules` has 6 prospective training cells (`2` orders × `3` paired seeds): `6/6` complete, `0` failed, `0` interrupted, `0` unstarted. Total H100 wall time: **7.79 GPU-hours** (`4.48` h training + `3.31` h evaluation, within the 10 h Exp 04 allocation).

| Phase | Status | Evidence |
|---|---|---|
| Design | DONE | [Campaign plan](../03_qwen_joint_reasoning_retention/PLAN.md) |
| Initialization / readiness / calibration | DONE | Source schedule `50524408` (`0.99` h), `1,279` rows, sha256 `db3c4c6e...` |
| Protocol and input freeze | DONE | [PROTOCOL.md](expt_v1/PROTOCOL.md) v1, commit `7b391ce` |
| Training / full evaluation | DONE | `6/6` `CELL_DONE`, Sherlock array `50782977`, `collect/jr1_results_20261129_184459.tgz` |
| Final verification / analysis | DONE | `../03_qwen_joint_reasoning_retention/expt_v1/analyze_jr1_final.py`, `analysis/analysis_final.json` |

## Per-order summary & paired contrasts (`n=3` paired seeds, 95% Student's t CI, `df=2`, `p-val=n/a`)

Note: With `n = 3` paired seeds, the minimum possible two-sided exact paired sign-flip p-value is `2/8 = 0.25`; per `PROTOCOL.md`, Exp 04 intervals are descriptive (`p-val = n/a`). Both orders are subtracted explicitly below (`stage_sorted - interleaved` and `interleaved - stage_sorted`).

| Metric (split / denominator) | Untouched Base | `interleaved` mean [95% CI] | `stage_sorted` mean [95% CI] | `stage_sorted - interleaved` [95% CI] | `interleaved - stage_sorted` [95% CI] | Seeds favoring `stage_sorted` |
|---|---|---|---|---|---|---|
| GSM8K acc % (`n=1,319`) | 60.58 | 63.10 [61.22, 64.99] | **73.44** [69.14, 77.74] | **+10.34 [+6.34, +14.33]** | -10.34 [-14.33, -6.34] | **3/3** |
| MATH-500 acc % (`n=500`) | 45.20 | 36.07 [35.03, 37.10] | **43.60** [39.18, 48.02] | **+7.53 [+3.05, +12.01]** | -7.53 [-12.01, -3.05] | **3/3** |
| MMLU acc % (`n=14,042`) | 60.77 | **60.97** [60.64, 61.31] | 60.87 [60.58, 61.16] | -0.10 [-0.15, -0.06] | +0.10 [+0.06, +0.15] | 0/3 |
| ARC-Easy acc % (`n=2,376`) | 71.59 | **69.19** [66.72, 71.66] | 66.96 [63.87, 70.05] | -2.23 [-2.92, -1.55] | +2.23 [+1.55, +2.92] | 0/3 |
| WikiText NLL/tok (`n=62`, lower better) | 2.2167 | **2.1036** [2.1032, 2.1040] | 2.1080 [2.1078, 2.1082] | +0.0044 [+0.0039, +0.0049] | -0.0044 [-0.0049, -0.0039] | 0/3 |
| Pref acc % (`n=1,985`) | 47.56 | **48.31** [48.19, 48.44] | 47.89 [47.82, 47.96] | -0.42 [-0.61, -0.23] | +0.42 [+0.23, +0.61] | 0/3 |
| GSM8K action-indexed LC AUC % (`n=256`, 0–100% actions) | - | 61.04 [60.24, 61.83] | **62.50** [60.08, 64.92] | +1.46 [-1.24, +4.17] | -1.46 [-4.17, +1.24] | 3/3 |

## Diagnostic exposure & learning-curve signature

1. **GSM8K learning-curve trajectory (`lc_gsm8k`, `n=256` at 0 / 25 / 50 / 75 / 100% actions):**
   - `interleaved`: `62.11% -> 57.94% -> 60.68% -> 62.37% -> 64.19%` (gradual modest gain).
   - `stage_sorted`: `62.11% -> 50.26%` (during PT, `25%`) `-> 57.94%` (during SFT, `50%`) `-> 72.27%` (early RL, `75%`) `-> 76.95%` (end of RL, `100%`).
2. **RL rollout mechanism:** `stage_sorted` enters its pure RL phase (`401` consecutive RL updates starting at action `878/1279 = 68.6%`) already having completed all `PT + SFT + DPO` updates. It generates substantially longer reasoning chains (`138.6` vs `98.6` tokens/rollout) with fewer zero-reward failures and higher accuracy, so more RL prompt groups reach 100% pass rate (lowering mixed/informative-group variance from `74.9%` to `46.7%` and reducing total charged work from `29.21M` to `27.17M` despite identical scheduled RL prompts).
3. **Why did `Exp 03 sequential` score `60.29%` while `Exp 04 stage_sorted` scored `73.44%`?** Two protocol differences explain the `+13.15 pp` gap: (a) dev selection picked `lr = 1e-6` for `Exp 03 sequential` vs `lr = 5e-6` for `jr1` (used in Exp 04); and (b) because `sequential` ran `717 PT + 1018 SFT + 133 DPO` updates before RL under the `W = 3.2e7` token cap, it only had budget for **`138` RL updates**, whereas `Exp 04 stage_sorted` ran **`401` RL updates** at `lr = 5e-6`.

## Plot

- ![Exp 04 Interleaved vs Stage-Sorted](analysis/exp04_interleaved_vs_stage_sorted.png)

## All 6 cells (verified `H100_SXM5`, full denominators)

| Cell | Slurm Job ID | GSM8K | MATH-500 | MMLU | ARC-Easy | WikiText NLL | Pref | GSM8K AUC | RL tok/rollout | RL inf rate | Charged Work | Wall (h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `interleaved_s1101` | `51023930` | 0.6368 | 0.3620 | 0.6084 | 0.6877 | 2.1036 | 0.4831 | 0.6099 | 100.7 | 74.0% | 29,855,392 | 1.33 |
| `interleaved_s1102` | `53583201` | 0.6338 | 0.3560 | 0.6111 | 0.6848 | 2.1037 | 0.4826 | 0.6074 | 98.0 | 76.0% | 29,133,728 | 1.20 |
| `interleaved_s1103` | `53826947` | 0.6224 | 0.3640 | 0.6097 | 0.7033 | 2.1034 | 0.4836 | 0.6138 | 97.2 | 74.7% | 28,628,392 | 1.26 |
| `stage_sorted_s1101` | `51724544` | 0.7255 | 0.4560 | 0.6075 | 0.6658 | 2.1079 | 0.4791 | 0.6362 | 144.5 | 49.8% | 28,061,192 | 1.44 |
| `stage_sorted_s1102` | `53781431` | 0.7544 | 0.4300 | 0.6099 | 0.6595 | 2.1081 | 0.4791 | 0.6201 | 133.8 | 43.9% | 26,272,888 | 1.28 |
| `stage_sorted_s1103` | `50782977` | 0.7233 | 0.4220 | 0.6086 | 0.6835 | 2.1081 | 0.4786 | 0.6187 | 137.6 | 46.6% | 27,170,816 | 1.29 |

**Sources:** `../03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json` (sha256 `b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816`), `analysis/analysis_final.json`. Model/harness: `Qwen/Qwen2.5-1.5B` (`8faed761...`), custom `jr1` trainer + HF-backend evaluator, `H100_SXM5`.

**TLDR-end:** [unified-training: Exp 04] All 6/6 H100 cells complete (7.79 GPU-h): at matched microbatches and `lr=5e-6`, `stage_sorted` (`PT->SFT->DPO->RL`) beats `interleaved` by `+10.34 pp [+6.34, +14.33]` GSM8K (`73.44%` vs `63.10%`) and `+7.53 pp` MATH-500 (`43.60%` vs `36.07%`) across `3/3` seeds, at the cost of `-2.23 pp` ARC-Easy (`-4.63 pp` vs base).
**Snapshot:**
```text
Prospective cells: 6/6 COMPLETE (0 failed/interrupted/unstarted)
stage_sorted - interleaved GSM8K: +10.34 pp [+6.34, +14.33] (3/3 seeds, p-val=n/a)
stage_sorted - interleaved MATH-500: +7.53 pp [+3.05, +12.01] (3/3 seeds)
stage_sorted - interleaved ARC-Easy: -2.23 pp [-2.92, -1.55] (-4.63 pp vs base)
Total H100 wall: 7.79 GPU-h
```
