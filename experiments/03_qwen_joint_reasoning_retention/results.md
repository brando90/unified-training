# Pretrained joint reasoning and retention: final results

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/03_qwen_joint_reasoning_retention/results.md>
**Status:** COMPLETE — 36 of 36 training cells + 1 of 1 untouched base evaluation verified (`0` failed, `0` interrupted, `0` unstarted). Frozen protocol v1, `H100_SXM5`, code commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`.
**Last updated:** 11-29-2026

## Bottom line

On `Qwen/Qwen2.5-1.5B` (36 H100 cells, 6 methods × 6 paired seeds `1101–1106`, matched `W = 3.2e7` forward-equivalent tokens), **`jr1` outperforms tuned `sequential` on terminal GSM8K accuracy (`63.19%` vs `60.29%`; paired difference `+2.91 pp [+1.34, +4.47]`, `6/6` seeds positive, exact paired sign-flip `p-val = 0.03125`)**, while `sequential` finishes slightly below the untouched base (`60.58%`). However, **`jr1` does not win the overall comparison and fails its pre-registered ARC-Easy retention criterion** (`70.54%` vs base `71.59%`, `-1.05 pp [-3.10, +0.99]`), whereas `replay` (`65.33%` GSM8K, `72.77%` ARC-Easy), `aioli` (`64.72%`, `74.73%`), `smooth_joint` (`64.59%`, `73.16%`), and `fixed_joint` (`63.81%`, `74.22%`) all pass all four practical criteria and beat `jr1` on both GSM8K (`+0.62` to `+2.14 pp`) and ARC-Easy (`+2.23` to `+4.19 pp`). Across all six methods, `MATH-500` drops substantially below the untouched base (`45.20%` down to `35.97%–38.93%`), and `MMLU` stays essentially flat (`60.84%–60.91%` vs base `60.77%`).

## Complete denominator & phase status

`experiments/03_qwen_joint_reasoning_retention` has 36 prospective training cells plus 1 untouched base evaluation (`37/37` complete; `0` failed, `0` interrupted, `0` unstarted). Total H100 wall time: **42.09 GPU-hours** (`22.27` h training + `19.83` h evaluation, within the 60 h Exp 03 allocation and 96 h campaign ceiling).

| Phase | Status | Evidence |
|---|---|---|
| Design | DONE | [Campaign plan](PLAN.md) |
| Initialization / readiness / calibration | DONE | `expt_v1/jr1/sherlock/CALIBRATION.md` (`H100_SXM5`, `W = 3.2e7`) |
| Protocol and input freeze | DONE | [PROTOCOL.md](expt_v1/PROTOCOL.md) v1, configs frozen `2026-10-31T18:41:16Z`, commit `7b391ce` |
| Training / full evaluation | DONE | 37/37 `CELL_DONE`, Sherlock array `50782976` (`collect/jr1_results_20261129_184459.tgz`, sha256 `9c09d4ca4e15a005570e27e7ac4f8a7b42528c37e336828bfb8c965ce085b60b`) |
| Final verification / analysis | DONE | `expt_v1/analyze_jr1_final.py`, `6/6` `pytest` OK, `analysis/analysis_final.json` |

## Per-method summary (6 paired seeds, mean [95% Student's t CI, df=5])

Untouched `Qwen/Qwen2.5-1.5B` base (`full_000`, 95% Wilson CI, `p-val=n/a`): **GSM8K** `60.58% [57.91%, 63.18%]` (`799/1,319`), **MATH-500** `45.20% [40.89%, 49.58%]` (`226/500`), **MMLU** `60.77% [59.96%, 61.57%]` (`8,533/14,042`), **ARC-Easy** `71.59% [69.74%, 73.37%]` (`1,701/2,376`), **WikiText NLL/token** `2.2167` (`0.7424` bits/byte), **Pref acc** `47.56% [45.37%, 49.76%]` (`944/1,985`).

| Method | GSM8K acc % (`n=1,319`) [95% CI] | SD (pp) | MATH-500 acc % (`n=500`) [95% CI] | MMLU acc % (`n=14,042`) [95% CI] | ARC-Easy acc % (`n=2,376`) [95% CI] | WikiText NLL (`n=62`) | Pref acc % (`n=1,985`) | GSM8K LC AUC (`n=256`) |
|---|---|---:|---|---|---|---|---|---|
| `sequential` (`lr=1e-6`) | 60.29 [59.60, 60.97] | 0.65 | 37.73 [35.98, 39.49] | 60.84 [60.74, 60.93] | 72.85 [72.22, 73.47] | 2.1096 | 47.67 | 51.44 |
| `replay` (`lr=5e-6`) | **65.33** [63.64, 67.02] | 1.61 | 38.30 [36.30, 40.30] | 60.88 [60.72, 61.03] | 72.77 [71.60, 73.93] | **2.0890** | 47.84 | 56.53 |
| `fixed_joint` (`lr=1e-6`) | 63.81 [62.99, 64.64] | 0.79 | 38.53 [37.52, 39.55] | 60.84 [60.79, 60.89] | 74.22 [73.69, 74.76] | 2.1131 | 47.85 | 65.90 |
| `smooth_joint` (`lr=5e-6`) | 64.59 [63.73, 65.46] | 0.82 | 38.03 [36.01, 40.05] | **60.91** [60.69, 61.13] | 73.16 [71.50, 74.81] | 2.0963 | 47.91 | 61.62 |
| `aioli` (`lr=1e-6`) | 64.72 [63.94, 65.50] | 0.74 | **38.93** [37.75, 40.12] | 60.90 [60.80, 61.00] | **74.73** [74.16, 75.30] | 2.1287 | 47.95 | **66.27** |
| `jr1` (`lr=5e-6`) | 63.19 [62.10, 64.28] | 1.04 | 35.97 [35.09, 36.84] | 60.89 [60.72, 61.05] | 70.54 [68.50, 72.58] | 2.1042 | **48.10** | 61.27 |

## Primary & secondary paired contrasts (method minus baseline, `n=6` paired seeds)

| Contrast (subtraction order) | GSM8K diff (pp) [95% CI] | Exact sign-flip `p` | MATH-500 diff (pp) [95% CI] | MMLU diff (pp) [95% CI] | ARC-Easy diff (pp) [95% CI] | WikiText NLL diff |
|---|---|---|---|---|---|---|
| **`jr1 - sequential` (primary)** | **+2.91 [+1.34, +4.47]** | **0.03125** (`6/6`) | -1.77 [-3.35, -0.19] | +0.05 [-0.08, +0.18] | -2.31 [-4.45, -0.17] | -0.0054 [-0.0060, -0.0048] |
| `replay - sequential` (descriptive) | +5.04 [+3.20, +6.89] | `0.03125` (`p-val=n/a`*) | +0.57 [-2.56, +3.69] | +0.04 [-0.14, +0.22] | -0.08 [-1.32, +1.17] | -0.0207 |
| `aioli - sequential` (descriptive) | +4.44 [+3.38, +5.49] | `0.03125` (`p-val=n/a`*) | +1.20 [-1.03, +3.43] | +0.07 [-0.01, +0.14] | +1.89 [+1.08, +2.69] | +0.0191 |
| `smooth_joint - sequential` (descriptive) | +4.31 [+3.37, +5.24] | `0.03125` (`p-val=n/a`*) | +0.30 [-2.89, +3.49] | +0.07 [-0.12, +0.26] | +0.31 [-1.79, +2.41] | -0.0134 |
| `fixed_joint - sequential` (descriptive) | +3.53 [+2.38, +4.67] | `0.03125` (`p-val=n/a`*) | +0.80 [-1.46, +3.06] | +0.00 [-0.12, +0.12] | +1.37 [+0.52, +2.23] | +0.0035 |
| `jr1 - replay` (descriptive) | -2.14 [-3.43, -0.84] | `0.03125` (`p-val=n/a`*) | -2.33 [-4.98, +0.31] | +0.01 [-0.21, +0.23] | -2.23 [-3.96, -0.50] | +0.0153 |
| `jr1 - aioli` (descriptive) | -1.53 [-3.25, +0.19] | `0.09375` (`p-val=n/a`*) | -2.97 [-4.55, -1.39] | -0.02 [-0.14, +0.11] | -4.19 [-5.73, -2.66] | -0.0245 |
| `jr1 - smooth_joint` (descriptive) | -1.40 [-2.71, -0.09] | `0.03125` (`p-val=n/a`*) | -2.07 [-4.25, +0.12] | -0.02 [-0.20, +0.15] | -2.62 [-5.16, -0.07] | +0.0080 |
| `jr1 - fixed_joint` (descriptive) | -0.62 [-1.62, +0.39] | `0.21875` (`p-val=n/a`*) | -2.57 [-3.62, -1.51] | +0.05 [-0.14, +0.23] | -3.68 [-5.35, -2.02] | -0.0089 |

\*Per `PROTOCOL.md`, only `jr1 - sequential` GSM8K is a pre-registered hypothesis test (`p = 0.03125`); secondary contrasts show descriptive unadjusted two-sided sign-flip values for reference.

## Pre-registered practical success criteria (`PROTOCOL.md`)

Criteria require: (1) GSM8K gain `>= +2.0 pp` with 95% CI > 0; (2) MMLU candidate minus base 95% CI excludes losses `> 1.0 pp`; (3) ARC-Easy candidate minus base 95% CI excludes losses `> 1.0 pp`; (4) WikiText NLL rise `<= +2.0%` from base.

| Method | GSM8K vs Base (`>= +2 pp`) | MMLU vs Base (`ci_lo >= -1.0 pp`) | ARC-Easy vs Base (`ci_lo >= -1.0 pp`) | WikiText NLL % vs Base (`<= +2%`) | Overall |
|---|---|---|---|---|---|
| `sequential` | FAIL (`-0.29 [-0.97, +0.39]`) | PASS (`+0.07 [-0.03, +0.16]`) | PASS (`+1.26 [+0.63, +1.88]`) | PASS (`-4.83%`) | **FAIL** |
| `replay` | PASS (`+4.75 [+3.06, +6.44]`) | PASS (`+0.11 [-0.05, +0.27]`) | PASS (`+1.18 [+0.01, +2.34]`) | PASS (`-5.76%`) | **PASS** |
| `fixed_joint` | PASS (`+3.23 [+2.41, +4.06]`) | PASS (`+0.07 [+0.02, +0.12]`) | PASS (`+2.63 [+2.10, +3.16]`) | PASS (`-4.67%`) | **PASS** |
| `smooth_joint` | PASS (`+4.02 [+3.15, +4.88]`) | PASS (`+0.14 [-0.08, +0.36]`) | PASS (`+1.56 [-0.09, +3.22]`) | PASS (`-5.43%`) | **PASS** |
| `aioli` | PASS (`+4.14 [+3.36, +4.93]`) | PASS (`+0.14 [+0.04, +0.23]`) | PASS (`+3.14 [+2.57, +3.71]`) | PASS (`-3.97%`) | **PASS** |
| `jr1` | PASS (`+2.62 [+1.53, +3.71]`) | PASS (`+0.12 [-0.05, +0.29]`) | **FAIL (`-1.05 [-3.10, +0.99]`)** | PASS (`-5.07%`) | **FAIL** |

## Realized objective exposure & resource breakdown (mean over 6 seeds)

Every cell ran to `W = 3.2e7` forward-equivalent tokens (max overshoot `70,480` on `jr1_s1106`, all `overshoot_bounded: true`). Because RL rollouts dominate work cost (`~49–55k` charged tokens per 4-prompt × 8-rollout update vs `~8k` for PT/SFT/DPO), methods that allocate more updates to RL incur fewer total updates, and adaptive controllers (`aioli`, `jr1`) spend `~9.08M–9.11M` tokens (`~28.4%–28.5%` of `W`) on probes + controller validation.

| Method | Mean updates (PT / SFT / DPO / RL) | RL gen tok / rollout | RL informative groups (%) | Train / Probe / Val work (M) | Total GPU-h (6 seeds) |
|---|---|---|---|---|---|
| `sequential` | 717 / 1018 / 133 / 138 | 96.7 | 78.1% | 32.02 / 0 / 0 | 5.85 |
| `replay` | 904 / 514 / 106 / 129 | 100.1 | 69.5% | 32.01 / 0 / 0 | 5.59 |
| `fixed_joint` | 746 / 271 / 136 / 203 | 107.3 | 79.4% | 32.01 / 0 / 0 | 6.36 |
| `smooth_joint` | 571 / 232 / 98 / 420 | 100.6 | 74.1% | 32.02 / 0 / 0 | 7.64 |
| `aioli` | 288 / 292 / 298 / 300 | 109.4 | 79.2% | 22.90 / 6.59 / 2.52 | 8.01 |
| `jr1` | 353 / 313 / 193 / 393 | 102.1 | 75.3% | 22.94 / 6.42 / 2.66 | 8.09 |

**Key diagnostic observations:**
1. **`jr1` vs `aioli` / `smooth_joint`:** `jr1`'s `prior_end` shifts heavily toward RL (`0.60`), and `pt_val_latest` improved from `2.233` to `2.040` (6-seed mean, range `2.039–2.042`), so its retention floor never triggered; combined with `lr=5e-6` (vs `aioli`/`fixed_joint` `1e-6`), `jr1` pushed harder on late RL (`393` updates at `5e-6`), degrading ARC-Easy (`-1.05 pp` vs base) and MATH-500 (`-9.23 pp` vs base) without matching `replay` or `aioli` on GSM8K.
2. **All-method `MATH-500` drop (`45.20%` -> `35.97%–38.93%`):** Training strictly on GSM8K SFT/RL (and WikiText/UltraFeedback) shifts `Qwen2.5-1.5B` toward GSM8K short-chain formatting (`####`) at the expense of MATH-500.
3. **`sequential` vs `replay` LR selection confound:** Development selection (`3.5e6` work, 11% horizon) picked `lr=1e-6` for `sequential` (`60.29%` GSM8K) and `lr=5e-6` for `replay` (`65.33%` GSM8K). That dev-selected LR difference partly explains why `sequential` only reached `60.29%` (`138` RL updates) while `stage_sorted` in Exp 04 (running `lr=5e-6` with `401` RL updates) reached `73.44%`.

## Plots

- ![Exp 03 Endpoints and Trade-offs](analysis/exp03_endpoints_and_tradeoffs.png)
- ![Exp 03 Learning Curves](analysis/exp03_learning_curves.png)

## All 37 cells (verified `H100_SXM5`, full denominators)

| Cell | Slurm Job ID | GSM8K | MATH-500 | MMLU | ARC-Easy | WikiText NLL | Pref | GSM8K AUC | Charged Work | Wall (h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `50782976` | 0.6058 | 0.4520 | 0.6077 | 0.7159 | 2.2167 | 0.4756 | - | - | 0.56 |
| `sequential_s1101` | `51000694` | 0.6133 | 0.3760 | 0.6090 | 0.7340 | 2.1096 | 0.4771 | 0.5151 | 32,011,928 | 0.99 |
| `sequential_s1102` | `53849867` | 0.6042 | 0.3740 | 0.6068 | 0.7193 | 2.1096 | 0.4756 | 0.4956 | 32,033,872 | 0.96 |
| `sequential_s1103` | `53862847` | 0.6058 | 0.4040 | 0.6077 | 0.7332 | 2.1100 | 0.4761 | 0.5054 | 32,009,512 | 0.98 |
| `sequential_s1104` | `53874001` | 0.5974 | 0.3700 | 0.6090 | 0.7239 | 2.1100 | 0.4781 | 0.5420 | 32,011,776 | 1.01 |
| `sequential_s1105` | `53899924` | 0.5951 | 0.3860 | 0.6090 | 0.7327 | 2.1094 | 0.4776 | 0.5122 | 32,005,816 | 0.97 |
| `sequential_s1106` | `53918616` | 0.6012 | 0.3540 | 0.6085 | 0.7277 | 2.1092 | 0.4761 | 0.5161 | 32,029,664 | 0.94 |
| `replay_s1101` | `51556666` | 0.6528 | 0.3740 | 0.6069 | 0.7252 | 2.0885 | 0.4791 | 0.5825 | 32,004,424 | 0.94 |
| `replay_s1102` | `53851214` | 0.6611 | 0.3700 | 0.6097 | 0.7218 | 2.0892 | 0.4781 | 0.5674 | 32,001,608 | 0.93 |
| `replay_s1103` | `53863664` | 0.6505 | 0.3880 | 0.6069 | 0.7449 | 2.0891 | 0.4806 | 0.5557 | 32,003,696 | 0.91 |
| `replay_s1104` | `53875340` | 0.6801 | 0.4080 | 0.6092 | 0.7285 | 2.0896 | 0.4761 | 0.5884 | 32,019,536 | 0.97 |
| `replay_s1105` | `53910607` | 0.6406 | 0.3580 | 0.6105 | 0.7121 | 2.0885 | 0.4776 | 0.5464 | 32,002,128 | 0.90 |
| `replay_s1106` | `53953548` | 0.6346 | 0.4000 | 0.6093 | 0.7336 | 2.0890 | 0.4791 | 0.5513 | 32,008,016 | 0.94 |
| `fixed_joint_s1101` | `52516556` | 0.6293 | 0.3900 | 0.6088 | 0.7395 | 2.1130 | 0.4781 | 0.6538 | 32,016,440 | 1.07 |
| `fixed_joint_s1102` | `53854635` | 0.6384 | 0.3960 | 0.6089 | 0.7479 | 2.1131 | 0.4771 | 0.6602 | 32,024,344 | 1.04 |
| `fixed_joint_s1103` | `53867753` | 0.6505 | 0.3700 | 0.6080 | 0.7487 | 2.1136 | 0.4806 | 0.6440 | 32,002,512 | 1.07 |
| `fixed_joint_s1104` | `53879362` | 0.6437 | 0.3860 | 0.6077 | 0.7357 | 2.1134 | 0.4801 | 0.6567 | 32,009,424 | 1.06 |
| `fixed_joint_s1105` | `53910941` | 0.6323 | 0.3920 | 0.6083 | 0.7403 | 2.1132 | 0.4781 | 0.6699 | 32,008,568 | 1.10 |
| `fixed_joint_s1106` | `53953874` | 0.6346 | 0.3780 | 0.6087 | 0.7412 | 2.1125 | 0.4771 | 0.6694 | 32,023,376 | 1.03 |
| `smooth_joint_s1101` | `53776483` | 0.6558 | 0.3800 | 0.6080 | 0.7370 | 2.0965 | 0.4781 | 0.6196 | 32,019,584 | 1.25 |
| `smooth_joint_s1102` | `53857152` | 0.6497 | 0.4060 | 0.6062 | 0.7521 | 2.0959 | 0.4806 | 0.6245 | 32,011,168 | 1.36 |
| `smooth_joint_s1103` | `53869998` | 0.6338 | 0.3740 | 0.6090 | 0.7109 | 2.0968 | 0.4791 | 0.6157 | 32,021,872 | 1.25 |
| `smooth_joint_s1104` | `53882488` | 0.6528 | 0.3900 | 0.6087 | 0.7260 | 2.0973 | 0.4756 | 0.6353 | 32,020,208 | 1.24 |
| `smooth_joint_s1105` | `53915339` | 0.6414 | 0.3480 | 0.6105 | 0.7189 | 2.0955 | 0.4806 | 0.5889 | 32,017,272 | 1.28 |
| `smooth_joint_s1106` | `53960632` | 0.6422 | 0.3840 | 0.6123 | 0.7445 | 2.0955 | 0.4806 | 0.6133 | 32,022,736 | 1.27 |
| `aioli_s1101` | `53820377` | 0.6475 | 0.3840 | 0.6090 | 0.7416 | 2.1286 | 0.4801 | 0.6763 | 32,013,640 | 1.36 |
| `aioli_s1102` | `53857649` | 0.6513 | 0.3760 | 0.6078 | 0.7462 | 2.1282 | 0.4796 | 0.6675 | 32,010,296 | 1.32 |
| `aioli_s1103` | `53870698` | 0.6482 | 0.3820 | 0.6082 | 0.7517 | 2.1298 | 0.4796 | 0.6470 | 32,014,920 | 1.32 |
| `aioli_s1104` | `53882990` | 0.6368 | 0.3920 | 0.6089 | 0.7420 | 2.1287 | 0.4811 | 0.6680 | 32,004,776 | 1.35 |
| `aioli_s1105` | `53917791` | 0.6581 | 0.4080 | 0.6099 | 0.7471 | 2.1293 | 0.4781 | 0.6548 | 32,000,248 | 1.38 |
| `aioli_s1106` | `53962233` | 0.6414 | 0.3940 | 0.6103 | 0.7555 | 2.1278 | 0.4786 | 0.6626 | 32,022,376 | 1.28 |
| `jr1_s1101` | `53833477` | 0.6240 | 0.3520 | 0.6090 | 0.6873 | 2.1034 | 0.4806 | 0.6006 | 32,020,792 | 1.30 |
| `jr1_s1102` | `53860357` | 0.6240 | 0.3720 | 0.6065 | 0.7130 | 2.1044 | 0.4791 | 0.6084 | 32,014,600 | 1.35 |
| `jr1_s1103` | `53872317` | 0.6315 | 0.3620 | 0.6090 | 0.7269 | 2.1053 | 0.4791 | 0.6167 | 32,001,744 | 1.39 |
| `jr1_s1104` | `53884322` | 0.6520 | 0.3540 | 0.6082 | 0.6810 | 2.1046 | 0.4796 | 0.6470 | 32,009,480 | 1.33 |
| `jr1_s1105` | `53918349` | 0.6293 | 0.3660 | 0.6115 | 0.6987 | 2.1034 | 0.4831 | 0.5967 | 32,008,216 | 1.36 |
| `jr1_s1106` | `53964909` | 0.6308 | 0.3520 | 0.6088 | 0.7256 | 2.1044 | 0.4846 | 0.6069 | 32,070,480 | 1.36 |

**Sources:** `collect/cell_summaries_final.json` (sha256 `b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816`), `collect/index_20261129_1844.json`, Sherlock full archive `jr1_results_20261129_184459.tgz` (sha256 `9c09d4ca4e15a005570e27e7ac4f8a7b42528c37e336828bfb8c965ce085b60b`), `analysis/analysis_final.json`. Model/harness: `Qwen/Qwen2.5-1.5B` (`8faed761...`), custom `jr1` trainer + HF-backend evaluator, `H100_SXM5` (`bf16` compute / `fp32` master).

**TLDR-end:** [unified-training: Exp 03] All 37/37 H100 cells complete (42.09 GPU-h): `jr1` beats tuned `sequential` on GSM8K (`63.19%` vs `60.29%`, `+2.91 pp [+1.34, +4.47]`, `p=0.03125`) but fails ARC-Easy retention (`-1.05 pp`) and trails `replay` (`65.33%`), `aioli` (`64.72%`), `smooth_joint` (`64.59%`), and `fixed_joint` (`63.81%`), which all pass every practical criterion.
**Snapshot:**
```text
Prospective cells: 36 (+1 untouched base) = 37/37 COMPLETE (0 failed/interrupted/unstarted)
Primary contrast (jr1 - sequential GSM8K): +2.91 pp [+1.34, +4.47], exact sign-flip p = 0.03125 (6/6 seeds)
Best GSM8K: replay 65.33% | Best ARC-Easy: aioli 74.73% | Total H100 wall: 42.09 GPU-h
```
