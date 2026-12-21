# Exp 08: Confirmatory Fresh-Seed Replication of Objective Ordering (Live Results, 12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/results.md>
**Status:** COMPLETE: 9/9 fresh cells COMPLETED on Sherlock H100_SXM5 (array 54358695, finished 12-03 08:31 to 12-05 20:59 PT; sacct exit 0:0 for all). Collected 12-13-2026 23:18 PT by `collect_exp08.sh --light` (read-only, via sherlockctl; nothing resubmitted). Pooled analysis: `analysis/` (run 12-13-2026 by Grok Bot with the committed, pre-written `analyze_exp08.py`; no code change).
**Created:** 12-01-2026
**As of:** 12-13-2026 23:40 PT

## Results (12-13-2026, pooled n=6 = historical 1101–1103 + fresh 1104–1106)

**H8-primary (pre-registered, confirmatory): CONFIRMED.** `stage_sorted − interleaved` GSM8K, pooled n=6: **+10.12 pp [+7.48, +12.76]**, 6/6 seeds, exact sign-flip p = 0.03125. The fresh seeds alone replicate it: +9.91 [+0.92, +18.89] (n=3).

| Pooled contrast (n=6, 95% paired t-CI; only the GSM8K primary is confirmatory) | GSM8K | MATH-500 | MMLU | ARC-Easy |
|---|---|---|---|---|
| stage_sorted − interleaved | **+10.12 [+7.48, +12.76]** | +8.37 [+5.50, +11.23] | −0.18 [−0.31, −0.05] | −3.30 [−5.11, −1.49] |
| joint_prefix_rl_tail − stage_sorted | −1.25 [−3.46, +0.96] | −2.70 [−6.24, +0.84] | −0.16 [−0.40, +0.08] | −4.31 [−6.96, −1.65] |
| joint_prefix_rl_tail − interleaved | +8.87 [+6.84, +10.91] | +5.67 [+4.09, +7.24] | −0.34 [−0.56, −0.13] | −7.60 [−11.19, −4.01] |

Pooled arm means (n=6): interleaved GSM8K 63.57 / ARC 70.21; stage_sorted 73.69 / 66.91; joint_prefix_rl_tail 72.44 / 62.61 (base 60.58 / 71.59).
Secondary verdicts from the analyzer: S8_1 `RL_TAIL_DOMINANT_BUT_WIDE`. S8_2: ARC forgetting is confirmed for stage_sorted and joint_prefix_rl_tail vs base; interleaved is a borderline loss. S8_3: MATH-500 forgetting is confirmed for interleaved and joint_prefix_rl_tail; stage_sorted shows a moderate loss.
Full tables: `analysis/tables.md`; machine-readable: `analysis/analysis_final.json`; plots: `analysis/*.png`. Input `collect/cell_metrics.json` sha256 `5054c80a9b7b446ae93f4ff25c131cb53d4ff1a140432163edd1b4e4924c0e38` (same hash on Sherlock and locally).

**What this changes:** the Exp 04 staging advantage is now confirmatory at n=6 (previously descriptive, n=3). "RL last" (joint prefix + RL tail) keeps most of the GSM8K gain but costs more ARC-Easy than full staging.

## Denominator and Phase Status

`9` prospective fresh training cells (`3` schedule conditions x `3` fresh paired seeds `1104-1106`), pooled upon completion with `9` sealed historical cells (`1101-1103` from Exp 04 and Exp 07) for `18` cells across all `3` conditions (`n = 6` paired seeds, `12` cells per pairwise contrast; the frozen `PROTOCOL.md` lines 19, 136 and 138 say `18` per contrast and `27` in total, which is an arithmetic slip, see the erratum at the end). Fresh cells completed: `9/9`; failed: `0/9`; interrupted: `0/9`; queued: `0/9` (denominator `9` never shrinks).

| Phase | Status | Evidence |
|---|---|---|
| Pre-registration & input freeze | DONE | [PROTOCOL.md](PROTOCOL.md), `configs/jr1.json`, `configs/exp07_cosine.json` |
| CPU staging & deterministic tests | DONE | `build_schedules.py`, `analyze_exp08.py`, `test_exp08.py` |
| Sherlock schedule staging & array launch | DONE 12-01-2026 16:21 | schedules rebuilt on Sherlock, hashes match the pins; `submit_exp08.sh --test-only` ok; array `54358695` (Slurm mail off) |
| Collection, pooled `n = 6` analysis, and QA | DONE 12-13-2026 23:18–23:40 PT | `collect_exp08.sh`, `analyze_exp08.py`, [plan/helpers/qa.md](plan/helpers/qa.md) |

## Prospective Cell Manifest (`9` Fresh Cells on `H100_SXM5`)

| Array task | Fresh seed | Schedule condition (`arm`) | `--order` flag | Frozen config | Schedule SHA-256 prefix | Slurm job ID | State |
|---:|---:|---|---|---|---|---|---|
| 0 | 1104 | `interleaved` | `interleaved` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_0 | COMPLETED (exit 0:0; collected 12-13-2026) |
| 1 | 1104 | `stage_sorted` | `stage_sorted` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_1 | COMPLETED (exit 0:0; collected 12-13-2026) |
| 2 | 1104 | `joint_prefix_rl_tail` | `interleaved` | `configs/exp07_cosine.json` | `94891c27ccd2dea0` | 54358695_2 | COMPLETED (exit 0:0; collected 12-13-2026) |
| 3 | 1105 | `interleaved` | `interleaved` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_3 | COMPLETED (exit 0:0; collected 12-13-2026) |
| 4 | 1105 | `stage_sorted` | `stage_sorted` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_4 | COMPLETED (exit 0:0; collected 12-13-2026) |
| 5 | 1105 | `joint_prefix_rl_tail` | `interleaved` | `configs/exp07_cosine.json` | `94891c27ccd2dea0` | 54358695_5 | COMPLETED (exit 0:0; collected 12-13-2026) |
| 6 | 1106 | `interleaved` | `interleaved` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_6 | COMPLETED (exit 0:0; collected 12-13-2026) |
| 7 | 1106 | `stage_sorted` | `stage_sorted` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_7 | COMPLETED (exit 0:0; collected 12-13-2026) |
| 8 | 1106 | `joint_prefix_rl_tail` | `interleaved` | `configs/exp07_cosine.json` | `94891c27ccd2dea0` | 54358695_8 | COMPLETED (exit 0:0; collected 12-13-2026) |

**TLDR-end:** [unified-training Exp 08: CONFIRMED (pooled n=6, 9/9 fresh cells). Staging beats interleaving by +10.12 pp GSM8K [+7.48, +12.76], 6/6 seeds, p=0.03125; +8.37 pp MATH-500; costs −3.30 pp ARC-Easy. RL-tail ≈ staged on GSM8K (−1.25 [−3.46, +0.96]) but forgets more ARC.]

## Erratum (12-20-2026)

The frozen `PROTOCOL.md` (lines 19, 136 and 138) says `18` cells per pairwise contrast and `27` across the three conditions. The arithmetic is `12` cells per pairwise contrast (6 seeds x 2 conditions) and `18` across the three conditions (6 seeds x 3 conditions: 9 fresh and 9 historical). The frozen protocol is left unedited because its hash is pinned. The decision rules are stated per seed, not per cell count, so no verdict changes.
