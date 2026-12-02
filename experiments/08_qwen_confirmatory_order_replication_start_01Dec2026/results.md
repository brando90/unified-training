# Exp 08: Confirmatory Fresh-Seed Replication of Objective Ordering (Live Results, 12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/results.md>
**Status:** PREPARATION - frozen [PROTOCOL.md](PROTOCOL.md), configs, schedule script, SLURM runners, pooled analyzer, and CPU unit tests verified; array 54358695 (0-8) submitted to Sherlock `H100_SXM5` on 12-01-2026 16:21 PT; Slurm estimated first start about 20:31 PT, first cell finishes about 70-78 min after its GPU starts. Training and eval code is the repo's own (`jr1.train`, Qwen2.5-1.5B); the design was written by agy (Gemini 4 Carbon high orchestrator via the CLI on a lab host) and QA'd by agy at medium effort.
**Created:** 12-01-2026
**As of:** 12-01-2026

## Denominator and Phase Status

`9` prospective fresh training cells (`3` schedule conditions x `3` fresh paired seeds `1104-1106`), pooled upon completion with `9` sealed historical cells (`1101-1103` from Exp 04 and Exp 07) for `18` cells (`n = 6` paired seeds) per pairwise contrast (`27` cells across all `3` conditions). Fresh cells completed: `0/9`; failed: `0/9`; interrupted: `0/9`; queued: `9/9` (denominator `9` never shrinks).

| Phase | Status | Evidence |
|---|---|---|
| Pre-registration & input freeze | DONE | [PROTOCOL.md](PROTOCOL.md), `configs/jr1.json`, `configs/exp07_cosine.json` |
| CPU staging & deterministic tests | DONE | `build_schedules.py`, `analyze_exp08.py`, `test_exp08.py` |
| Sherlock schedule staging & array launch | DONE 12-01-2026 16:21 | schedules rebuilt on Sherlock, hashes match the pins; `submit_exp08.sh --test-only` ok; array `54358695` (Slurm mail off) |
| Collection, pooled `n = 6` analysis, and QA | PENDING | `collect_exp08.sh`, `analyze_exp08.py`, [plan/helpers/qa.md](plan/helpers/qa.md) |

## Prospective Cell Manifest (`9` Fresh Cells on `H100_SXM5`)

| Array task | Fresh seed | Schedule condition (`arm`) | `--order` flag | Frozen config | Schedule SHA-256 prefix | Slurm job ID | State |
|---:|---:|---|---|---|---|---|---|
| 0 | 1104 | `interleaved` | `interleaved` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_0 | PENDING (queued 12-01-2026 16:21) |
| 1 | 1104 | `stage_sorted` | `stage_sorted` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_1 | PENDING (queued 12-01-2026 16:21) |
| 2 | 1104 | `joint_prefix_rl_tail` | `interleaved` | `configs/exp07_cosine.json` | `94891c27ccd2dea0` | 54358695_2 | PENDING (queued 12-01-2026 16:21) |
| 3 | 1105 | `interleaved` | `interleaved` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_3 | PENDING (queued 12-01-2026 16:21) |
| 4 | 1105 | `stage_sorted` | `stage_sorted` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_4 | PENDING (queued 12-01-2026 16:21) |
| 5 | 1105 | `joint_prefix_rl_tail` | `interleaved` | `configs/exp07_cosine.json` | `94891c27ccd2dea0` | 54358695_5 | PENDING (queued 12-01-2026 16:21) |
| 6 | 1106 | `interleaved` | `interleaved` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_6 | PENDING (queued 12-01-2026 16:21) |
| 7 | 1106 | `stage_sorted` | `stage_sorted` | `configs/jr1.json` | `db3c4c6e448d6738` | 54358695_7 | PENDING (queued 12-01-2026 16:21) |
| 8 | 1106 | `joint_prefix_rl_tail` | `interleaved` | `configs/exp07_cosine.json` | `94891c27ccd2dea0` | 54358695_8 | PENDING (queued 12-01-2026 16:21) |
