# Exp 08 Execution Checkpoint (`CKPT_exp08.md`, 12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/CKPT_exp08.md>
Created: 12-01-2026
As of: 12-20-2026 (status updated; the body below is the 12-01-2026 preparation record)
Status: COMPLETE (9/9 cells, array 54358695, collected 12-13-2026; see results.md)

## State Block (<= 30 lines)
- Canonical home: `experiments/08_qwen_confirmatory_order_replication_start_01Dec2026`
- Frozen protocol: `PROTOCOL.md` (`sha256: 27730bd92ad086fc7bd6473af89ab0157829025330e2094654e812a0c6249ed3`)
- Sherlock state root: `/scratch/users/brando9/ut_jr1/exp08` (reuses `PREP_OK`, `models/base`, `data/`, `venv/`, and `code/` at trainer commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0` under `/scratch/users/brando9/ut_jr1`)
- Source schedule: `/scratch/users/brando9/ut_jr1/runs/04/schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`)
- Derived schedule: `schedule_joint_prefix_rl_tail.jsonl` (`sha256: 94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`)
- Target matrix: `3` schedule conditions (`interleaved`, `stage_sorted`, `joint_prefix_rl_tail`) x `3` fresh seeds (`1104, 1105, 1106`) = `9` cells on `H100_SXM5` (pooled to `n = 6` paired seeds `1101-1106` with sealed Exp 04 and Exp 07 runs)
- Slurm job ID: array 54358695 (submitted after the preparation recorded here)
- Next (historical, 12-01-2026; all done): commit frozen `PROTOCOL.md` + Exp 08 folder + `experiments/README.md` to `main`, stage to `/scratch/users/brando9/ut_jr1/exp08/code`, run `build_schedules.py`, validate with `JR1_TEST_ONLY=1 bash submit_exp08.sh`, submit array `0-8`, and collect with `collect_exp08.sh` + `analyze_exp08.py`.

## Event Log
- 12-01-2026: Staged frozen `PROTOCOL.md`, byte-exact `configs/`, `build_schedules.py`, `cells08.sbatch`, `submit_exp08.sh`, `collect_exp08.sh`, `analyze_exp08.py`, `test_exp08.py`, `plan/plan.md`, and `plan/helpers/qa.md`.
- 12-01-2026: Applied all Stage 1 mid-effort QA fixes (`MAJOR-1..3`, `MINOR-1..3`), updated `PROTOCOL.md` SHA-256 to `27730bd92ad086fc7bd6473af89ab0157829025330e2094654e812a0c6249ed3`, passed standalone + combined CPU test suites, and wrote `plan/FIX_DONE.md`.
