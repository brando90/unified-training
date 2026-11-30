# Exp 07 execution checkpoint (`CKPT_exp07.md`)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/CKPT_exp07.md>
Created: 11-29-2026
Last updated: 11-29-2026
Status: PREPARATION

## State block (<= 30 lines)
- Canonical home: `experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026`
- Sherlock state root: `/scratch/users/brando9/ut_jr1/exp07` (reuses `PREP_OK`, `models/base`, `data/`, `venv/` under `/scratch/users/brando9/ut_jr1`)
- Source schedule: `/scratch/users/brando9/ut_jr1/runs/04/schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`)
- Target matrix: `4` arms × `3` seeds (`1101–1103`) = `12` cells on `H100_SXM5`
- Slurm job ID: pending submission
- Next: run `test_exp07.py`, commit frozen `PROTOCOL.md` + scripts to `main`, stage onto Sherlock, build schedules, run `sbatch --test-only`, submit array, update `results.md` + this log.

## Event log
- 11-29-2026: Created frozen `PROTOCOL.md`, `configs/`, `build_schedules.py`, `test_exp07.py`, `cells07.sbatch`, `submit_exp07.sh`.
