# Exp 07 execution checkpoint (`CKPT_exp07.md`)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/CKPT_exp07.md>
Created: 11-29-2026
Last updated: 11-29-2026 18:57 PST
Status: RUNNING (QUEUED ON SHERLOCK, JOB 54133409_[0-11])

## State block (<= 30 lines)
- Canonical home: `experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026`
- Sherlock state root: `/scratch/users/brando9/ut_jr1/exp07` (`code/`, `schedules/`, `runs/`, `jobs.txt`)
- Source schedule: `/scratch/users/brando9/ut_jr1/runs/04/schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`)
- Target matrix: `4` arms × `3` seeds (`1101–1103`) = `12` cells on `H100_SXM5`
- Slurm job ID: `54133409_[0-11]` (`jr1-e07`, submitted `2026-11-29T18:56:43-08:00`, all `12` `PENDING`, `--mail-type=END,FAIL` to `brando.science@gmail.com`)
- Collect command when complete: inspect `/scratch/users/brando9/ut_jr1/exp07/runs/*/CELL_DONE`, `receipt.json`, `eval/{full_100,lc_*}/summary.json`, then run analysis against Exp 04 baselines (`interleaved` `63.10%`, `stage_sorted` `73.44%`).

## Event log
- 11-29-2026: Created frozen `PROTOCOL.md`, `configs/`, `build_schedules.py`, `test_exp07.py`, `cells07.sbatch`, `submit_exp07.sh`; pushed `f32cce8`.
- 11-29-2026 18:56 PST: Built 4 schedules on Sherlock, verified `2/2` `test_exp07.py` on Sherlock, submitted `54133409_[0-11]` (`H100_SXM5`), verified `12` `PENDING` tasks in `squeue`.
