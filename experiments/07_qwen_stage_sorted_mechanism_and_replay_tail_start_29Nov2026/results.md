# Exp 07: `stage_sorted` mechanism & RL-tail PT replay (live results)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/results.md>
**Status:** PREPARATION — frozen `PROTOCOL.md`, configs, and schedule builder verified; awaiting Sherlock submission.
**Last updated:** 11-29-2026

## Denominator & phase status

`12` prospective training cells (`4` arms × `3` paired seeds `1101–1103`). Completed: `0`; failed: `0`; interrupted: `0`; queued/unstarted: `12` (denominator `12` never shrinks).

| Phase | Status | Evidence |
|---|---|---|
| Design & pre-registration | DONE | [PROTOCOL.md](PROTOCOL.md) |
| Schedule builder & CPU tests | DONE | `build_schedules.py`, `test_exp07.py` |
| Sherlock schedule build & array launch | PENDING | Pending submission |
| Evaluation & final analysis | PENDING | Results unavailable |

## Cell manifest

| Array task | Seed | Arm | LR schedule | Slurm job id | State |
|---|---|---|---|---|---|
| 0 | 1101 | `joint_prefix_rl_tail` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 1 | 1101 | `stage_sorted_rl_pt_replay` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 2 | 1101 | `rl_first_then_joint_suffix` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 3 | 1101 | `stage_sorted_const_lr` | constant `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 4 | 1102 | `joint_prefix_rl_tail` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 5 | 1102 | `stage_sorted_rl_pt_replay` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 6 | 1102 | `rl_first_then_joint_suffix` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 7 | 1102 | `stage_sorted_const_lr` | constant `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 8 | 1103 | `joint_prefix_rl_tail` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 9 | 1103 | `stage_sorted_rl_pt_replay` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 10 | 1103 | `rl_first_then_joint_suffix` | cosine `5e-6` | PENDING_SUBMIT | UNSTARTED |
| 11 | 1103 | `stage_sorted_const_lr` | constant `5e-6` | PENDING_SUBMIT | UNSTARTED |
