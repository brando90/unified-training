# Exp 07: `stage_sorted` mechanism & RL-tail PT replay (live results)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/results.md>
**Status:** RUNNING — `12` of `12` cells submitted and queued on Sherlock `H100_SXM5` (Slurm array **`54133409_[0-11]`**, `jr1-e07`, launched `11-29-2026 18:56 PST`). Completed: `0`; failed: `0`; interrupted: `0`; queued/pending: `12` (denominator `12` never shrinks).
**Last updated:** 11-29-2026 18:57 PST

## Denominator & phase status

| Phase | Status | Evidence |
|---|---|---|
| Design & pre-registration | DONE | [PROTOCOL.md](PROTOCOL.md) (frozen at commit `f32cce8`) |
| Schedule build & CPU tests | DONE | `build_schedules.py`, `test_exp07.py` (`2/2` PASS at launch `f32cce8`, expanded to `5/5` PASS) |
| Training / full evaluation | RUNNING | Slurm array **`54133409_[0-11]`** on Sherlock `H100_SXM5` (`/scratch/users/brando9/ut_jr1/exp07/jobs.txt`), code `22e2a426a4bd40fa83e825f0b0d498af9a300ba0` |
| Final verification / analysis | PENDING | Results unavailable until cells finish |

## Pinned schedule SHA-256s (built from `db3c4c6e...`, `1,279` rows each)

- `joint_prefix_rl_tail`: `94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`
- `stage_sorted_rl_pt_replay`: `febfbd1334ddc2b882c83ae0e3b8d8e136b9b425f196b562633709120e582957`
- `rl_first_then_joint_suffix`: `d0319ddb8a506e491ecbb84a54bc1a684eb6b514e57688f521fa6312b28e9fb9`
- `stage_sorted_const_lr`: `47d5ac67d729aad3ad7a431df8cb042d080bd2c56b16737c82e30172f04f84b3`

## Cell manifest

| Array task | Seed | Arm | LR schedule | Slurm job id | State |
|---|---|---|---|---|---|
| 0 | 1101 | `joint_prefix_rl_tail` | cosine `5e-6` | `54133409_0` | PENDING |
| 1 | 1101 | `stage_sorted_rl_pt_replay` | cosine `5e-6` | `54133409_1` | PENDING |
| 2 | 1101 | `rl_first_then_joint_suffix` | cosine `5e-6` | `54133409_2` | PENDING |
| 3 | 1101 | `stage_sorted_const_lr` | constant `5e-6` | `54133409_3` | PENDING |
| 4 | 1102 | `joint_prefix_rl_tail` | cosine `5e-6` | `54133409_4` | PENDING |
| 5 | 1102 | `stage_sorted_rl_pt_replay` | cosine `5e-6` | `54133409_5` | PENDING |
| 6 | 1102 | `rl_first_then_joint_suffix` | cosine `5e-6` | `54133409_6` | PENDING |
| 7 | 1102 | `stage_sorted_const_lr` | constant `5e-6` | `54133409_7` | PENDING |
| 8 | 1103 | `joint_prefix_rl_tail` | cosine `5e-6` | `54133409_8` | PENDING |
| 9 | 1103 | `stage_sorted_rl_pt_replay` | cosine `5e-6` | `54133409_9` | PENDING |
| 10 | 1103 | `rl_first_then_joint_suffix` | cosine `5e-6` | `54133409_10` | PENDING |
| 11 | 1103 | `stage_sorted_const_lr` | constant `5e-6` | `54133409_11` | PENDING |

**TLDR-end:** [unified-training: Exp 07] All 12/12 H100 cells submitted on Sherlock (`54133409_[0-11]`) and queued (`PENDING`) to dissect Exp 04 `stage_sorted` vs `interleaved` and test RL-tail PT replay.
**Snapshot:**
```text
Prospective cells: 12 (4 arms x 3 seeds 1101-1103)
Submitted: 12 (Slurm array 54133409_[0-11], H100_SXM5)
Completed: 0 | Failed: 0 | Interrupted: 0 | Pending: 12
```
