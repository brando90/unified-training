# Matched exposure and objective ordering: execution checkpoint

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/04_qwen_matched_exposure_schedules/CKPT_execution.md>
Created: 10-05-2026 10:25 PDT
Last updated: 11-29-2026 19:25 PST
Status: COMPLETE — `6/6` `H100_SXM5` cells verified (`7.79` GPU-hours, `0` failed/interrupted/unstarted)

## Current state (`<=30` lines; historical log appended below)

- **Archive & JSON:** Reuses `collect/cell_summaries_final.json` (`sha256: b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816`) and frozen `schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`).
- **Slurm jobs:** Initial array `50782977_[0-5]` + requeued per-cell tasks (`51023930`–`53826947`; exact per-cell IDs in `results.md`).
- **Headline:** `stage_sorted` (`PT -> SFT -> DPO -> RL`) beats `interleaved` by `+10.34 pp [+6.34, +14.33]` GSM8K (`73.44%` vs `63.10%`, `3/3` seeds) and `+7.53 pp [+3.05, +12.01]` MATH-500 (`43.60%` vs `36.07%`, `3/3` seeds), `p-val=n/a`, while dropping ARC-Easy `-2.23 pp [-2.92, -1.55]` (`-4.63 pp` vs base `71.59%`).
- **Next:** Dissect mechanism and test RL-tail PT replay in [Exp 07](../07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/README.md) (`54133409_[0-11]`).

---

## Historical log (preserved)

- Canonical home: `experiments/04_qwen_matched_exposure_schedules`.
- Read the [campaign plan](../03_qwen_joint_reasoning_retention/PLAN.md) and [execution runbook](../03_qwen_joint_reasoning_retention/expt_v1/cc.md).
- Preserve all historical pilot artifacts. No new measured run has started.
- Shared Qwen readiness passed (105/128 mixed-success groups; 3.32% truncation), but no exposure schedule has been selected or frozen.
- Next: wait for the development-only Qwen readiness gate, then freeze and replay the selected schedule only if the shared matrix is admitted.
- Resource limit is a shared new 96 device-hour campaign ceiling, never per experiment or per worker.
- Actual host/process/run identity and private storage are in the dispatch receipt; update this checkpoint after acknowledgement and every meaningful phase.

### Measured cells submitted (11-02-2026 06:53 PST)

- Protocol v1 frozen (commit 7b391ce); schedule hash db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192 (job 50524408). cells04 array 0-5 submitted as Slurm job 50782977 on H100_SXM5, code 22e2a426a4bd. All 6 tasks PENDING; first start estimate 11-02-2026 18:39 PST.
- Per-cell job ids are `50782977_<i>` (table in [results.md](results.md)).
- Next: collect (AT-574) when tasks end; a failed task is rerun once with `JR1_ARRAY=<i>`.

### Final collection & verification completed (11-29-2026 19:25 PST)

- Collected all `6/6` `CELL_DONE` cells from Sherlock, verified `collect/cell_summaries_final.json` (`sha256: b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816`), generated `analysis/analysis_final.json` + PNG plot, and published [`results.md`](results.md).
