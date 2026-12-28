# Exp 15 Checkpoint (`CKPT_exp15.md`)

**Status:** Wave-1 (`57098450`) & Wave-2 (`57105580`) readiness **COMPLETE**; **Part A (`57105555`, `Qwen/Qwen2.5-3B`) `3/7` DONE** (`base_3b`, `interleaved_3b_s1101..1102`, `_3..6` PENDING); **Part B (`AMENDMENT_01.md`) `1/13` DONE** (`base_granite` on `57225917_0`; `_1..5` PENDING; `_6` queued in **`57324367`**; `_7..12` staged & ready as `gpu` QOS slots open); **Part C (`AMENDMENT_02.md`, 6-cell `stage_sorted@1e-6` symmetric $2 \times 2$ control) FROZEN at `941d06f` and staged on Sherlock (`sha256: dafe46a2...`), `0/6` awaiting `gpu` QOS slots**.
**Last updated:** 12-28-2026 (`America/Los_Angeles`)
**Frozen PREREG / Amendment commits:** `PREREG.md` at `ac3883d`; `AMENDMENT_01.md` + Wave-2 summary at `1727c78` (QA-hardened `cells15_partB_and_3b_lr.sbatch` at `0488ab4`); `AMENDMENT_02.md` + `cells15_partC_stage_sorted_lr1e6.sbatch` at `941d06f`.
**Interim harvest:** [`interim_harvest_12-28-2026.json`](interim_harvest_12-28-2026.json) (`sha256: f061b86d5ff03037d1f209bdebdf266659d8d927a81f5a37a6c9e50d2fd3bfc3`, `4/26` cells).

## Sherlock Slurm Job IDs
- Wave-1 readiness (`COMPLETED`, 19m50s): `57098450` -> [`readiness_wave1_summary.json`](readiness_wave1_summary.json) (`sha256: 640f4e2b...`)
- Wave-2 non-Qwen readiness (`COMPLETED`, 44m05s): `57105580` -> [`readiness_wave2_summary.json`](readiness_wave2_summary.json) (`sha256: e6ae5b08...`)
- **Part A (`Qwen/Qwen2.5-3B`, `7` cells, `-t 04:00:00`):** **`57105555`** (`3/7` DONE: `base_3b`, `interleaved_3b_s1101..1102`; `_3..6` PENDING)
- **Part B (`Granite-3.3-2B` + `3B lr=1e-6`, `13` cells, `-t 06:00:00`):** **`57225917`** (`--array=0-5`, `1/6` DONE: `base_granite`, `_1..5` PENDING) + **`57324367`** (`--array=6-6`, `stage_sorted_granite_lr5e-6_s1103` PENDING)
- **Remaining staged submissions (submit as `gpu` QOS `< 100`):**
  1. `sbatch --array=7-12 /scratch/users/brando9/ut_jr1/exp15/cells15_partB_and_3b_lr.sbatch` (6 cells: `interleaved_granite_lr1e-6_s1101..1103`, `interleaved_3b_lr1e-6_s1101..1103`)
  2. `sbatch --array=0-5 /scratch/users/brando9/ut_jr1/exp15/cells15_partC_stage_sorted_lr1e6.sbatch` (6 cells: `stage_sorted_granite_lr1e-6_s1101..1103`, `stage_sorted_3b_lr1e-6_s1101..1103`)
**Sherlock state directory:** `/scratch/users/brando9/ut_jr1/exp15/`
