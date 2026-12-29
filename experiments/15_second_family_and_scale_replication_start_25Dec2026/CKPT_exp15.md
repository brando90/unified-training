# Exp 15 Checkpoint (`CKPT_exp15.md`)

**Status:** Wave-1 (`57098450`) & Wave-2 (`57105580`) readiness **COMPLETE**; **Part A (`57105555`, `Qwen/Qwen2.5-3B`) `4/7` DONE** (`base_3b`, `interleaved_3b_s1101..1103` `3/3` DONE; `_4..6` `stage_sorted_3b` PENDING); **Part B (`AMENDMENT_01.md`) `3/13` DONE** (`base_granite`, `interleaved_granite_lr5e-6_s1101..1102` on `57225917_0..2`; `_3..5` PENDING; `_6` queued in **`57324367`**; `_10..11` [`interleaved_3b_lr1e-6_s1101..1102`] queued in **`57410840`** at `-t 04:00:00`; `_7..9` & `_12` staged awaiting `gpu` QOS `< 100`); **Part C (`AMENDMENT_02.md`, 6-cell `stage_sorted@1e-6` symmetric $2 \times 2$ control) FROZEN at `941d06f` and staged on Sherlock (`sha256: dafe46a2...`), `0/6` awaiting `gpu` QOS `< 100`**.
**Last updated:** 12-29-2026 (`America/Los_Angeles`)
**Frozen PREREG / Amendment commits:** `PREREG.md` at `ac3883d`; `AMENDMENT_01.md` + Wave-2 summary at `1727c78` (QA-hardened `cells15_partB_and_3b_lr.sbatch` at `0488ab4`); `AMENDMENT_02.md` + `cells15_partC_stage_sorted_lr1e6.sbatch` at `941d06f`.
**Latest interim harvest:** [`interim_harvest_12-29-2026.json`](interim_harvest_12-29-2026.json) (`sha256: 7aa1ab7d2189dd2aa097eaaa8eebca934a8cbcf5a9ff16bb23154b7e415c7c33`, `7/26` cells, `0` failed, all `code_commit=22e2a426...`).
**Earlier interim harvest:** [`interim_harvest_12-28-2026.json`](interim_harvest_12-28-2026.json) (`sha256: f061b86d...`, `4/26` cells).

## Sherlock Slurm Job IDs
- Wave-1 readiness (`COMPLETED`, 19m50s): `57098450` -> [`readiness_wave1_summary.json`](readiness_wave1_summary.json) (`sha256: 640f4e2b...`)
- Wave-2 non-Qwen readiness (`COMPLETED`, 44m05s): `57105580` -> [`readiness_wave2_summary.json`](readiness_wave2_summary.json) (`sha256: e6ae5b08...`)
- **Part A (`Qwen/Qwen2.5-3B`, `7` cells, `-t 04:00:00`):** **`57105555`** (`4/7` DONE: `base_3b`, `interleaved_3b_s1101..1103`; `_4..6` `stage_sorted_3b` PENDING)
- **Part B (`Granite-3.3-2B` + `3B lr=1e-6`, `13` cells):** **`57225917`** (`--array=0-5`, `-t 06:00:00`, `3/6` DONE: `base_granite`, `interleaved_granite_lr5e-6_s1101..1102`, `_3..5` PENDING) + **`57324367`** (`--array=6`, `-t 06:00:00`, `stage_sorted_granite_lr5e-6_s1103` PENDING) + **`57410840`** (`--array=10,11`, `-t 04:00:00`, `interleaved_3b_lr1e-6_s1101..1102` PENDING)
- **Remaining staged submissions (`10` cells; submit in priority order as `gpu` QOS `< 100`):**
  1. `sbatch --array=12 -t 04:00:00 /scratch/users/brando9/ut_jr1/exp15/cells15_partB_and_3b_lr.sbatch` (`interleaved_3b_lr1e-6_s1103`)
  2. `sbatch --array=3-5 -t 04:00:00 /scratch/users/brando9/ut_jr1/exp15/cells15_partC_stage_sorted_lr1e6.sbatch` (`stage_sorted_3b_lr1e-6_s1101..1103`)
  3. `sbatch --array=7-9 -t 06:00:00 /scratch/users/brando9/ut_jr1/exp15/cells15_partB_and_3b_lr.sbatch` (`interleaved_granite_lr1e-6_s1101..1103`)
  4. `sbatch --array=0-2 -t 06:00:00 /scratch/users/brando9/ut_jr1/exp15/cells15_partC_stage_sorted_lr1e6.sbatch` (`stage_sorted_granite_lr1e-6_s1101..1103`)
**Sherlock state directory:** `/scratch/users/brando9/ut_jr1/exp15/`
