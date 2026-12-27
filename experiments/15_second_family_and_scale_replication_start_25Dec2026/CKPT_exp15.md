# Exp 15 Checkpoint (`CKPT_exp15.md`)

**Status:** Wave-1 readiness **COMPLETE** (`57098450`); Wave-2 non-Qwen readiness **COMPLETE** (`57105580`); **Part A (`Qwen/Qwen2.5-3B`, `7` cells) RUNNING (`57105555`, `1/7` DONE: `base_3b`, `_1..6` `PD`, `-t 04:00:00`)**; **Part B (`ibm-granite/granite-3.3-2b-base` + `Qwen2.5-3B lr=1e-6`, `13` cells, `-t 06:00:00`) batch 1 (`--array=0-5`) QUEUED (`57225917`)**; batch 2 (`--array=6-12`) staged on Sherlock and ready to submit as soon as 7 `gpu` QOS slots free up (`100`-task user cap).
**Last updated:** 12-27-2026 (`America/Los_Angeles`)
**Frozen PREREG / Amendment commits:** `PREREG.md` at `ac3883d`; `AMENDMENT_01.md` + Wave-2 summary at `1727c78` (QA-hardened sbatch `-t 06:00:00` + inherited `_jr1_on_usr1` committed 12-27-2026).
**Sherlock Slurm Job IDs:**
- Wave-1 readiness (`COMPLETED`, 19m50s): `57098450` -> [`readiness_wave1_summary.json`](readiness_wave1_summary.json) (`sha256: 640f4e2b...`)
- Wave-2 non-Qwen readiness (`COMPLETED`, 44m05s): `57105580` -> [`readiness_wave2_summary.json`](readiness_wave2_summary.json) (`sha256: e6ae5b08...`) — `ibm-granite/granite-3.3-2b-base` (`29.69%` dev `no_bos`, `43.75%` RL inf, `52.1–56.4 GB` VRAM) and `microsoft/phi-2` passed `5/5`; `granite-3.3-2b-base` selected (`no_bos_passed=true`).
- **Part A (`Qwen/Qwen2.5-3B`, `7` `H100_SXM5` cells, `-t 04:00:00`):** **`57105555`** (`--array=0-6`, `1/7` DONE: `base_3b` GSM8K `71.57%`, MATH-500 `58.60%`, ARC-Easy `73.15%`, MMLU `65.60%`, WikiText NLL `2.1355`)
- **Part B + `3B lr=1e-6` (`13` `H100_SXM5` cells, `-t 06:00:00`, `--mem=96G`):** batch 1 **`57225917`** (`--array=0-5`: `base_granite`, `interleaved_granite_lr5e-6_s1101..1103`, `stage_sorted_granite_lr5e-6_s1101..1102`); batch 2 (`--array=6-12`) ready via `sbatch --array=6-12 /scratch/users/brando9/ut_jr1/exp15/cells15_partB_and_3b_lr.sbatch` once 7 `gpu` QOS slots open.
**Sherlock state directory:** `/scratch/users/brando9/ut_jr1/exp15/`
