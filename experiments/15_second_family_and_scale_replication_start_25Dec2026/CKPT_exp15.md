# Exp 15 Checkpoint (`CKPT_exp15.md`)

**Status:** READINESS PROBE QUEUED on Sherlock (`H100_SXM5`)
**Last updated:** 12-25-2026 (`America/Los_Angeles`)
**Sherlock Readiness Job ID:** `57077538` (`readiness15.sbatch`, `-p gpu -C GPU_SKU:H100_SXM5`; replaces cancelled `57067789`)
**Sherlock state directory:** `/scratch/users/brando9/ut_jr1/exp15/`

## Candidates Probed (H100-safe VRAM with `master=fp32` AdamW + `bf16` frozen DPO ref)
1. `allenai/OLMo-2-0425-1B` (second model family, 1.5B, Apache-2.0, ~27 GB VRAM)
2. `HuggingFaceTB/SmolLM2-1.7B` (second model family, 1.7B, Apache-2.0, ~31 GB VRAM)
3. `Qwen/Qwen2.5-3B` (2× scale within Qwen, 3.1B, Apache-2.0, ~56 GB VRAM with gradient checkpointing)

*(Note: 7B models with `master=fp32` AdamW + `bf16` frozen DPO ref require ~126 GB VRAM and exceed 80 GB H100 memory, so they were excluded before launch.)*

## Next Step (once `readiness_summary.json` lands)
1. Inspect `/scratch/users/brando9/ut_jr1/exp15/readiness/readiness_summary.json`.
2. Freeze `PREREG.md` pinning the passing model revision(s) and `n=3` paired-seed contrasts (`replay` vs `jr1` and `stage_sorted` vs `interleaved`), commit to `origin/main`, and submit the Sherlock training array.
