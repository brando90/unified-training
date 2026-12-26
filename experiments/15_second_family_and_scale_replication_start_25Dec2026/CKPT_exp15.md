# Exp 15 Checkpoint (`CKPT_exp15.md`)

**Status:** READINESS PROBE QUEUED on Sherlock (`H100_SXM5`)
**Last updated:** 12-26-2026 (`America/Los_Angeles`)
**Sherlock Readiness Job ID:** `57098450` (`readiness15.sbatch`, `-p gpu -C GPU_SKU:H100_SXM5`, `-t 01:00:00`, `readiness_exp15.py` `sha256: 13bf4e9d...`; replaces `57077538` which downloaded all 3 models into `/scratch/users/brando9/ut_jr1/hf/hub` and exited on a 1-line `rl/train.jsonl` `KeyError: 'question'` schema mismatch, now fixed and unit-tested)
**Sherlock state directory:** `/scratch/users/brando9/ut_jr1/exp15/`

## Candidates Probed (H100-safe VRAM with `master=fp32` AdamW + `bf16` frozen DPO ref)
1. `allenai/OLMo-2-0425-1B` (second model family, 1.5B, Apache-2.0, ~27 GB VRAM)
2. `HuggingFaceTB/SmolLM2-1.7B` (second model family, 1.7B, Apache-2.0, ~31 GB VRAM)
3. `Qwen/Qwen2.5-3B` (2× scale within Qwen, 3.1B, Apache-2.0, ~56 GB VRAM with gradient checkpointing)

*(Note: 7B models with `master=fp32` AdamW + `bf16` frozen DPO ref require ~126 GB VRAM and exceed 80 GB H100 memory, so they were excluded before launch.)*

## Next Step (once `readiness_summary.json` lands)
1. Inspect `/scratch/users/brando9/ut_jr1/exp15/readiness/readiness_summary.json`.
2. Freeze `PREREG.md` pinning the passing model revision(s) and `n=3` paired-seed contrasts (`replay` vs `jr1` and `stage_sorted` vs `interleaved`), commit to `origin/main`, and submit the Sherlock training array.
