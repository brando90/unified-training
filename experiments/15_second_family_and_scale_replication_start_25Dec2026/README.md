# Exp 15: Second Model Family & Larger-Scale Replication (start 12-25-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/README.md>
**TLDR:** Closes the primary external-validity limitation (single 1.5B Qwen model) by probing H100-safe ungated Apache-2.0 base models (`allenai/OLMo-2-0425-1B`, `HuggingFaceTB/SmolLM2-1.7B`, and `Qwen/Qwen2.5-3B`) for GSM8K readiness, RL reward variance, and fp32-AdamW + bf16-ref peak VRAM before freezing `PREREG.md` and launching matched-work (`replay` vs `jr1`) and matched-microbatch (`stage_sorted` vs `interleaved`) replications.

**Project goal link:** This experiment tests whether the paper's core findings (no joint method beats staged replay; `stage_sorted` outperforms `interleaved` on matched microbatches) generalize to a second pretrained model family and/or larger model scale.

Files:
- [`readiness_exp15.py`](readiness_exp15.py) — H100 readiness probe (dev GSM8K accuracy, RL 16×8 informative-group variance, fp32-AdamW + bf16-ref VRAM test).
- [`readiness15.sbatch`](readiness15.sbatch) — Sherlock Slurm job (`57067789`).
- [`CKPT_exp15.md`](CKPT_exp15.md) — live checkpoint and launch state.
