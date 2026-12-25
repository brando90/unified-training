# Exp 15: Second Model Family & Larger-Scale Replication (start 12-25-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/README.md>
**TLDR:** Closes the primary external-validity limitation (single 1.5B Qwen model) by probing H100-safe ungated Apache-2.0 base models (`allenai/OLMo-2-0425-1B`, `HuggingFaceTB/SmolLM2-1.7B`, and `Qwen/Qwen2.5-3B`) under hardened readiness gates (worst-case DPO `8x1024` & RL `32x1024`/`32x1536` VRAM, non-Qwen BOS ablation, production stop strings, `dev_gsm8k >= 10%`, `rl_informative >= 25%`) before freezing `PREREG.md` (with dev-split LR selection and `n = 6` for `replay` vs `jr1`).

**Project goal link:** This experiment tests whether the paper's core findings (no joint method beats staged replay; `stage_sorted` outperforms `interleaved` on matched microbatches) generalize to a second pretrained model family and/or larger model scale.

Files:
- [`readiness_exp15.py`](readiness_exp15.py) — hardened H100 readiness probe (worst-case RL/DPO VRAM, BOS ablation, explicit readiness thresholds).
- [`test_readiness_exp15.py`](test_readiness_exp15.py) — CPU unit tests for readiness gate logic.
- [`readiness15.sbatch`](readiness15.sbatch) — Sherlock `H100_SXM5` readiness job.
- [`CKPT_exp15.md`](CKPT_exp15.md) — live checkpoint and launch state.
