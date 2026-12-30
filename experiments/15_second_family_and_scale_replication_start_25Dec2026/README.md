# Exp 15: Second Model Family & Larger-Scale Replication (start 12-25-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/README.md>
**As of 12-30-2026.** We test whether staging the same scheduled examples instead of interleaving them improves reasoning on Qwen2.5-3B and Granite-3.3-2B. The six paired comparisons use three seeds each. They test ordering and learning rate. The six-method replay benchmark remains specific to Qwen2.5-1.5B.

The [original plan](PREREG.md), [second-family selection](AMENDMENT_01.md) and [low-rate staged controls](AMENDMENT_02.md) define 26 cells. The [Wave 3 dispatch plan](wave3/PREREG.md) covers the ten tasks that had never been submitted as of the first queue check. Use [results](results.md) for measured evidence and the [checkpoint](CKPT_exp15.md) for current queue status.

## Programs and evidence
- [`readiness_exp15.py`](readiness_exp15.py) — hardened H100 readiness probe (worst-case RL/DPO VRAM, BOS ablation, explicit readiness thresholds).
- [`test_readiness_exp15.py`](test_readiness_exp15.py) — CPU unit tests for readiness gate logic.
- [`readiness15.sbatch`](readiness15.sbatch) — Sherlock `H100_SXM5` readiness job.
- [`CKPT_exp15.md`](CKPT_exp15.md) — live checkpoint and launch state.
- [Harvest analyzer](analyze_exp15.py) and [receipt and inference tests](test_analyze_exp15.py) for the six planned comparisons.
- [Wave 3 evidence and dispatch code](wave3/) and [capacity and duplicate tests](test_queue_exp15.py).
