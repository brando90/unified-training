# Exp 13: Continuous-Metric and Format-Robust Re-Evaluation of Retained Final Checkpoints (start 12-21-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/13_continuous_metric_reeval_of_retained_checkpoints_start_21Dec2026/README.md>
**Status:** COMPLETE & VERIFIED (12-25-2026; Amendment 01 CPU rescore + `verify_exp13.py --require-rescoring` PASS, `53/53` cells, `52/52` parity, `0` failures). See [`results.md`](results.md).
**TLDR:** No retraining. Re-evaluate the 52 retained final checkpoints (Exp 03, 04, 08 plus base) on GSM8K test (n = 1,319) with continuous likelihood, sampled pass rates, a format split and an 8-shot base control, to see whether the staged-versus-joint conclusions depend on greedy strict exact match.

**Project goal link:** this experiment tests whether the staged-versus-joint post-training conclusions (stage_sorted over interleaved; replay and staged methods over joint methods) survive metrics that are not greedy strict exact match, separating "cannot format" from "cannot solve".

Files: `PREREG.md` (frozen before any evaluation), `eval_exp13.py` and `exp13_metrics.py` (inference-only evaluator and pure metric code), `test_exp13.py` (unit tests), `cells13.sbatch` (Slurm array), later `analyze_exp13.py`, `verify_exp13.py`, `results.md`, `paper_patch.md`, `qa/`.
Checkpoints are read-only on Sherlock scratch (`/scratch/users/brando9/ut_jr1/{runs,exp08/runs}`); outputs go to `/scratch/users/brando9/ut_jr1/exp13`. Per-item dumps stay off Git (archive: `~/Documents/agent-reports/12-21-2026-unified-training-exp13/`).
