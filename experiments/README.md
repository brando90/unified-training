# Unified-training experiment index

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/README.md>

**Status:** Experiments 00–06 are **COMPLETE** (`0` failed/interrupted/unstarted cells across all campaigns). **Exp 07** (`experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/`) is the active mechanistic follow-up on Sherlock dissecting why `stage_sorted` beat `interleaved` by `+10.34 pp` GSM8K in Exp 04. See [`docs/HYPOTHESIS_AUDIT_11-29-2026.md`](../docs/HYPOTHESIS_AUDIT_11-29-2026.md) for a critical evaluation of all project hypotheses across Exps 00–06.

**Last updated:** 11-29-2026.

## Historical Pythia pilot (completed 10-04-2026)

| Canonical folder | Question/setup | Current status |
|---|---|---|
| [experiments/00_program/](00_program/FINAL_REPORT.md) | Shared literature, methods, reviewed plan, orchestration | Complete: 48/48 cells and 4/4 initial evaluations; original reviewer FAIL findings marked FIXED by implementer; see [FINAL_REPORT.md](00_program/FINAL_REPORT.md) |
| [experiments/01_scratch_joint_objectives/](01_scratch_joint_objectives/README.md) | Randomly initialized Pythia-70m; eight schedules × three seeds | Complete: 24/24 cells and 3/3 initial evaluations; proposed language loss 6.7329 [6.5893, 6.8766] |
| [experiments/02_early_checkpoint_joint_objectives/](02_early_checkpoint_joint_objectives/README.md) | Pythia-160m step10000; eight schedules × three seeds | Complete: 24/24 cells and 1/1 initial evaluation; proposed accuracy 34.2593% [30.5290%, 37.9896%] |

## Qwen2.5-1.5B, Pythia-from-scratch, and ViT campaigns (Exps 03–07)

| Canonical experiment | Prospective cells | Status |
|---|---:|---|
| [experiments/03_qwen_joint_reasoning_retention](03_qwen_joint_reasoning_retention/results.md) | 36 (+1 base) | **Complete (`37/37`, H100, `42.09` GPU-h):** `jr1` beats tuned `sequential` on GSM8K (`63.19%` vs `60.29%`, `+2.91 pp [+1.34, +4.47]`, `p=0.03125`) but fails ARC-Easy retention (`-1.05 pp` vs base) and trails `replay` (`65.33%`), `aioli` (`64.72%`), `smooth_joint` (`64.59%`), and `fixed_joint` (`63.81%`), which pass all 4 criteria; MATH-500 drops across all arms (`35.97%–38.93%` vs base `45.20%`) |
| [experiments/04_qwen_matched_exposure_schedules](04_qwen_matched_exposure_schedules/results.md) | 6 | **Complete (`6/6`, H100, `7.79` GPU-h):** at identical microbatches (`schedule_jr1_9001.jsonl`) and `lr=5e-6`, `stage_sorted` (`PT->SFT->DPO->RL`) beats `interleaved` by `+10.34 pp [+6.34, +14.33]` GSM8K (`73.44%` vs `63.10%`) and `+7.53 pp [+3.05, +12.01]` MATH-500 (`43.60%` vs `36.07%`) in `3/3` seeds (`p-val=n/a`), at the cost of `-2.23 pp` ARC-Easy (`-4.63 pp` vs base) |
| [experiments/05_pythia_scratch_joint_learning](05_pythia_scratch_joint_learning/results.md) | 27 | **Complete (`27/27`, Sherlock V100 fp16):** Pythia 14m/70m/160m × 3 methods × 3 seeds; joint beats sequential on WikiText NLL `3/3` seeds at every size (`4.08–4.86` vs `13.3–24.5`), driven by sequential's post-training collapse |
| [experiments/06_vision_scratch_joint_vs_posttrain](06_vision_scratch_joint_vs_posttrain/results.md) | 30 (+22 expl.) | **Complete (`30/30` frozen + `20` A1 V100 + `2` A2 A4000 exploratory = `52` cells):** ViT-Tiny/Small (Tiny-ImageNet -> CIFAR-100); H1 inconclusive at `n=3` (`+1.40 [-2.36, +5.16]`), `joint better` at exploratory `n=5` (`+1.46 pp [0.14, 2.78]` Tiny, `+3.61 [0.97, 6.26]` Small); H2 retention supported (`+29.92 pp` Tiny) |
| [experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026](07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/README.md) | 12 | **RUNNING (`54133409_[0-11]`, Sherlock `H100_SXM5`):** 4 mechanistic arms (`joint_prefix_rl_tail`, `stage_sorted_rl_pt_replay`, `rl_first_then_joint_suffix`, `stage_sorted_const_lr`) × 3 seeds (`1101–1103`) on `schedule_jr1_9001.jsonl` to test why `stage_sorted` won Exp 04 and whether RL-tail PT replay cures ARC-Easy forgetting |
