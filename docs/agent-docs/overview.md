# Overview — unified-training

Test whether mixing pretraining, supervised fine-tuning, preference learning, and reasoning reinforcement learning throughout training improves reasoning while retaining general capability. The proposed joint method uses validation progress and compute cost to adapt the mixture. These runs estimate that comparison under the stated models and budgets. They do not establish a general advantage.

Two questions stay separate: what works from random initialization, and what works when continuing an early pretrained checkpoint.

- **Repository:** https://github.com/brando90/unified-training
- **Human README:** [`README.md`](../../README.md)
- **Experiment index:** [`experiments/README.md`](../../experiments/README.md)
- **Original proposal:** [`experiments/00_program/original_proposal.md`](../../experiments/00_program/original_proposal.md) and the [Google Doc](https://docs.google.com/document/d/1j_qSj77AdW0qhZHgQwYfpgLqeumpksd0E67-uj6VL9E/edit)
- **Related project:** https://github.com/brando90/zip-mix

## Where the live record is

Read the per-experiment `results.md` before trusting the index. [`experiments/README.md`](../../experiments/README.md) was last edited 10-26-2026 and still says Exp 03 and Exp 04 had not launched.

| Folder | Record to trust | State recorded on `main` |
|---|---|---|
| [`experiments/00_program/`](../../experiments/00_program/FINAL_REPORT.md) | Final report, 10-04-2026 | 48/48 pilot cells and 4/4 untouched evaluations complete. Do not restart this queue. |
| [`experiments/01_scratch_joint_objectives/`](../../experiments/01_scratch_joint_objectives/results.md) | `results.md` | Complete: Pythia-70m from scratch, 24/24. |
| [`experiments/02_early_checkpoint_joint_objectives/`](../../experiments/02_early_checkpoint_joint_objectives/results.md) | `results.md` | Complete: Pythia-160m step 10000, 24/24. |
| [`experiments/03_qwen_joint_reasoning_retention/`](../../experiments/03_qwen_joint_reasoning_retention/results.md) | `results.md`, updated 11-25-2026 13:00 PST | 3 of 36 training cells done (sequential, replay, fixed_joint, seed 1101) plus the untouched base accounting. 0 failed. |
| [`experiments/04_qwen_matched_exposure_schedules/`](../../experiments/04_qwen_matched_exposure_schedules/results.md) | `results.md`, updated 11-25-2026 13:00 PST | 2 of 6 cells done (interleaved and stage_sorted, seed 1101). 0 failed. |
| [`experiments/05_pythia_scratch_joint_learning/`](../../experiments/05_pythia_scratch_joint_learning/results.md) | `results.md` | Complete: 27/27 cells, Sherlock V100 fp16. |
| [`experiments/06_vision_scratch_joint_vs_posttrain/`](../../experiments/06_vision_scratch_joint_vs_posttrain/README.md) | README and `results.md`, 10-26-2026 | Complete, including the labelled exploratory amendments. |

Large models, dataset caches, and Slurm outputs stay in documented cluster storage and out of Git. No external model-provider calls are part of this repo's workflow.
