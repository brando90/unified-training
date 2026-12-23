# Overview — unified-training

Test whether mixing pretraining, supervised fine-tuning, preference learning, and reasoning reinforcement learning throughout training improves reasoning while retaining general capability. Two questions stay separate: what works from random initialization, and what works when continuing a pretrained checkpoint.

- **Repository:** https://github.com/brando90/unified-training
- **Human README:** [`README.md`](../../README.md)
- **Experiment index:** [`experiments/README.md`](../../experiments/README.md)
- **Original proposal:** [`experiments/00_program/original_proposal.md`](../../experiments/00_program/original_proposal.md) and the [Google Doc](https://docs.google.com/document/d/1j_qSj77AdW0qhZHgQwYfpgLqeumpksd0E67-uj6VL9E/edit)
- **Related project:** https://github.com/brando90/zip-mix

## Where the live record is (as of 12-20-2026)

| Folder | Record to trust | State recorded on `main` |
|---|---|---|
| [`experiments/00_program/`](../../experiments/00_program/FINAL_REPORT.md) | Final report, 10-04-2026 | Complete: 48/48 pilot cells and 4/4 untouched evaluations. Do not restart this queue. |
| [`experiments/01_scratch_joint_objectives/`](../../experiments/01_scratch_joint_objectives/results.md) | `results.md` | Complete: Pythia-70m from scratch, 24/24. |
| [`experiments/02_early_checkpoint_joint_objectives/`](../../experiments/02_early_checkpoint_joint_objectives/results.md) | `results.md` | Complete: Pythia-160m step 10000, 24/24. |
| [`experiments/03_qwen_joint_reasoning_retention/`](../../experiments/03_qwen_joint_reasoning_retention/results.md) | `results.md`, 11-29-2026 | **Complete (`37/37` H100 cells, `42.09` GPU-h):** `jr1` beats `sequential` (`+2.91 pp`, `p=0.03125`) but fails ARC-Easy retention and trails `replay`/`aioli`/`smooth_joint`/`fixed_joint`. |
| [`experiments/04_qwen_matched_exposure_schedules/`](../../experiments/04_qwen_matched_exposure_schedules/results.md) | `results.md`, 11-29-2026 | **Complete (`6/6` H100 cells, `7.79` GPU-h):** `stage_sorted` beats `interleaved` by `+10.34 pp` GSM8K and `+7.53 pp` MATH-500 (`3/3` seeds), with `-2.23 pp` ARC-Easy. |
| [`experiments/05_pythia_scratch_joint_learning/`](../../experiments/05_pythia_scratch_joint_learning/results.md) | `results.md` | Complete: 27/27 cells, Sherlock V100 fp16. |
| [`experiments/06_vision_scratch_joint_vs_posttrain/`](../../experiments/06_vision_scratch_joint_vs_posttrain/README.md) | README and `results.md`, 10-26-2026 | Complete: `30/30` frozen + `20` A1 (V100) + `2` A2 (A4000) exploratory = `52` cells. |
| [`experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/`](../../experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/README.md) | `results.md` / `PROTOCOL.md`, 11-30-2026 | **Complete (`12/12` H100 cells, `22.55` GPU-h):** mechanism arms for Exp 04 `stage_sorted` vs `interleaved`; descriptive at `n=3`. |
| [`experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/`](../../experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/results.md) | `results.md`, 12-13-2026 | **Complete (`9/9` H100 cells):** pooled `n=6`, `stage_sorted - interleaved` GSM8K `+10.12 pp [+7.48, +12.76]`, `6/6`, `p=0.03125` (confirmed). |
| [`experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/`](../../experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/results.md) | `results.md`, 12-13-2026 | **Complete (CPU only):** hash-pinned verdict and the arXiv / SDR checklist `B1-B6`, `S1-S4`. |
| [`experiments/10_lr_matched_controls_snap_start_13Dec2026/`](../../experiments/10_lr_matched_controls_snap_start_13Dec2026/results.md) | `results.md`, 12-14-2026 | **Complete (`11/11` SNAP H200 cells):** learning-rate-matched controls; J-R1 advantage keeps its direction (interval not interpreted: hardware-drift check failed; confirmed same-hardware in Exp 12), staging advantage weakened. |
| [`experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/`](../../experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md) | `results.md`, 12-20-2026 | **Complete (CPU only):** release-readiness audit and open author decisions. |
| [`experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/`](../../experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/results.md) | `results.md`, 12-22-2026 | **Complete (`6/6` SNAP H200 cells):** SAME-HARDWARE CONFIRMED: J-R1 minus lr-matched sequential `+4.51 pp [+1.66, +7.36]` GSM8K (`6/6`, `p=0.03125`); six-seed J-R1 drift `+0.80 pp [-0.32, +1.91]`. |
| [`paper/`](../../paper/main.tex) | `main.tex`, `main.pdf` (v3.5) | Pre-registered negative-result paper; numbers recomputed by `paper/verify_paper_numbers.py`; review trail in `paper/qa/`. |

Large models, dataset caches, and Slurm outputs stay in documented cluster storage and out of Git. No external model-provider calls are part of this repo's workflow.
