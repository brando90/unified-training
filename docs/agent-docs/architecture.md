# Architecture — unified-training

There is no top-level `src/` package. Each campaign keeps its code, protocol, and results in its own `experiments/` folder. Shared pilot code lives in `experiments/00_program/` and is imported by later experiments that still need it.

## Folder map

| Path | Role |
|---|---|
| `experiments/00_program/` | Completed pilot harness: objectives, training engine, controller, evaluation, calibration, supervisor, and `test_*.py`. Frozen with the 48-cell pilot. |
| `experiments/01_scratch_joint_objectives/` | Pilot results for randomly initialized Pythia-70m. |
| `experiments/02_early_checkpoint_joint_objectives/` | Pilot results for the Pythia-160m early checkpoint. |
| `experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/` | Qwen2.5-1.5B joint-reasoning trainer (`train.py`, `data.py`, `evaluate.py`, `controllers.py`), frozen `configs/protocol_v1/`, and Sherlock submit scripts under `jr1/sherlock/`. |
| `experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1_campaign.py` | Earlier campaign harness kept beside the trainer. |
| `experiments/04_qwen_matched_exposure_schedules/` | Matched-exposure schedule comparison. Training reuses the Exp 03 trainer and `jr1/sherlock/schedule04.sbatch`. |
| `experiments/05_pythia_scratch_joint_learning/p05/` | Pythia-from-scratch campaign (14m, 70m, 160m): data, train, calibrate, collect. Cluster scripts live in `cluster/`. |
| `experiments/06_vision_scratch_joint_vs_posttrain/` | ViT Tiny-ImageNet to CIFAR-100 comparison, analysis tables, and amendment notes. |
| `experiments/07_*` to `experiments/10_*` | Qwen2.5-1.5B follow-ups. Each keeps its frozen `PROTOCOL.md` or `PREREG.md`, analysis script, `collect*/` or `collected/` cell evidence, and `results.md`. Exp 08 and Exp 10 ship their own Slurm or SNAP launchers. Exp 09 is analysis only (`verify_verdict.py`). |
| `experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/` | Read-only release audit (`audit_release.py`), its tests, `audit_output.json`, and the sha256 manifests (`ITEMS_SHA256SUMS.txt`, `LOGS_SHA256SUMS.txt`) of the per-item dumps and training logs that were archived outside Git and removed from `main`. |
| `paper/` | Negative-result paper: `main.tex`, `main.bbl`, `refs.bib`, `make_bib.py`, `make_fig1.py`, `verify_paper_numbers.py` (recomputes the benchmark means and paired contrasts the paper quotes from raw cells and checks input hashes; LC-AUC, RL-update counts and work totals are quoted from the receipts, not recomputed), and the `qa/` review trail. |
| `latex/` | Chronological mega technical report (`mega_tech_report.pdf`, one fragment per result under `results/`). Rebuild with the `mega-tech-report` skill builder and `--latex-dir latex`. |
| `experiments/CKPT_MASTER_*.md` | Coordinator checkpoints for the finished pilot and the 10-05-2026 campaign handoff. Later scientific status is in each experiment's `results.md`. |

## Conventions

- A measured protocol, once frozen, stays in that experiment's `expt_v1/PROTOCOL.md`. A later scientific change is a new prospective version and does not erase failed evidence.
- Cell counts in `results.md` keep the full denominator, including failed, interrupted, and unstarted cells.
- Sherlock job ids, calibration receipts, and collect indexes under `experiments/03_qwen_joint_reasoning_retention/collect/` are evidence. Do not regenerate them to match a local scratch path.
