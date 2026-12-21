# Build and dev — unified-training

Checks are CPU unit tests and recomputation scripts over committed evidence (synthetic fixtures where a test builds its own). They do not launch Sherlock jobs and they do not download model weights except where a test already skips when a local tokenizer is missing.

Run a check from the directory its module imports expect.

## Pilot harness (`experiments/00_program`)

Imports are bare (`from training import ...`), so the working directory is the harness folder:

```bash
cd experiments/00_program
python -m unittest test_training test_aioli test_calibration test_controller test_integrity test_supervisor -v
```

On macOS this suite is known to fail 8 of 63 tests, all for platform or environment reasons: 4 errors from Linux-only `/proc` reads (`common.py`), 3 errors because `test_integrity.py` needs the uncommitted `data/prepared/gsm_*.jsonl`, and 1 failure in the frozen `test_aioli.py` (`test_unequal_cost_column_division_reverses_true_effects` compares floats exactly: `15.999999999999996` vs `16.0`). The frozen files are not edited, because `frozen_program.json` pins their hashes. Run the suite on Linux with the prepared data for a clean result.

## Exp 03 trainer

Commands are the ones recorded in each test file. Run them from `experiments/03_qwen_joint_reasoning_retention/expt_v1`:

```bash
cd experiments/03_qwen_joint_reasoning_retention/expt_v1
python -m unittest jr1.test_train jr1.test_data -v   # needs pyahocorasick (declared in jr1/sherlock/requirements-top.txt); without it 2 tests error
python -m unittest test_jr1_campaign -v
python -m pytest -q jr1/test_evaluate.py jr1/test_head_logps.py jr1/sherlock/test_sherlock.py
python -m pytest -q test_analyze_jr1_final.py ../../07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/test_exp07.py
```

`jr1/test_train.py` builds a tiny random Qwen2 on CPU. It does not need the Sherlock environment or `JR1_STATE_ROOT` on shared storage. `jr1/test_evaluate.py` skips cases that need `math_verify` when that package is absent.

## Exp 05

```bash
cd experiments/05_pythia_scratch_joint_learning
PYTHONPATH=.:../03_qwen_joint_reasoning_retention/expt_v1 python -m pytest -q p05/test_p05.py
```

The packing test needs the pinned GPT-NeoX tokenizer in `$HF_HOME` and is skipped otherwise.

## Exp 08 to Exp 11 and the paper

Run these from the repository root. All are CPU only and read committed cell evidence. Use `python3 -m pytest`, not `python3 -m unittest`: the Exp 08 tests are pytest functions.

```bash
(cd experiments/08_qwen_confirmatory_order_replication_start_01Dec2026 && python3 -m pytest -q test_exp08.py)
python3 experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/verify_verdict.py
python3 experiments/10_lr_matched_controls_snap_start_13Dec2026/analyze_exp10.py   # rewrites analysis_output.json only when all 11 planned cells are present
python3 experiments/10_lr_matched_controls_snap_start_13Dec2026/analyze_exp10_secondary.py   # registered secondary endpoint (WikiText NLL) and compute accounting; writes secondary_output.json
(cd experiments/10_lr_matched_controls_snap_start_13Dec2026 && python3 -m pytest -q test_analyze_exp10.py)
(cd paper && python3 verify_paper_numbers.py)   # aborts on an input-hash mismatch; output matches paper/verify_paper_numbers_output.txt
(cd experiments/11_arxiv_sdr_release_readiness_start_20Dec2026 && python3 -m pytest -q test_audit_release.py && python3 audit_release.py)   # audits the committed HEAD from the git object database (--rev REV for another commit, --tree for files on disk); exit 0 clean, 1 credential shape found, 2 incomplete scan
cmp -s AGENTS.md CLAUDE.md && echo AGENTS==CLAUDE
```

Rebuild the paper in a scratch copy with `pdflatex main.tex` twice (TeX Live; `main.bbl` is committed, so no `bibtex` run is needed). Rebuild the technical report with `python3 ~/agents-config/skills/mega-tech-report/scripts/build_mega_report.py --latex-dir latex`.

## What these checks do not cover

Sherlock `sbatch` submission, the H100 or V100 calibration receipts, and the collected cell metrics are cluster evidence already recorded under each experiment. Re-running them is a new measured job and needs an explicit plan, a free experiment folder or the existing admitted array, and the cluster checkout described in `experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock/SUBMIT.md`.
