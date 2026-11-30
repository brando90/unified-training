# Build and dev — unified-training

Checks are CPU unit tests with synthetic fixtures. They do not launch Sherlock jobs and they do not download model weights except where a test already skips when a local tokenizer is missing.

Run a check from the directory its module imports expect.

## Pilot harness (`experiments/00_program`)

Imports are bare (`from training import ...`), so the working directory is the harness folder:

```bash
cd experiments/00_program
python -m unittest test_training test_aioli test_calibration test_controller test_integrity test_supervisor -v
```

## Exp 03 trainer

Commands are the ones recorded in each test file. Run them from `experiments/03_qwen_joint_reasoning_retention/expt_v1`:

```bash
cd experiments/03_qwen_joint_reasoning_retention/expt_v1
python -m unittest jr1.test_train jr1.test_data -v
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

## What these checks do not cover

Sherlock `sbatch` submission, the H100 or V100 calibration receipts, and the collected cell metrics are cluster evidence already recorded under each experiment. Re-running them is a new measured job and needs an explicit plan, a free experiment folder or the existing admitted array, and the cluster checkout described in `experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock/SUBMIT.md`.
