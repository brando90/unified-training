# Exp 16: Causal Mechanism Isolation — Within-RL Learning Rate, KL Anchoring & Policy Entropy/KL Trajectory (start 12-25-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/16_rl_mechanism_lr_kl_entropy_start_25Dec2026/README.md>
**TLDR:** `9` Sherlock `H100_SXM5` cells (`n = 3` paired seeds `1101..1103`) subclassing frozen `jr1.train.Trainer` without mutating it, causally isolating: (1) high LR *only* inside the RL stage (`stage_sorted_rl_const_lr`), (2) KL-anchored late RL (`stage_sorted_rl_kl002`, `beta_KL = 0.02` vs `ckpt_000`), and (3) exact per-update KL-to-ref & rollout entropy trajectories (`stage_sorted_logged`).

**Project goal link:** Moves the Exp 13 NLL-reversal observation and Exp 07 learning-rate ablation from post-hoc/confounded to causally isolated mechanisms.

Files:
- [`PREREG.md`](PREREG.md) — frozen protocol, hypotheses (`H16-1`, `H16-2`), and decision rules.
- [`run_mech_exp16.py`](run_mech_exp16.py) — standalone `MechTrainer(Trainer)` subclass (zero edits to frozen `jr1/train.py`).
- [`test_exp16.py`](test_exp16.py) — CPU unit tests on `jr1.tiny`.
- [`cells16.sbatch`](cells16.sbatch) — 9-cell Sherlock `H100_SXM5` Slurm array.
