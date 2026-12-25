# Exp 14: Same-Hardware H100 Equal-LR Controls & Second Microbatch Schedule (start 12-25-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/README.md>
**TLDR:** 12 Sherlock `H100_SXM5` cells closing two ICML 2027 reviewer blockers: (A) same-hardware equal-LR (`1e-6`) comparison of `stage_sorted` vs `interleaved` (replacing Exp 10 Part B's cross-hardware comparison) and (B) a genuinely distinct second microbatch schedule (`schedule_smooth_joint_9002.jsonl`, `1,279` actions).

**Project goal link:** This experiment tests whether the staged-versus-interleaved reasoning advantage holds at equal learning rate (`1e-6`) on identical `H100_SXM5` hardware and generalizes beyond `schedule_jr1_9001.jsonl` to a second microbatch schedule realization.

Files:
- [`PREREG.md`](PREREG.md) — frozen protocol, hypotheses, and decision rules.
- [`build_schedules_exp14.py`](build_schedules_exp14.py) — pins `schedule_jr1_9001.jsonl` and deterministically constructs `schedule_smooth_joint_9002.jsonl`.
- [`configs/exp14_lr1e-6.json`](configs/exp14_lr1e-6.json), [`configs/exp14_lr5e-6.json`](configs/exp14_lr5e-6.json) — frozen training configs.
- [`cells14.sbatch`](cells14.sbatch) — 12-cell Sherlock `H100_SXM5` Slurm array.
- [`analyze_exp14.py`](analyze_exp14.py), [`test_exp14.py`](test_exp14.py) — analysis and CPU unit tests.
