# Exp 14 Results: Same-Hardware H100 Equal-LR Controls & Second Microbatch Schedule

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/results.md>
**Status:** RUNNING — `0/12` cells complete so far (Sherlock Slurm Array `57067819`, `-p gpu -C GPU_SKU:H100_SXM5`, submitted 12-25-2026 after freezing [`PREREG.md`](PREREG.md) at commit `7b7b2d7`).
**Last updated:** 12-25-2026 (`America/Los_Angeles`)

## Denominator & Live Tracking
- Prospective cells: `12` (`0` complete, `12` pending/running, `0` failed, `0` dropped).
  - Part A (`lr=1e-6`, `schedule_jr1_9001.jsonl`, `H100_SXM5`): `interleaved_lr1e-6_s{1101..1103}` (`3`), `stage_sorted_lr1e-6_s{1101..1103}` (`3`).
  - Part B (`lr=5e-6`, `schedule_smooth_joint_9002.jsonl`, `H100_SXM5`): `interleaved_sched2_s{1101..1103}` (`3`), `stage_sorted_sched2_s{1101..1103}` (`3`).
- Results table will be populated by [`analyze_exp14.py`](analyze_exp14.py) once all `12/12` `CELL_DONE` markers land on Sherlock.
