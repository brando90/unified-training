# Exp 14 Results: Same-Hardware H100 Equal-LR Controls & Second Microbatch Schedule

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/results.md>
**Status:** RUNNING — **`5/16` cells complete** so far (`0` failed; Sherlock Slurm Array `57077523`, `-p gpu -C GPU_SKU:H100_SXM5`, `-t 02:30:00`, submitted 12-25-2026 after freezing [`PREREG.md`](PREREG.md) at `7b7b2d7` and QA-hardened [`AMENDMENT_01.md`](AMENDMENT_01.md) at `a642f76`).
**Last updated:** 12-27-2026 (`America/Los_Angeles`)

## Interim Completed Cells (`5/16` — incomplete denominator; NO final verdicts until `16/16`)

| Cell | GSM8K (%) | MATH-500 (%) | ARC-E (%) | MMLU (%) | WikiText NLL |
|---|---:|---:|---:|---:|---:|
| `interleaved_lr1e-6_s1101` | 64.52 | 37.60 | 74.92 | 60.92 | 2.1220 |
| `interleaved_lr1e-6_s1102` | 66.94 | 36.20 | 75.34 | 60.78 | 2.1220 |
| `interleaved_lr1e-6_s1103` | 64.44 | 38.20 | 75.42 | 60.93 | 2.1220 |
| `interleaved_lr1e-6_s1104` | 64.37 | 37.20 | 75.13 | 60.82 | 2.1220 |
| `interleaved_lr1e-6_s1105` | 66.03 | 39.40 | 75.25 | 60.87 | 2.1222 |

## Denominator & Live Tracking
- Prospective cells: `16` (`5` complete, `11` pending/running, `0` failed, `0` dropped).
  - Part A (`lr=1e-6`, `schedule_jr1_9001.jsonl`, `H100_SXM5`): `interleaved_lr1e-6_s{1101..1106}` (`6`, confirmatory `H14-A2`, `p_min=0.03125`), `stage_sorted_lr1e-6_s{1101..1103}` (`3`, descriptive `H14-A1`).
  - Part B (`lr=5e-6`, `schedule_smooth_joint_9002.jsonl`, `H100_SXM5`): `interleaved_sched2_s{1101..1103}` (`3`), `stage_sorted_sched2_s{1101..1103}` (`3`).
  - Part C (temporal/stack drift anchor, `lr=5e-6`, `schedule_jr1_9001.jsonl`, `H100_SXM5`): `anchor_stage_sorted_s1101` (`1`).
- Results table will be populated by [`analyze_exp14.py`](analyze_exp14.py) once all `16/16` `CELL_DONE` markers land on Sherlock.
