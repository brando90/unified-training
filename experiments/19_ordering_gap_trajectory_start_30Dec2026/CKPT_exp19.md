# Experiment 19 checkpoint (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/19_ordering_gap_trajectory_start_30Dec2026/CKPT_exp19.md>

**Created:** 12-30-2026 20:52 PST
**Last updated:** 12-30-2026 20:53 PST

## Goal
Test whether the staged-versus-interleaved GSM8K gap appears only after staged reinforcement learning, using stored 256-item learning-curve scores.

## What ran
The plan landed at `b7586e7` before extraction. Sherlock extraction used `/usr/bin/python3` because the cluster `python/3.12.1` module fails with `EOFError: marshal data too short`. Local analysis, verification and two unit tests passed. No GPU job was launched.

## Results
H19 joint SUPPORTED on 60/60 summaries. 25%: −8.27 [−10.80, −5.74], 0/6. 50%: −1.56 [−4.97, +1.85], 2/6. 75%: +11.07 [+8.01, +14.12], 6/6. 100% subset: +12.70 [+8.48, +16.91], 6/6. See [results](results.md).

## Stuck / blocked
Experiment 15 remains 7/26 with the Sherlock gpu queue at 100/100. This CPU analysis does not replace that harvest.

## Next steps
[p 10/10] Finish Experiment 15 staged cells before claiming cross-model transfer.

## Brando to-do
None.

## Log
- 12-30-2026 20:52 PST -- folder created; plan not yet committed.
- 12-30-2026 20:53 PST -- extraction, frozen tests and figure complete.
