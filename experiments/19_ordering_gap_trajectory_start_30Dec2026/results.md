# Experiment 19. When the ordering gap appears

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/19_ordering_gap_trajectory_start_30Dec2026/results.md>
[Results and assessment on Google Docs (12-30-2026)](https://docs.google.com/document/d/1_-WwnjbwOwxdzKnc4LbVWBdavDkfL4Qq6X9RZNJ4UMc/edit)

**As of 12-30-2026.** Complete secondary analysis of stored scores. The [plan](PREREG.md) landed at [`b7586e7`](https://github.com/brando90/unified-training/commit/b7586e7) before extraction. All 60 stored H100 learning-curve summaries passed the input checks. No new training or inference ran. Cost `$0.00`. GPU hours `0`.

## Verdict

**H19 joint SUPPORTED.** Sanity at 0% passed: every paired difference is exactly 0. H19-1 is supported because neither the 25% nor the 50% contrast meets the replication rule. H19-2 is supported because the 75% contrast has 6/6 positive differences and a lower 95% bound above zero.

These scores use the sealed 256-item Grade School Math 8K (GSM8K) learning-curve subset, not the 1,319-item test. They do not replace the full-test Experiment 08 contrast of +10.12 percentage points [7.48, 12.76]. Experiment 04 already published three-seed learning-curve means on this subset. Experiment 08 already published the six-seed learning-curve area. This analysis tests the six-seed paired trajectory at each fraction.

## Contrasts

Staged minus interleaved GSM8K accuracy in percentage points. Intervals are paired 95% Student t intervals with 5 degrees of freedom. Sign-flip p-values are exact and two-sided over 64 signs. With six seeds the smallest attainable two-sided p is 0.03125, so the tests cannot pass a Holm cutoff of 0.0125. Holm-adjusted p-values are reported beside the unadjusted values. Decision rules use seed signs and the paired interval.

| Fraction | Staged phase | Mean | SD | 95% t interval | Positive seeds | Sign-flip p | Holm p | Replication rule |
|---|---|---:|---:|---|---:|---:|---:|---|
| 0% | shared base | 0.00 | 0.00 | [0.00, 0.00] | 0/6 | 1.00000 | n/a | sanity |
| 25% | staged pretraining | −8.27 | 2.41 | [−10.80, −5.74] | 0/6 | 0.03125 | 0.125 | not met |
| 50% | staged supervised fine-tuning | −1.56 | 3.25 | [−4.97, +1.85] | 2/6 | 0.31250 | 0.3125 | not met |
| 75% | staged reinforcement learning | +11.07 | 2.91 | [+8.01, +14.12] | 6/6 | 0.03125 | 0.125 | met |
| 100% | finished schedule | +12.70 | 4.01 | [+8.48, +16.91] | 6/6 | 0.03125 | 0.125 | met (subset check) |

Paired seed differences, seeds 1101–1106:

- 25%: −7.42, −9.38, −6.25, −11.33, −10.16, −5.08
- 50%: −1.95, −2.34, −3.91, +3.52, −5.47, +0.78
- 75%: +13.67, +9.77, +6.25, +10.16, +13.28, +13.28
- 100%: +12.50, +14.06, +11.72, +7.42, +10.94, +19.53

## Arm means on the 256-item subset

Six-seed means of GSM8K accuracy (%). Sample standard deviations in parentheses.

| Fraction | Interleaved | Staged |
|---|---:|---:|
| 0% | 62.11 (0.00) | 62.11 (0.00) |
| 25% | 57.55 (1.04) | 49.28 (1.86) |
| 50% | 59.51 (3.01) | 57.94 (1.35) |
| 75% | 61.46 (1.94) | 72.53 (2.12) |
| 100% | 64.06 (2.74) | 76.76 (1.62) |

At 25% of the schedule, the paired gap is negative. At 50% the paired interval includes zero, so the sign is unresolved. The 75% checkpoint meets the replication rule. These checkpoints do not establish equivalence or pinpoint onset relative to reinforcement learning’s start at 878/1,279 = 68.6% of the schedule.

## Input checks

- 12 trained cells × 5 fractions = 60 summaries, each with `lc_gsm8k.n = 256`.
- Device on every summary: `NVIDIA H100 80GB HBM3 (cuda:0)`.
- Seeds 1101–1103 from Experiment 04; seeds 1104–1106 from Experiment 08.
- [`lc_summaries.json`](lc_summaries.json) SHA-256 `d47ac91c9b8838f23452ed5a39bb65eedad4d7447bf64ef5e50d70f1557a95f3`.
- [`analysis.json`](analysis.json) SHA-256 `be3d4682bebc95906bc8ef1d7ac505f67c6b8a9a2eef1412ad8a71211b640cab`.
- [`PREREG.md`](PREREG.md) SHA-256 `a90bf41c9dc0e078e7b8974c1d4c50401c317f76fd6be72c4ec6487a5524ad61`.

## Limits

The 256-item subset is noisier than the full test. The 100% subset gap of +12.70 is larger than the full-test +10.12 and is a check, not a replacement. The analysis does not identify a causal mechanism beyond the scheduled phase. Experiment 15 remains the cross-model blocker at 7/26 cells.

## Reproduce

```bash
python3 analyze.py
python3 verify_numbers.py
python3 -m pytest -q test_exp19.py
python3 make_fig3.py
```

**TLDR-end:** [unified-training: Exp 19] H19 joint supported on 60/60 stored scores; 25% and 50% miss the positive-advantage rule, 75% meets it.
