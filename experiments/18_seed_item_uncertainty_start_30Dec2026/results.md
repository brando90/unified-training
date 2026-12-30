# Experiment 18. What the replay comparison rules out (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/18_seed_item_uncertainty_start_30Dec2026/results.md>

[Results and assessment on Google Docs (12-30-2026)](https://docs.google.com/document/d/1_-WwnjbwOwxdzKnc4LbVWBdavDkfL4Qq6X9RZNJ4UMc/edit)

**As of 12-30-2026.** The data still allow Aioli to improve on replay by two percentage points on Grade School Math 8K (GSM8K). All four joint methods have lower observed means. All four adjusted intervals include zero. The separate comparison of staging with interleaving remains positive.

## What changed

[Experiment 13](../13_continuous_metric_reeval_of_retained_checkpoints_start_21Dec2026/results.md) held the trained models fixed while resampling questions. The original paired intervals held the test questions fixed. This analysis resamples both, with the same questions across seeds and the same seeds across questions. It is a secondary sensitivity analysis of known results. The [plan](PREREG.md) was committed at [26b12df](https://github.com/brando90/unified-training/commit/26b12dfa2b6c7e64a2662025ef49a1d5a1cc69e2) before pattern extraction and the new calculation.

## All five comparisons

The outcome is greedy exact-match test accuracy in percentage points, left minus right. Each comparison uses six paired seeds and all 1,319 questions. SD is the sample standard deviation over seed differences. The 95% paired Student t intervals and two-sided exact sign-flip p-values (64 signs) are descriptive. The last column gives two-sided 99% percentile intervals from 20,000 crossed bootstrap draws per comparison. Bonferroni allocation across all five gives nominal 95% simultaneous coverage.

| Comparison | Mean | SD | Positive / tied / negative | Seed 95% interval | Exact p | Crossed 99% interval |
|---|---:|---:|---:|---:|---:|---:|
| fixed_joint − replay | -1.52 | 1.47 | 0 / 2 / 4 | [-3.06, +0.03] | 0.125 | [-4.35, +1.16] |
| smooth_joint − replay | -0.73 | 1.34 | 3 / 0 / 3 | [-2.14, +0.67] | 0.28125 | [-3.17, +1.76] |
| jr1 − replay | -2.14 | 1.24 | 0 / 0 / 6 | [-3.43, -0.84] | 0.03125 | [-4.57, +0.30] |
| aioli − replay | -0.61 | 2.06 | 2 / 0 / 4 | [-2.77, +1.56] | 0.625 | [-3.78, +2.40] |
| stage_sorted − interleaved | +10.12 | 2.51 | 6 / 0 / 0 | [+7.48, +12.76] | 0.03125 | [+6.61, +13.34] |

**Gain over replay.** Three of four upper endpoints fall below +2.00 points. Aioli reaches +2.40, so the all-method exclusion criterion fails. This is also compatible with a loss of 3.78 points. The threshold borrows Experiment 03's gain scale against base. Applying it to replay was specific to this analysis. These intervals establish neither equivalence nor superiority for Aioli. J-R1 trails replay on all six seeds, but its adjusted upper endpoint is +0.30.

**Ordering.** The adjusted lower endpoint is +6.61 points. This passes the separate positive-lower-bound criterion for staging at a peak learning rate of 5e-6. This result concerns a single schedule on Qwen2.5-1.5B. Changing the order changes when each objective receives updates under the shared learning-rate schedule.

**Limits.** Both the resampling unit and the confidence level change between interval columns. Do not attribute the entire difference in width to either change. With six training seeds, actual coverage may fall below or exceed nominal coverage. Resampling both dimensions can overstate interaction variance. Reusing old outcomes cannot establish independent replication or generality across models.

## Evidence and cost

- 42/42 original H100 bfloat16 greedy files passed SHA-256, unique-ID, gold and correct-count checks against the corrected Experiment 13 M0 records. That covers 55,398/55,398 stored outcomes, zero exclusions. The same six replay cells appear in four comparisons. There are 1,319 distinct questions.
- The first four contrasts use 30 Experiment 03 cells at 32 million forward-equivalent tokens per run. The last uses 12 Experiment 04/08 cells sharing 352 pretraining, 326 supervised, 200 preference and 401 reinforcement learning batches per cell. The original [work-matched exposures](../03_qwen_joint_reasoning_retention/results.md) and [order study](../08_qwen_confirmatory_order_replication_start_01Dec2026/results.md) are unchanged. New training, objective exposures and GPU hours were all zero. New spend was $0.00.
- Sherlock bridge run 52838018772 returned only [aggregate difference counts](patterns.json). [Results and per-seed values](analysis.json) reproduce from these counts. The [verifier](verify_numbers.py) checks the pins and manuscript rows. The paper verifier also compares all 30 paired differences with the original cell summaries.
