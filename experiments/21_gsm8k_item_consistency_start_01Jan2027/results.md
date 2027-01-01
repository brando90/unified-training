# Experiment 21. Same-question gains recur under staged training (01-01-2027)

**As of 01-01-2027.** Staging improved greedy exact-match accuracy on the Grade School Math 8K (GSM8K) test set by **10.12 percentage points** (95% paired seed interval **[7.48, 12.76]**). Of 1,319 questions, **370** improved in two or more of the six seeds. They contributed **939 of 801 net gains (117.23%)** because the other questions contributed **−138**. The share was **87.63%** under independent item permutation (95% reference band **[83.15%, 92.01%]**). Restricting to repeated gains with no losses still gives **808/801 net gains (100.87%)**. Only **9** questions improved in all six seeds, **1** declined in all six, and **208** reversed direction across seeds. The net of the two unanimous groups accounts for **48/801 (5.99%)** of the overall gain.

Across the six held-out folds, the other five seeds predicted the sign correctly in **1,141/1,476 (77.30%)** cases where both the prediction and outcome had a direction. The margin-preserving null averaged **61.00%** (95% reference **[57.62%, 64.37%]**). A rule using only the aggregate training-seed margins got **1,066/1,476 (72.22%)** on the same cases. The item rule made a directional call for **3,947/7,914 (49.87%)** entries and for **1,476/1,883 (78.39%)** entries with an actual change. The stored gain recurs on some of the same questions, with substantial variation across seeds and limited coverage when predicting all outcomes.

## All five contrasts

The population summarized here is the fixed panel of 1,319 test questions and six paired Qwen2.5-1.5B training seeds per contrast (7,914 signed differences). The first four contrasts share the replay comparator. Stage-sorted and interleaved training used identical scheduled microbatches at a peak learning rate of 5e-6. Each question's sign records whether the left method gains (+), ties (0) or loses (−) against the right. The input is the published [Experiment 18 aggregate](../18_seed_item_uncertainty_start_30Dec2026/patterns.json), pinned to [00de6a5](https://github.com/brando90/unified-training/tree/00de6a563d826b690e44d36595e2bc53557add38) and the published digest. See the [source result](../18_seed_item_uncertainty_start_30Dec2026/results.md) and [analysis protocol](PROTOCOL.md).

Accuracy differences and seed standard deviations (SD) are in percentage points. The 95% Student t intervals hold the questions fixed. Seed p-values use all 64 sign assignments, two-sided. The final column shows the six five-seed means after deleting one seed at a time.

| Contrast | Mean | Seed SD | Seed 95% interval | Seed p | Delete-one mean range |
|---|---:|---:|---:|---:|---:|
| Fixed joint − replay | -1.52 | 1.47 | [-3.06, +0.03] | 0.125 | [-1.82, -1.09] |
| Smooth joint − replay | -0.73 | 1.34 | [-2.14, +0.67] | 0.28125 | [-1.03, -0.33] |
| J-R1 − replay | -2.14 | 1.24 | [-3.43, -0.84] | 0.03125 | [-2.49, -1.82] |
| Aioli − replay | -0.61 | 2.06 | [-2.77, +1.56] | 0.625 | [-1.08, +0.14] |
| Stage-sorted − interleaved | +10.12 | 2.51 | [+7.48, +12.76] | 0.03125 | [+9.66, +10.99] |

### Gains and reversals on the same question

Each count uses 1,319 questions. A reversal is at least one gain and at least one loss on the same question. The repeated-gain share uses the signed net on questions with at least two gains, including any losses on those questions, divided by the full signed net. The four replay contrasts have negative overall nets. Their signed ratios quantify offsets against a deficit and can be large when the denominator is close to zero.

| Contrast | Wins in all six | Losses in all six | Reversals | Ties in all six | Repeated-gain questions | Repeated net / overall net (share) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed joint − replay | 5 | 9 | 164 | 621 | 198 | +469 / -120 (-390.83%) |
| Smooth joint − replay | 1 | 0 | 281 | 540 | 232 | +414 / -58 (-713.79%) |
| J-R1 − replay | 1 | 2 | 296 | 513 | 219 | +371 / -169 (-219.53%) |
| Aioli − replay | 6 | 9 | 190 | 623 | 224 | +514 / -48 (-1070.83%) |
| Stage-sorted − interleaved | 9 | 1 | 208 | 545 | 370 | +939 / +801 (117.23%) |

### Held-out seed prediction

For each omitted seed and question, sum the five other signs and predict the sign of the sum. When wins and losses balance, including when all five signs are zero, the prediction is a tie and abstains from calling a direction. Exact sign agreement includes correctly predicted ties. Direction agreement requires both signs to be nonzero. Each contrast has 7,914 predictions over the stored panel.

| Contrast | Exact sign agreement | Directional calls, all entries | Directional calls, actual changes | Direction correct, both nonzero | Global sign baseline, same cases |
|---|---:|---:|---:|---:|---:|
| Fixed joint − replay | 4,954/7,914 (62.60%) | 3,621/7,914 (45.75%) | 1,291/1,680 (76.85%) | 1,050/1,291 (81.33%) | 697/1,291 (53.99%) |
| Smooth joint − replay | 4,387/7,914 (55.43%) | 3,748/7,914 (47.36%) | 1,214/1,762 (68.90%) | 769/1,214 (63.34%) | 610/1,214 (50.25%) |
| J-R1 − replay | 4,336/7,914 (54.79%) | 3,933/7,914 (49.70%) | 1,342/1,859 (72.19%) | 872/1,342 (64.98%) | 725/1,342 (54.02%) |
| Aioli − replay | 5,038/7,914 (63.66%) | 3,585/7,914 (45.30%) | 1,377/1,752 (78.60%) | 1,084/1,377 (78.72%) | 679/1,377 (49.31%) |
| Stage-sorted − interleaved | 4,701/7,914 (59.40%) | 3,947/7,914 (49.87%) | 1,476/1,883 (78.39%) | 1,141/1,476 (77.30%) | 1,066/1,476 (72.22%) |

The staged comparison's pooled confusion table shows where ties and directional misses occur. The tie-only reference, included to interpret three-way agreement, would score **6,031/7,914 (76.21%)** with zero directional coverage. The item rule scores **59.40%** on that three-way scale while providing directional predictions.

| Predicted sign | Actual loss | Actual tie | Actual gain |
|---|---:|---:|---:|
| Loss | 217 | 679 | 142 |
| Tie / abstain | 131 | 3,560 | 276 |
| Gain | 193 | 1,792 | 924 |

## Independent item-permutation reference

Independently shuffle each seed column's signed differences across the 1,319 question positions. This preserves every seed's counts of gains, ties and losses and hence every seed's mean, while removing common question identity. Each cell gives the null mean, the central 95% empirical reference band in brackets, and the two-sided unadjusted p-value after the slash. All statistics were defined for all 4,999 draws per contrast. A p-value of 0.0004 is the Monte Carlo resolution floor for these tests.

| Contrast | Unanimous wins | Unanimous losses | Reversals | Repeated-gain share (%) |
|---|---:|---:|---:|---:|
| Fixed joint − replay | 0.001 [0, 0] / 0.0004 | 0.003 [0, 0] / 0.0004 | 287.40 [265, 310] / 0.0004 | -203.42 [-228.33, -180.00] / 0.0004 |
| Smooth joint − replay | 0.002 [0, 0] / 0.004 | 0.004 [0, 0] / 1 | 310.37 [288, 333] / 0.0152 | -492.38 [-543.10, -441.38] / 0.0004 |
| J-R1 − replay | 0.002 [0, 0] / 0.0036 | 0.006 [0, 0] / 0.0004 | 334.52 [311, 358] / 0.0012 | -160.70 [-178.11, -143.79] / 0.0004 |
| Aioli − replay | 0.001 [0, 0] / 0.0004 | 0.003 [0, 0] / 0.0004 | 308.08 [285, 331] / 0.0004 | -595.60 [-660.42, -533.33] / 0.0004 |
| Stage-sorted − interleaved | 0.031 [0, 1] / 0.0004 | 0.0002 [0, 0] / 0.0008 | 282.71 [262, 304] / 0.0004 | 87.63 [83.15, 92.01] / 0.0004 |

Prediction statistics in this table are percentages with the same denominators as above, recomputed on each permutation.

| Contrast | Exact sign agreement | Coverage, all entries | Coverage, actual changes | Correct direction, both nonzero |
|---|---:|---:|---:|---:|
| Fixed joint − replay | 39.01 [36.96, 41.03] / 0.0004 | 58.41 [56.66, 60.08] / 0.0004 | 58.43 [55.77, 60.95] / 0.0004 | 50.26 [45.64, 54.72] / 0.0004 |
| Smooth joint − replay | 38.01 [35.99, 40.02] / 0.0004 | 59.64 [57.92, 61.40] / 0.0004 | 59.60 [57.09, 62.09] / 0.0004 | 50.05 [45.66, 54.41] / 0.0004 |
| J-R1 − replay | 37.00 [34.95, 38.99] / 0.0004 | 61.10 [59.43, 62.80] / 0.0004 | 61.07 [58.58, 63.58] / 0.0004 | 50.47 [46.28, 54.66] / 0.0004 |
| Aioli − replay | 38.14 [36.16, 40.18] / 0.0004 | 59.47 [57.78, 61.13] / 0.0004 | 59.46 [56.91, 61.99] / 0.0004 | 49.97 [45.59, 54.28] / 0.0004 |
| Stage-sorted − interleaved | 36.86 [34.87, 38.83] / 0.0004 | 63.74 [62.22, 65.34] / 0.0004 | 63.68 [61.29, 66.01] / 0.0004 | 61.00 [57.62, 64.37] / 0.0004 |

The focal contrast has more unanimous wins and losses and fewer reversals than the shuffled reference. Its larger repeat-gain contribution exceeds a reference share that is already high under the seed margins. All four replay contrasts also have above-null conditional direction agreement, even though their average accuracy differences are negative.

## Sensitivity to single seeds

Dropping one seed leaves all 1,319 questions, recomputes unanimity among five seeds and uses four votes for each remaining held-out seed. These are minimum and maximum values over all six deletions, with no undefined cases. The table above gives the corresponding mean accuracy ranges. The machine-readable results contain each deletion, all original folds, confusion tables and exact counts.

| Contrast | Unanimous wins | Unanimous losses | Reversals | Repeated-gain share (%) | Exact agreement (%) | Coverage, all (%) | Coverage, actual changes (%) | Correct direction (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed joint − replay | [5, 8] | [11, 13] | [129, 137] | [-516.67, -305.83] | [64.37, 66.17] | [41.29, 42.70] | [72.61, 75.51] | [79.14, 82.28] |
| Smooth joint − replay | [1, 2] | [0, 3] | [218, 238] | [-1559.09, -495.59] | [57.50, 58.91] | [43.15, 45.03] | [66.04, 69.09] | [60.63, 63.99] |
| J-R1 − replay | [1, 2] | [2, 4] | [232, 247] | [-255.83, -184.76] | [55.68, 57.53] | [45.03, 46.35] | [66.52, 68.79] | [61.88, 64.75] |
| Aioli − replay | [6, 9] | [10, 14] | [150, 160] | [-1237.14, 4788.89] | [65.14, 66.07] | [41.77, 42.62] | [74.36, 76.84] | [77.09, 78.78] |
| Stage-sorted − interleaved | [12, 19] | [1, 4] | [163, 175] | [110.21, 116.01] | [60.03, 61.73] | [45.22, 46.66] | [71.88, 74.92] | [75.24, 78.14] |

For staging, every deletion keeps the mean positive, the repeated-gain share above 100%, and covered direction agreement above 75%. Aioli's mean changes sign when seed 1104 is dropped. Its repeat-gain ratio is particularly sensitive to its near-zero net.

The six original staged comparison folds below each use five voters and 1,319 outcomes. Each fold shows performance on its own omitted seed.

| Omitted seed | Directional calls, all entries | Directional calls, actual changes | Direction correct, both nonzero | Global sign baseline, same cases |
|---|---:|---:|---:|---:|
| 1101 | 658/1,319 (49.89%) | 241/301 (80.07%) | 189/241 (78.42%) | 179/241 (74.27%) |
| 1102 | 675/1,319 (51.18%) | 256/311 (82.32%) | 197/256 (76.95%) | 189/256 (73.83%) |
| 1103 | 661/1,319 (50.11%) | 247/313 (78.91%) | 189/247 (76.52%) | 178/247 (72.06%) |
| 1104 | 658/1,319 (49.89%) | 218/284 (76.76%) | 161/218 (73.85%) | 141/218 (64.68%) |
| 1105 | 640/1,319 (48.52%) | 250/332 (75.30%) | 204/250 (81.60%) | 182/250 (72.80%) |
| 1106 | 655/1,319 (49.66%) | 264/342 (77.19%) | 201/264 (76.14%) | 197/264 (74.62%) |

## Interpretation and limits

The permutation bands condition on the observed seed margins and assume exchangeable question positions under the reference. Common question difficulty or templates can induce dependence and contribute to the departures. The histograms contain no question clusters, absolute correctness for ties, linkage across contrasts, or unobserved seeds. The pattern counts are exact for the observed panel. The null bands and deletion ranges do not provide sampling confidence intervals for pattern rates in a broader population. The paired t intervals use six comparable seed pairs with questions fixed, and the sign-flip p-values rely on symmetry under their null. Prediction folds overlap in items and voting seeds. This retrospective result concerns the stored schedule comparison and cannot identify a causal item mechanism or establish performance on fresh seeds or questions.

The [aggregate output](analysis.json) reproduces from the pinned histogram with the commands in the [experiment README](README.md).
