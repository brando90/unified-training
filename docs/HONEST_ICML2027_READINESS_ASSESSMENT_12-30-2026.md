# Unified training submission assessment (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/docs/HONEST_ICML2027_READINESS_ASSESSMENT_12-30-2026.md>

**As of 12-30-2026.** Hold for the International Conference on Machine Learning (ICML) 2027. My assessment is **5/10 for ICML, award NO**. I would target Transactions on Machine Learning Research (TMLR) for the current scoped result. This judgment concerns the evidence, independent of paper polish. It is not an acceptance probability.

[Joint Training Shows No Clear GSM8K Advantage over Staged Replay on Qwen2.5-1.5B](../paper/main.pdf) addresses two different questions. The comparison of training methods is less decisive than the experiment on their ordering.

## What the evidence supports

In [Experiment 03](../experiments/03_qwen_joint_reasoning_retention/results.md), the strongest joint method, Aioli, scores 0.61 percentage points below the replay baseline on greedy Grade School Math 8K (GSM8K). The six-seed interval is [−2.77, 1.56]. With 20% pretraining replay in the staged baseline, the comparison leaves the sign unresolved.

[Experiment 18](../experiments/18_seed_item_uncertainty_start_30Dec2026/results.md) resamples six paired seeds and 1,319 questions together. All 42 original files passed the input checks. Of the four joint methods, only Aioli still allows a two-point gain over replay, with an interval of [−3.78, 2.40]. Every adjusted interval against replay includes zero. The two-point threshold was chosen for this secondary analysis after the original estimates were known. It does not establish equivalence.

Staging the same 1,279 scheduled microbatches instead of interleaving them improves GSM8K accuracy by 10.12 points [6.61, 13.34]. Both Experiment 18 intervals above are 99% bootstrap intervals with a Bonferroni allocation over five comparisons. These use the same outcomes as the original study. The six seed pairs limit the accuracy of the intervals. The original four nominal tests cannot meet the four-way cutoff of 0.0125 at six seeds.

[Experiment 14](../experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/results.md) narrows the result further. The ordering difference at the lower matched peak learning rate is +1.09 points [−5.65, 7.83] across three seeds. A second schedule at the higher rate gives +9.60 [5.31, 13.90]. The corresponding 95% paired intervals are descriptive.

[Experiment 19](../experiments/19_ordering_gap_trajectory_start_30Dec2026/results.md) re-analyzed 60 stored H100 learning-curve summaries on the 256-item GSM8K subset. The plan landed before extraction. At 25% of the schedule, staging trails interleaving by 8.27 points [−10.80, −5.74], 0/6 seeds. At 50% the contrast is −1.56 [−4.97, +1.85], 2/6. At 75%, staging leads by 11.07 [+8.01, +14.12], 6/6. Neither 25% nor 50% meets the prespecified positive-advantage rule; 75% does. These checkpoints do not establish equivalence or pinpoint onset relative to reinforcement learning’s 68.6% start. They do not replace the full-test +10.12 result, and they do not test another model.

## What would change the verdict

**[p 10/10] Finish Experiment 15.** [The current ledger](../experiments/15_second_family_and_scale_replication_start_25Dec2026/results.md) has 7/26 cells, no staged run and no estimable ordering comparisons. This is the single biggest experimental blocker for ICML. Report all six contrasts after all 26 cells finish. At 5e-6, require positive staging gains on all three seeds and a lower 95% bound above zero separately on both Qwen2.5-3B and Granite-3.3-2B before claiming transfer to both. Report the lower-rate and cross-rate controls even if they weaken the claim.

If both models pass, I would reconsider ICML for the ordering result. An inconclusive or reversed comparison would favor a model-specific paper. Neither outcome establishes general superiority over replay. That comparison remains limited to a short run on one model, and no test here measures training from scratch at reasoning scale. This scope and the unresolved mechanism rule out an award-level assessment.

## ICML statistical disclosure

**Does the paper rely on newly collected data for statistical analyses or hypothesis tests? Yes.** The work analyzes newly generated model responses on existing public questions and uses synthetic reinforcement learning rollouts. It does not collect new human labels or employ a language model judge. The primary studies have repository protocols frozen in stages. The seed-and-question analysis was planned after seeing the original aggregate results, then committed [before extraction](https://github.com/brando90/unified-training/commit/26b12dfa2b6c7e64a2662025ef49a1d5a1cc69e2). The learning-curve trajectory analysis reused stored scores and was committed [before extraction](https://github.com/brando90/unified-training/commit/b7586e7).

**Optional anonymous preregistration URL.** Leave blank. No anonymous public deposit predating data collection was verified. The identifying repository links are for internal provenance. See the [ICML guidance](https://blog.icml.cc/2026/12/28/introducing-protections-against-p-hacking-and-llm-based-p-hacking/) and [call for papers](https://icml.cc/Conferences/2027/CallForPapers). The author-only B5 items remain open in the preprint.
