# Experiment 18. How much benefit over replay remains plausible? (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/18_seed_item_uncertainty_start_30Dec2026/PREREG.md>

**As of 12-30-2026.** Freeze on main before extracting patterns or running this analysis. This is a prospective plan for a **secondary sensitivity analysis of existing predictions**. The arm means, seed intervals and Experiment 13 item-only analyses were known. No claim of blind confirmation, fresh test data or prior anonymous public registration. No amendment or outcome-based stopping.

## Question and inputs

Would the negative comparison with replay still allow a practically important gain for any tested joint method after accounting for both sampled seeds and questions? Does the positive matched-order result survive the same treatment?

Use the original H100 greedy test predictions from Qwen/Qwen2.5-1.5B, bfloat16, final checkpoints only. Run no new training, inference, parsing, tuning or exclusions. Read the stored boolean `correct` for 1,319 Grade School Math 8K (GSM8K) questions per cell, including failures and truncations exactly as originally scored. Use the original Hugging Face greedy decoder (no sampling, no temperature or top-p, 1,024 new tokens maximum, stop on end of sequence, `\nProblem:` or `\nSolve the problem.`). The exact plain-text prompt, with escapes expanded, is

```text
Solve the problem. Show your reasoning, then put the final numeric answer after ####.\n\nProblem: {question}\nAnswer:
```

The scorer compares the last number after the final `####`, or the last number if no delimiter exists, to the normalized numeric answer. The same question and seed are paired across both arms. The six training seeds are 1101 through 1106, in order. Use the Experiment 13 corrected M0 records at `f201e1d` for every file hash, item count and correct count. Require 42 distinct input cells, 55,398 predictions and the same unique question IDs and gold answers. Stop on any mismatch. No raw rows in Git.

## Five contrasts in fixed order

1. Experiment 03 fixed_joint minus replay.
2. Experiment 03 smooth_joint minus replay.
3. Experiment 03 jr1 minus replay.
4. Experiment 03 aioli minus replay.
5. Stage-sorted minus interleaved from Experiments 04 (1101–1103) and 08 (1104–1106).

The first four use the same work budget of 32 million forward-equivalent tokens and the same replay comparator with 20% pretraining replay during post-training. The fifth reorders the same scheduled microbatches. It cannot establish that replay beats a controller.

## Analysis and thresholds

For each question form the six paired differences of strict correctness in {-1, 0, 1}. Keep only a histogram of six-vectors in ascending lexicographic order. Multiply the mean over all 6 × 1,319 entries by 100 for percentage points (pp). Report the six seed differences, sample standard deviation, paired 95% Student t interval with 5 degrees of freedom and exact two-sided sign-flip p (all 64 signs, inclusive ties). Those are descriptive cross-checks only.

For each contrast separately, initialize NumPy 2.2.6 PCG64 with 20261230 plus the zero-based contrast index. Repeat 20,000 times. Draw six seed indices with replacement, then multinomial counts over the sorted patterns with 1,319 draws and probabilities equal to observed frequencies. Apply the same sampled item counts to every sampled seed and the same seed indices to every item. Take the paired mean in pp. Report the linear 0.005 and 0.995 quantiles. These two-sided 99% percentile intervals use Bonferroni allocation of 0.05 across all five contrasts (nominal simultaneous 95%). No further tests or subsets.

- The first four upper endpoints must **all** be strictly below +2 pp to exclude a gain of that size in this sensitivity analysis. Otherwise name every method whose interval still allows it. The 2 pp benchmark borrows Experiment 03's gain scale against base. Applying it to replay is a new practical benchmark, not the original decision rule or an equivalence test. Separate a possible gain from evidence of one (lower bound above zero).
- The fifth lower endpoint must exceed zero to call the ordering advantage robust in this analysis. Report every interval regardless of signs.
- Only six seeds are available. Crossed resampling can overstate interaction variance, and percentile coverage is approximate. This exercise addresses two sources of sampling variation conditional on these runs. It cannot address new tasks, schedules or model families.

## ICML 2027 form

**Yes for the paper.** The statistical analyses use newly generated model outputs, including sampled completions on public questions and synthetic training rollouts. This analysis reuses earlier outputs. It collects no human judgments and uses no language model judge. Distinguish earlier frozen plans from later diagnostics. Leave the optional anonymous public preregistration URL blank absent a verified pre-collection deposit. Identifying Git commits are internal provenance. See [the conference guidance](https://blog.icml.cc/2026/12/28/introducing-protections-against-p-hacking-and-llm-based-p-hacking/).
