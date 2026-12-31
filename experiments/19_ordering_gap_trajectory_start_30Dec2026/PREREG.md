# Experiment 19. When the ordering gap appears (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/19_ordering_gap_trajectory_start_30Dec2026/PREREG.md>

**As of 12-30-2026.** Freeze on main before extracting any learning-curve accuracy or running the tests below. This is a prospective plan for a **secondary analysis of existing predictions**. Experiment 04 already published three-seed learning-curve means on this 256-item subset. Experiment 08 already published the six-seed learning-curve area. The six-seed paired trajectory at each fraction has not been tested. No claim of blind confirmation, fresh test data or prior anonymous public registration. No amendment or outcome-based stopping.

## Question and inputs

Does the Grade School Math 8K (GSM8K) advantage of staging over interleaving appear only after the staged run enters reinforcement learning, or is it already present during pretraining and supervised fine-tuning?

Use the original Sherlock H100 learning-curve evaluations of Qwen/Qwen2.5-1.5B, bfloat16, at 0%, 25%, 50%, 75% and 100% of the 1,279 scheduled microbatches. Run no new training or inference. Read the stored `lc_gsm8k` accuracy and, if present, the stored boolean `correct` for the sealed 256-item GSM8K learning-curve subset. Keep failures and truncations as originally scored. The original Hugging Face greedy decoder used no sampling, a 1,024-token cap, and stops on end of sequence, `\nProblem:` or `\nSolve the problem.`. The exact plain-text prompt, with escapes expanded, is

```text
Solve the problem. Show your reasoning, then put the final numeric answer after ####.\n\nProblem: {question}\nAnswer:
```

The scorer compares the last number after the final `####`, or the last number if no delimiter exists, to the normalized numeric answer. Pair the same seed and the same 256 questions across orders. Seeds are 1101–1103 from Experiment 04 and 1104–1106 from Experiment 08. Require 12 distinct trained cells, five fractions each, plus the shared 0% base. Stop on a missing file, a wrong denominator, or a 0% disagreement across orders.

The frozen schedule contains 352 pretraining, 326 supervised, 200 preference and 401 reinforcement-learning microbatches. Staging therefore spends the first 352 actions on pretraining, the next 326 on supervised fine-tuning, the next 200 on preference optimization, and the last 401 on reinforcement learning. Reinforcement learning begins at action 878/1,279 = 68.6%. The 25% checkpoint is still inside staged pretraining. The 50% checkpoint is inside staged supervised fine-tuning. The 75% checkpoint is inside staged reinforcement learning. Interleaving mixes all four objectives throughout.

## Contrasts in fixed order

At each fraction, compute staged minus interleaved GSM8K accuracy in percentage points.

1. 0% (sanity; expected difference 0).
2. 25%.
3. 50%.
4. 75%.
5. 100%.

The 100% learning-curve score is a subset check. It does not replace the full 1,319-item Experiment 08 contrast.

## Analysis and thresholds

For each fraction, report the six paired seed differences, the mean, the sample standard deviation, the paired 95% Student t interval with 5 degrees of freedom, and the exact two-sided sign-flip p over all 64 signs. With six seeds the smallest attainable two-sided sign-flip p is 0.03125, which cannot pass a Holm cutoff of 0.0125. Sign-flip p-values are therefore descriptive. Decision rules use seed signs and the paired interval, matching Experiments 15 and 18.

Holm correction is still applied, in the fixed fraction order 25%, 50%, 75%, 100%, and reported beside the unadjusted p. No other tests, subsets or thresholds may be added after extraction.

- **H19-1 (gap absent before reinforcement learning).** Supported only if **neither** the 25% nor the 50% contrast meets the replication rule of all six differences positive and a lower 95% bound above zero.
- **H19-2 (gap present during staged reinforcement learning).** Supported only if the 75% contrast has all six differences positive and a lower 95% bound above zero.
- **H19 joint.** Supported only if H19-1 and H19-2 are both supported. Otherwise report the observed pattern without rewriting the rules.
- **Sanity.** If any 0% paired difference is not exactly zero, stop and report the mismatch. Do not repair scores.

These learning-curve scores use 256 questions, not the 1,319-item test. They cannot replace the full-test ordering result. The published Experiment 04 three-seed trajectory already suggested a late jump; this analysis asks whether that pattern holds on the three fresh seeds and the pooled six.

## Work and cost

CPU extraction of existing summaries only. Zero new GPU hours, zero new model calls, `$0.00` spend. Experiment 15 remains the cross-model blocker and is not part of this analysis.

## ICML 2027 form

**Does the paper rely on newly collected data for statistical analyses or hypothesis tests?** Yes for the broader paper, which generated model responses on public questions. This experiment re-analyzes stored learning-curve scores and does not collect new responses, human labels or model-judge ratings.

**Optional anonymous preregistration URL.** Leave blank. No anonymous public deposit predating data collection was verified.
