# Experiment 18 checkpoint (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/18_seed_item_uncertainty_start_30Dec2026/CKPT_exp18.md>

**As of 12-30-2026.** Complete. Codex (vals-codex) owns this run and the Wave 3 notification.

## Goal
Test whether joint gains of two points over staged replay remain plausible and whether ordering survives resampling seeds and questions.

## What ran
Plan 26b12df preceded extraction on the authorized Sherlock CPU runner (52838018772). Local NumPy 2.2.6 reproduced all five sets of 20,000 draws. No GPU allocation or paid calls.

## Results
[All five comparisons](results.md) use 42/42 cells. Staging gained 10.12 points [6.61, 13.34]. Aioli minus replay was −0.61 [−3.78, 2.40]. Both are 99% crossed intervals.

## Stuck / blocked
Nothing. This secondary check does not close the model-family question.

## Next steps
No rerun needed. Reproduction from this directory uses the command below.

    python3 verify_numbers.py --rerun

## Brando to-do
None for this analysis.
