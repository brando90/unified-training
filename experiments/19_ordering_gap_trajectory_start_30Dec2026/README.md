# Experiment 19. When the ordering gap appears

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/19_ordering_gap_trajectory_start_30Dec2026/README.md>

**As of 12-30-2026.** This study asks whether staging beats interleaving on Grade School Math 8K only after the staged run enters reinforcement learning. It reuses stored 256-item learning-curve scores from Experiments 04 and 08. The frozen tests find that neither 25% nor 50% meets the prespecified positive-advantage rule; 75% does. These checkpoints do not establish equivalence or pinpoint onset relative to reinforcement learning’s 68.6% start. See the [plan](PREREG.md), [measurement contract](PROTOCOL.md) and [results](results.md).

This experiment tests the project goal by locating the ordering advantage inside the matched-microbatch schedule. It does not test transfer to another model.

## Reproduce

```bash
python3 analyze.py
python3 verify_numbers.py
python3 -m pytest -q test_exp19.py
python3 make_fig3.py
```
