# Experiment 19. When the ordering gap appears

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/19_ordering_gap_trajectory_start_30Dec2026/README.md>

**As of 12-30-2026.** This study asks whether staging beats interleaving on Grade School Math 8K only after the staged run enters reinforcement learning. It reuses stored 256-item learning-curve scores from Experiments 04 and 08. See the [plan](PREREG.md), [measurement contract](PROTOCOL.md) and [results](results.md).

## Reproduce

After the freeze, extract summaries on the authorized Sherlock runner, then analyze locally.

    python3 extract.py
    python3 analyze.py
    python3 verify_numbers.py
    python3 -m pytest -q test_exp19.py
