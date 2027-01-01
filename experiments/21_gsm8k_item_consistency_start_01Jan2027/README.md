# Experiment 21. Do the same GSM8K questions benefit from staging? (01-01-2027)

**As of 01-01-2027.** This is a retrospective analysis of the Grade School Math 8K (GSM8K) test set. It reads only the aggregate paired-difference histograms already committed by [Experiment 18](../18_seed_item_uncertainty_start_30Dec2026/results.md).

- [Analysis protocol](PROTOCOL.md)
- [Results and interpretation](results.md)
- [Machine-readable results](analysis.json)

From the repository root, run the synthetic tests and compare regenerated output byte for byte using Python 3.11 and Git. The program reads the pinned Git blob locally, including in a sparse checkout. It prints only aggregate output.

```sh
python3 -B experiments/21_gsm8k_item_consistency_start_01Jan2027/analyze.py | cmp - experiments/21_gsm8k_item_consistency_start_01Jan2027/analysis.json
python3 -B -m unittest discover -s experiments/21_gsm8k_item_consistency_start_01Jan2027 -p 'test_*.py' -v
```

This folder stays in the active index as a runnable companion to the Experiment 18 aggregate. The tests use synthetic sign patterns.
