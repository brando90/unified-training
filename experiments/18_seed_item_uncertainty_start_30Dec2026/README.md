# Experiment 18. Uncertainty over training seeds and math questions

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/18_seed_item_uncertainty_start_30Dec2026/README.md>

**As of 12-30-2026.** This analysis tests whether the data rule out a two-point joint-training advantage over staged replay while accounting for both training seeds and evaluation questions. It also checks the separate matched-order result. See the [plan](PREREG.md), [measurement contract](PROTOCOL.md) and [results](results.md).

## Reproduce from aggregates

Run from this folder with NumPy 2.2.6. The default verifier needs only the Python standard library.

    python3 verify_numbers.py
    python3 verify_numbers.py --rerun
    python3 -m pytest -q test_exp18.py

The five histograms in patterns.json count how often each six-seed difference pattern occurs. Each position in a key is a paired win (+), loss (-) or tie (0), in seed order 1101–1106. There are no item identifiers or predictions in the file. The RNG uses ascending numeric order of the patterns.

To audit the extraction on an authorized Sherlock runner, use the following commands. Output goes to a new scratch directory so that the published evidence remains intact.

    work=$(mktemp -d)
    python3 extract.py > "$work/read.sh"
    sherlockctl run "$work/read.sh" > "$work/patterns.json"
    cmp "$work/patterns.json" patterns.json

The extractor checks the original input hashes against the corrected Experiment 13 records. A missing file or mismatch stops the analysis.
