# Exp 17: MATH-500 Drop-Mechanism Audit (`43/43` Retained Cells, Zero GPU-Hours)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/README.md>

Deterministic CPU-only audit of all `43` retained `items_math500.jsonl` files on Sherlock (`37` Exp 03 cells + `6` Exp 04 cells) to decompose why MATH-500 drops `6.27–9.23 pp` below base across Exp 03 arms and why `stage_sorted` recovers most of the drop in Exp 04.

## Files
- [`PREREG.md`](PREREG.md): frozen diagnostic hypotheses (`H17-1`–`H17-4`).
- [`analyze_math500_drop.py`](analyze_math500_drop.py): deterministic analyzer (runs on Sherlock scratch, writes aggregate-only JSON with SHA-256 manifest).
- [`test_exp17.py`](test_exp17.py): CPU unit tests.
- [`analysis_exp17.json`](analysis_exp17.json): aggregate output (zero raw completions).
- [`results.md`](results.md): verified summary and hypothesis verdicts.
