# Exp 17 PREREG: Zero-GPU-Hour Mechanistic Audit of the MATH-500 Drop Below Base (frozen 12-26-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/PREREG.md>
**Status:** FROZEN before running `analyze_math500_drop.py` on Sherlock scratch.
**Date:** 12-26-2026 (`America/Los_Angeles`).

## 1. Scientific Question
Across all six Exp 03 trained arms (`Qwen2.5-1.5B`, $W = 3.2\times 10^7$), MATH-500 drops `6.27–9.23 pp` below untouched base (`45.20%` -> `35.97–38.93%` under `math-verify`, and `8.20–16.03 pp` under Hendrycks `is_equiv`), while Exp 04 `stage_sorted` recovers almost to base (`43.60%` vs `interleaved` `36.07%`). Both Stage 1 and Stage 2 `agy` Mid QA flagged this unexplained MATH-500 drop as a major Area Chair objection.

Exp 17 audits all **`43/43`** retained `items_math500.jsonl` files on Sherlock (`37` Exp 03 cells including `base/eval/full_000`, plus `6` Exp 04 cells; `500` items each = `21,500` completions, `0` GPU-hours) without copying raw per-item dumps into Git.

## 2. Pre-Registered Diagnostic Hypotheses
- **H17-1 (GSM8K `####`-format bleed-through):** Training SFT/RL on GSM8K (`####` answer format) causes trained models to emit `####` instead of `\boxed{}` on MATH-500. Quantified by `has_boxed_rate`, `has_hash4_rate`, and `hash4_without_boxed_rate` vs `base`.
  - **Format-bleed supported:** `hash4_without_boxed_rate` rises by `>= +5.0 pp` over `base` in `>= 5/6` Exp 03 arms AND lenient `####`-fallback rescoring (`math-verify` on the post-`####` answer) recovers `>= 3.0 pp` (`>= 40%` of the drop).
- **H17-2 (Truncation / verbosity collapse):** Trained models truncate (`truncated == True` at `2,048` tokens) more often than `base`, driving losses on `base ✓ -> trained ✗` items.
- **H17-3 (Genuine reasoning / WikiText-103 shift):** Even among non-truncated items with valid `\boxed{}` answers, `base ✓ -> trained ✗` exceeds `base ✗ -> trained ✓`, and lenient `####` fallback leaves a residual drop `>= 3.0 pp` below `base`.
- **H17-4 (`stage_sorted` vs `interleaved` recovery in Exp 04):** Quantify how much of Exp 04's `+7.53 pp` (`43.60%` vs `36.07%`) MATH-500 recovery comes from restoring `\boxed{}` formatting / reducing `####` bleed-through vs reducing truncation vs genuine non-truncated `\boxed{}` accuracy.

## 3. Denominator & Reproducibility
- Complete denominator: `43/43` retained `items_math500.jsonl` files (`500` items each, `0` dropped).
- Output `analysis_exp17.json` stores only aggregate metrics, paired contrasts, error-taxonomy counts, subject summaries, and SHA-256 hashes of all `43` input files (zero raw completion text).
