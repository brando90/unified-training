# Exp 13 AMENDMENT 01 — cached-output scoring correction (12-23-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/13_continuous_metric_reeval_of_retained_checkpoints_start_21Dec2026/AMENDMENT_01.md>

**TLDR:** A post-outcome code audit found that the original evaluator credited truncated sampled completions as correct, contrary to the frozen protocol. The original analysis is preserved and independently reproduced, but its sampled metrics and dependent verdicts are not protocol-compliant. This amendment defines a CPU-only rescore of cached outputs; it adds no metric, threshold, contrast, or new inference.

**Status:** correction prepared and unit-tested; full cached-output rescore has not yet run. **As of:** 12-23-2026 10:54 PST. **Author:** Mistral Vibe, after the original outcomes were recorded.

## 1. Frozen record preserved

`PREREG.md`, `eval_exp13.py`, `exp13_metrics.py`, `test_exp13.py`, `cells13.sbatch`, and the original `analyze_exp13.py` are unchanged. Their SHA-256 hashes still match the frozen pins. The original aggregate metrics, environment files, completion markers, current analysis, stale 09:31 analysis, and Slurm accounting receipt are preserved under `collected/original/` and `qa/original/`.

The original analysis is numerically reproducible: `verify_exp13.py` independently recomputed all 53 cell records, 14 contrasts, intervals, exact sign-flip values, relations, verdicts, and the C1 item bootstrap with 10,000 draws. That verification establishes what the original code computed, not that the original code implemented the frozen protocol.

## 2. Confirmed deviations and their disposition

| Finding | Evidence | Disposition in this amendment |
|---|---|---|
| Truncated samples were scored as correct and allowed to vote | Executed counterexample; 1,418 truncated sampled completions across the 52 full cells, including 681 in `exp03_base` | Set strict and lenient correctness to false and the strict prediction to `None` for every truncated sample; recompute mean pass rate, pass@8, majority@8, and lenient sampled metrics from cached rounds |
| M4 lenient omitted the frozen strict-or term | Executed counterexample: `The answer is 42. Ignore 41` | Recompute M4 lenient as strict OR last-number OR math-verify; keep the result descriptive because generation also used an extra stop |
| M4 generation used an additional stop | `eval_exp13.py` includes `"\nQ:"` beyond the frozen stop | Disclose as `DEVIATION_DISCLOSED_NOT_FROZEN_COMPLIANT`; cached rescoring cannot undo generation, and no new GPU inference is authorized by this amendment |
| Original M0 checked only aggregate correct counts | Original `rescore_matches` compares counts, while the run log said outputs were re-scored identically | Independently re-score every stored item and compare item labels, cached arrays, M0 counts, and all M3 aggregates; report count parity and item parity separately |
| Missing or ragged inputs could crash or be silently accepted | Executed ragged-round and zero-extractable counterexamples | Validate manifest tags, 1,319 rows per round, eight rectangular rounds, item ids and array lengths, finite required values, and extractable denominators; fail before publishing output |
| Analysis output could be stale or partial | The 09:31 file predated two cells; original writes were direct | Write corrected cells to a temporary directory and atomically rename; write analysis through a temporary file and refuse to overwrite existing evidence |
| C1a and C1b were added after freezing | Original analyzer contains 14 contrasts; the frozen protocol defines 12 | Report 12 frozen contrasts plus C1a/C1b explicitly as exploratory |
| Operational deviations were not all centralized | All 53 cells were submitted together; base regeneration exceeded phase 1; resubmission changed Slurm options; a duplicate array ran; M4 writes no `DONE`; per-SKU reporting was absent | Preserve the deviations in `results.md` and the run log; produce per-SKU tables and complete attempt accounting; do not rewrite history |
| Cached rounds lack per-round hardware provenance | Resumed and duplicate writers share one cell-level environment | Record per-round GPU as unavailable; do not infer clean SKU attribution. The duplicate `exp03_smooth_joint_s1102` aggregate numbers are identical between stale and current analyses, but only its GPU label changes |
| One environment receipt disagrees with its metrics | `exp03_smooth_joint_s1106` records V100-SXM2 in `env.json` and V100-PCIE in `metrics.env` | Preserve both and flag the mismatch; do not choose one silently |

The actual scorer packages were verified on Sherlock on 12-23-2026: `math-verify 0.9.0` and `latex2sympy2_extended 1.11.0`. Thus the original cells did not silently run without math-verify; the original environment records nevertheless stored only a Boolean, so the rescorer records exact package versions.

## 3. Correction procedure

1. Use only the existing cached sample rounds, stored greedy items, `items_exp13.json.gz`, M4 items, GSM8K test rows, and the existing Sherlock Python environment. Run on CPU; do not load a model or call a GPU.
2. Require the frozen evaluator, metric, dataset, model, sampling, framework, and scorer hashes and versions. Validate every input before atomically publishing a separate corrected directory.
3. Recompute M2 from cached samples with truncations wrong and excluded from majority votes. Recompute M0 item parity and M3 stored truncation counts from stored greedy items. Recompute M4 strict-or leniency while retaining its generation-deviation label.
4. Run the original analyzer only against the separate corrected directory, producing a new analysis file. Keep C1a/C1b exploratory and generate per-SKU sensitivity tables from existing metrics.
5. Require independent verification of every corrected cell and contrast, the C1 item bootstrap, input hashes, and complete denominators before replacing the live bottom line. Original evidence remains available for comparison.

The new code is `rescore_exp13.py` (version 1.0.0) with `test_rescore_exp13.py`; `verify_exp13.py` and `test_verify_exp13.py` provide independent checks. Final code hashes will be recorded in `SHA256SUMS.txt` after review. Any new inference, metric, threshold, contrast, or replacement of the frozen evaluator requires a separate author-approved amendment.

## 4. Acceptance gates

- **Current deterministic evidence:** 21 Exp 13 tests pass; the preserved original aggregate passes independent verification, including its item bootstrap.
- **Required before corrected results are called verified:** full cached-output rescore completes; all 53 manifest cells are accounted for; all 52 full cells have eight rectangular 1,319-row rounds; all input and output hashes match; item-level parity and M3 recomputation pass; corrected verification passes with no critical or major finding unresolved.
- **Reporting:** retain all 40 failed and 2 timed-out first-array tasks, all 42 resubmitted tasks, and the duplicate array's 1 completed and 2 cancelled tasks. Report 50.9967 GPU wall-hours across all attempts and 37.9152 Python wall-hours for the 52 full cells by GPU model, with M4 wall time missing. Do not equate mixed GPUs with the frozen 24 H100-hour budget.
- **Review:** one light-QA pass by Antigravity Gemini 4 Carbon at high effort (1 model, 1 stage), followed by deterministic verification of any fixes. No additional review round is authorized by this amendment.

## 5. Decisions reserved for Brando

Whether to rerun M4 generation under the exact frozen stop rule; whether and how the title, abstract, and conclusion should change after corrected results; whether to submit or publish anything; whether to delete retained checkpoints; and final author list, advisor sign-off, release tag, and identifier scrub. This amendment authorizes none of those outward or destructive actions.
