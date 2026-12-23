# Exp 12 light QA: triage of the reviewer's findings

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/light_qa/TRIAGE.md>

**Date:** 12-22-2026 (all times PST). **Tier:** light quality assurance (QA), **1 model, 1 stage**.
**Reviewer:** `claude-opus-5-5` at max effort, one pass through the mega-QA runner (run `20261223T064617Z-e61d0287`, 589 s, seat status `ok`). The runner's overall status reads INCOMPLETE only because the other three seats were not requested.
**Why not the opposite model family:** the user's model rule of 12-21-2026 allows only Sonnet 5.5, Opus 5.5 and Fable 5.2 or 5.1, so no Codex, Gemini, Grok or Cursor seat was used (PREREG Amendment 1, commit `511b43e`). A probe call listed only `claude-opus-5-5` in its `modelUsage`.
**Reviewed commit:** `2034b56` (results, analysis, paper v3.5). **Fix commit:** the commit that adds this file.
**Reviewer verdict:** `VERDICT: MERGE`. No Blocker, two Major findings, seven Minor findings. Fix, retest, stop: no second pass.

Files in this folder: `question.md` (the task as written), `seats.json` (the single seat), `prompt_as_sent.txt` (the full prompt, home path redacted), `report_claude_opus55.md` (the reviewer's report, verbatim), `run_summary.json` (the runner's summary, home path redacted).

## Findings and dispositions

| ID | Finding | Checked by the author | Disposition |
|---|---|---|---|
| Major 1 | The exposure caveat quoted 138 RL optimizer steps (Exp 03 sequential at learning rate 1e-6), but Exp 12's comparator is the Exp 10 `seq5e6` cells | Confirmed. Their receipts give 164, 162, 157, 159, 168, 167 RL steps (mean 162.8); 393 / 163 = 2.41, not 2.8 | **Fixed.** Paper Limitations ("Confounds") and abstract, `results.md` caveat 3 and the technical-report fragment now say 163 and 2.4 times. `paper/robustness_checks.py` prints the `seq5e6` step counts, and its output is regenerated (the old output is an exact subsequence of the new) |
| Major 2 | The paper's Methods still said two confirmatory contrasts and omitted Exp 12 | Confirmed (`main.tex` lines 40, 44, 116) | **Fixed.** Three confirmatory contrasts with Bonferroni 0.025 and 0.0167; "Exp 12: 6/6" in the denominator list; hardware sentence covers Exps 10 and 12; Limitations say "three" |
| Minor 1 | `experiments/README.md` header still said Exp 12 "is RUNNING" and "00–10 complete" | Confirmed | **Fixed** (Exp 12 COMPLETE with the headline numbers) |
| Minor 2 | `docs/agent-docs/overview.md` listed paper v3.4 and no Exp 12 row; the Exp 09 verdict record had no Exp 12 update | Confirmed | **Fixed.** Overview row and v3.5; dated update note in Exp 09 `results.md`; one-line forward pointer in Exp 10 `results.md`. Neither earlier verdict is edited |
| Minor 3 | The paper's ARC-Easy story ignored the same-hardware result and the sign instability of J-R1's ARC-Easy against base | Confirmed (72.33 on H200 vs. base 71.59; 70.54 on H100) | **Fixed.** The ARC-Easy gap is labelled cross-hardware (−2.94) versus same-hardware (−1.15 [−3.35, +1.05]); the sign instability and the drift +1.79 [−1.35, +4.93] are stated |
| Minor 4 | "Upward on H200" overstated a drift whose interval includes 0; the abstract said Exp 12 "removes that caveat" for Part A | Confirmed (p = 0.156) | **Fixed.** "+0.80 pp [−0.32, +1.91], not distinguishable from zero … no sign that hardware inflated" and "supplies a same-hardware replacement for the J-R1 contrast (Part A) but not for the Part B interval verdict". The abstract also states the minimum attainable p, the closest seed (+0.53 pp) and the 393 vs. 163 exposure |
| Minor 5 | `RUNS.md` said the 16-hour bound exits 3, other pages said the watcher "exited 4" | Confirmed. Watcher v1 exits 3 at the bound; the link-aware v2 (`watch2.sh`) exits 3 only with the link up and 4 when the bound passes with the link down. The link was down, so "exited 4" is correct | **Fixed** in `RUNS.md` (both versions' exit codes) |
| Minor 6 | Two thresholds were weakly tested: swapping the 90% t value for the 95% value, or moving the 2.0 pp drift threshold anywhere in about (1.0, 3.0), still passed | Confirmed by mutation | **Fixed.** Two tests added to `test_analyze_exp12.py` (35 pass now): one pins the 90% interval bounds and an upper 90% bound below 2.0 against a 95% bound above 2.0; one pins the 2.0 pp threshold on both sides (2.1 vs. 1.9). Mutation check: T95 replaced by T975, `DRIFT_PP` 1.0 and `DRIFT_PP` 3.0 each fail the new tests. `analyze_exp12.py` is unchanged, its output hash is unchanged (`8ed8ef4b…60d3`); this is a post-result test strengthening, disclosed here |
| Minor 7, attack 3 | J-R1's H200 spread is implausibly small (GSM8K SD 0.11 pp vs. 1.04 pp on H100); keep the checkpoints until checked item by item | Done on the host (read-only): `item_level_check.py`, output `item_level_check_output.txt` | **Answered in part.** The six cells' per-item outputs differ: 235–295 of 1,319 items disagree per seed pair (mean 21.1%) and 621 items are right in some but not all cells, so the cells are distinct evaluations of distinct models. Why the totals agree so closely (842–846 correct; SD 1.4 items against about 10.8 if items were independent draws) is **not identified**; stated as such in the paper and `results.md`. The 34 GB-per-cell checkpoints are still on the host: deleting them waits for Brando's go-ahead |

## Reviewer attacks (Task B) and mock review (Task C)

| Item | Reviewer's severity | Disposition |
|---|---|---|
| 1. Exposure confound (J-R1 takes 2.4 times the RL steps) | High | Disclosed in the abstract and Limitations with the correct comparator. Cannot be removed by Exp 12; an exposure-matched control would be a new experiment |
| 2. Fragile gate (p at its minimum, seed 1105 wins by 7 of 1,319 items, fails a three-way Bonferroni) | Medium | Already disclosed (minimum attainable p, +0.53 pp, leave-one-seed-out, power, Bonferroni); no change |
| 3. Seed spread | Medium | See Minor 7 |
| 4. Same stack is not concurrent (no sequential anchor re-run beside Exp 12) | Low–Medium | Already disclosed in Limitations ("about a week after … GPU 4"); a concurrent anchor would be a new run |
| 5. In-distribution measurement | Medium | Already disclosed ("Scale and regime"); the MATH-500 contrast (+2.27 [−0.36, +4.90]) is reported as not confirming transfer |
| 6. Multiplicity stated inconsistently | Low–Medium | Fixed with Major 2 |
| 7. "Equivalent within ±2 pp" at n = 6 | Low | Already disclosed ("does not transfer"); no change |
| 8. Follow-up chosen after a promising result | Low | Disclosed: rules frozen first, PREREG commit `206853f` at 15:12:58 PST, first cell started 15:15:03 PST |
| Task B: would it pass? | CONDITIONAL | Both conditions met: exposure qualifier beside the claim, seed spread disclosed as unexplained |
| Task C: Reviewer 2 | 4/10 at a top venue, fits TMLR or a workshop | No action. No submission is planned; the author block (B5) stays open |

## What the reviewer could not check, and what the author checked outside the snapshot

The reviewer listed as not checked: `CELL_DONE` file-time epochs, commits `206853f` / `7556ea4` / `befc55f`, watcher and chain logs, guard-test exits, `data_check.json` and host `stat` output. The author checked the `CELL_DONE` times against the preserved local file times and the watcher timeline against `watch.log` before the first push (see `results.md`, "Run integrity"). The chain and watcher logs stay uncommitted by design.
