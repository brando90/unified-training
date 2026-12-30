# Unified training Light QA (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/paper/qa/stanford_claude_light_12-30-2026.md>

**As of 12-30-2026.** Stanford Claude Opus 5.5 returned **PASS_WITH_FIXES** for the scope reviewed. Codex built the changes. Light QA used 1 model, 1 stage. The reviewer reached its turn limit during the inspection and returned its verdict in the same resumed session with further tools disabled. There was no second review.

## Review scope

The reviewer examined the changes from f201e1d through ce28f13 for Experiments 15 and 18 and the manuscript. It reproduced the bootstrap output, checked the original paired differences, verified the six comparisons and admission mapping, and ran the 45 tests for these two experiments. The seven completed cells support no ordering contrast. The reviewer corroborated the measured allocation hours for Experiments 14, 15 and 16.

The reviewer did not inspect the ranked README or dated readiness assessment, the whole technical report or the live cluster. Codex checked the README and assessment against the source records, including the seed counts, intervals, nominal tests and transfer criterion. The 5/10 ICML judgment and proposed venue are the writer’s assessment. Codex verified the queue and the seven outcomes directly on Sherlock.

## Findings and resolution

- **Medium.** The introduction overstated the evidence for a causal mechanism. It now describes probes of possible mechanisms and includes the secondary analysis. The abstract now reports both Aioli intervals and the adjusted ordering interval. The abstract, keywords and impact statement no longer presume that every joint schedule is ineffective.
- **Uncertainty.** The paper and Experiment 18 explain that actual coverage may differ from the nominal level in either direction. We kept all frozen tests, thresholds and draws. We excluded the reviewer’s illustrative arithmetic from the analysis.
- **Hardware and launch evidence.** The Experiment 15 analyzer now requires the exact H100 name from the Sherlock SXM5 jobs. Tests reject PCIe and NVL names. The [queue receipts](../../experiments/15_second_family_and_scale_replication_start_25Dec2026/wave3/queue_12-30-2026.csv) document acceptance and pending status separately. [Results](../../experiments/15_second_family_and_scale_replication_start_25Dec2026/results.md) disclose the difference between the original Part B wall time and the dispatch limits.
- **Documentation.** Removed drafting comments from the abstract. Updated the Experiment 15 file list and checkpoint, kept task IDs and harvest commands, and linked the dated Google Doc from both results files. The anonymous reproducibility paragraph names the verification scripts. No anonymous supplement was verified, so the paper makes no claim of a deposit. The two B5 author notes are unchanged.

## Deterministic checks

153 tests passed across the relevant suites, including 107 rerun after the fixes and 46 additional historical analysis tests. The Experiment 18 verifier replayed 100,000 draws, and the paper verifier matched the committed reference output byte for byte. Experiment 09 verification, robustness checks, release scan and instruction-file comparison passed. The repeated live harvest matched the first validated JSON byte for byte.

The main text ends on page 8 of 11. The anonymous PDF excludes author identifiers and B5 notes. Both manuscript variants and the 26-page technical report build with zero overfull boxes and undefined references. The report retains all 16 prior result sections in order and adds Experiment 18.
