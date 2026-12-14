# Response to Gemini paper QA round 3 (draft v2 -> v2.1)

**Date:** 12-14-2026, 00:20 PT. Reviewer: Gemini via agy (`gemini-4-carbon-high`, high effort), read-only copy of `main` at `153c3a2`.

**Verdict: PASS** (0 BLOCKER, 0 MAJOR, 0 MINOR, 2 NIT). All 6 round-2 findings confirmed fixed; both hash-pinned verifiers re-run with 0 mismatches. With the Cursor (Grok Bot) review and the round-2 fixes, Cursor + Gemini consensus is PASS for the current draft (Exp 10 results still TODO by design).

| # | Sev. | Finding | Resolution |
|---|---|---|---|
| 1 | NIT | Fig 1b: two MATH-500 per-seed points tie at +7.40 pp; no y-gridlines | Deferred (cosmetic); do when the figures are regenerated with Exp 10. |
| 2 | NIT | Stale 0/9 line in Exp 08 results.md; RLHF/KL/NLL/MMLU/LC-AUC not expanded on first use | Fixed in v2.1: results.md now says 9/9 completed, 0/9 queued; the five abbreviations are expanded on first use. PDF rebuilt. |
