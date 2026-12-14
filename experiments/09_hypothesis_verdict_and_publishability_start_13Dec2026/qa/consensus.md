# QA consensus — Exp 09 (12-13-2026)
Reviewers: Cursor side (Grok Bot, local; no cloud agents) and Gemini side (agy CLI on Brando's Mac, read-only `--mode plan`). Rule: PASS requires both sides PASS with no open BLOCKER/MAJOR, and every finding either fixed or explicitly dispositioned.

| Round | Cursor | Gemini | Outcome |
|---|---|---|---|
| 1 | 3 MINOR (C1–C3), fixed | **FAIL**: 6 MAJOR, 3 MINOR, 2 NIT | Cursor verified each Gemini claim in the repo, then accepted and fixed all 11 |
| 2 | PASS | **PASS**: 0 BLOCKER/MAJOR; 1 MINOR + 2 NIT open, plus R1 #8 (MINOR) and #11 (NIT) partly open | All five remaining items fixed (below) |

Post-round-2 fixes (deterministic; no third Gemini round needed because none was BLOCKER/MAJOR):
- R1 #8: `verify_verdict.py` now prints Exp 03 per-arm 95% CIs. The 138 RL updates, the 28.4%/28.5% overhead and LC-AUC are explicitly marked "quoted, not recomputed", with their source docs.
- R1 #11: the As-of time now matches the actual edit/commit time.
- New #1: LR-control cost aligned in both places: 9 cells ≈ 10–12 H100 GPU-h.
- New #2: MATH-500 "inconclusive" scoped to *cosine* stage-sorted / RL-last arms (const-LR drops −7.73).
- New #3: `qa/gemini_qa_round1.md`, `qa/gemini_qa_round2.md` and this file are populated and referenced.

**CONSENSUS: PASS** (Cursor PASS + Gemini PASS; no open BLOCKER/MAJOR/MINOR.)
