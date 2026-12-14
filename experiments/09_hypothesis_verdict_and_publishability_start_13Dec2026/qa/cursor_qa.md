# Cursor-side QA — Exp 09 results.md (12-13-2026)
Reviewer: Grok Bot (Cursor side; local analysis, no Cursor cloud agents). Method: recompute every headline number from the hash-pinned raw JSON (`verify_verdict.py`), re-read the Exp 03/04/07/08 results, HYPOTHESIS_AUDIT and REVIEW_RECONCILIATION, and independently check each Gemini claim against the repo before accepting it.

## Own findings (pre-Gemini)
| # | Sev | Finding | Disposition |
|---|---|---|---|
| C1 | MINOR | "J-R1 only method below base on ARC" overstated; CI [−3.10, +0.99] spans 0 | FIXED |
| C2 | MINOR | Exp 08 rerun cost "~25 GPU-h" was not derived | FIXED → ~11–13 GPU-h (70–78 min/cell, Exp 08 results.md) |
| C3 | MINOR | Missing threat: Exp 07 reuses the Exp 04 controls | FIXED (§4.7) |

## Cursor check of Gemini round-1 claims (all verified in the repo before acceptance)
- G1 from-scratch runs exist (Exp 01 70m, Exp 05 Pythia, Exp 06 ViT): confirmed in HYPOTHESIS_AUDIT §2.4. ACCEPT.
- G2 `replay` is staged + 20% PT replay, not joint: confirmed by PROTOCOL.md `replay_lr5e-6_pt20` with boundaries [0.55, 0.75, 0.85]. The smooth_joint/fixed_joint − sequential contrasts were recomputed (+4.31 [+3.37, +5.24], +3.53 [+2.38, +4.67]). The "(Exp 05)" citation was wrong. ACCEPT.
- G3 Exp 04/07 stage-sorted MATH-500 is near base (43.60, 44.20): recomputed. ACCEPT.
- G4 Exp 07 const-LR / RL-first confounds, comparator labels, and the W-matched vs microbatch-matched distinction: confirmed (27.17M/29.21M/43.09M in Exp 04/07 results). ACCEPT.
- G5 Exp 08 covers only 3 arms; Mid QA Stage 1/2 also FAIL→FIXED; the DPO-ref, WikiText, controller and preference confounds: confirmed in the audit. ACCEPT.
- G6 SDR S2/S4 gaps, arXiv scope/authorship items, rerun estimate: ACCEPT.
- G7–G11 minor/nit items: ACCEPT. Snapshot section removed; TLDR-end is the last line.

CURSOR_QA_VERDICT: PASS on the revised results.md (all C1–C3 and G1–G11 addressed)
