# Response to Gemini paper QA round 1 (draft v0 → v1)

**Date:** 12-13-2026
**As-of:** 12-13-2026 23:35 PT, paper v1 at commit `fcc386c` on main.

Round 1 (Gemini via agy, `gemini-4-carbon`, high effort) returned FAIL with 15 findings. This file records how each was handled in v1. "Fixed" means the change is in `paper/main.tex`.

| # | Sev. | Finding | Resolution |
|---|---|---|---|
| 1 | MAJOR | Preference-accuracy range wrong; "no measurable effect" overclaims | Fixed. Arm means 47.67–48.90% vs base 47.56%; cells 47.56–49.22%; the metric is called unnormalized; the wording is now "movement is minimal". |
| 2 | MAJOR | 73.4 vs 76.0 unsourced; "every number recomputed" false | Fixed. Sourced to the Exp 03 PROTOCOL.md dev-selection table (0.7344 vs 0.7598, tune split, 3.5e6 work). The reproducibility statement is narrowed: benchmark means and contrasts are recomputed, and diagnostics are read from cell receipts. |
| 3 | MINOR | p rounding, one-sample CIs, Aioli weights | Fixed. p=0.03125 throughout; one-sample intervals stated for means and shifts vs base; Aioli weights 0.226–0.277. |
| 4 | MAJOR | Mechanism overclaimed; jp_rl_tail ARC loss omitted | Fixed. §4.3 is marked descriptive and provisional and says which controls change more than one factor. ARC −4.31 vs staged (n=6) and −9.76 vs base (n=3) are disclosed. Exp 08 adds n=6 for jp_rl_tail − staged (−1.25 [−3.46, +0.96]). |
| 5 | MAJOR | "strongest/dominated"; smooth_joint mislabeled; LR vs boundary confounds | Fixed. Replay is described as tied with aioli (−0.61 [−2.77, +1.56]); aioli's ARC (+1.96) and LC-AUC leads are reported; smooth_joint is described as a smooth schedule. The two confounds are separated (lr; boundaries [0.55, 0.75, 0.85] leaving ~138 RL updates). Exp 10 removes only the lr confound. |
| 6 | MINOR | n=3 labeling in abstract and §4.5 | Fixed. The abstract labels the mechanism probes n=3 and the J-R1-vs-replay result descriptive. |
| 7 | MINOR | Unscoped "only method below base"; replay label | Fixed. The text says "among the six methods", the arm is named "staged replay (20% PT replay)", and the ARC CI is given. |
| 8 | MAJOR | DoReMi described as online; bib author tokens | Fixed. DoReMi is described as an offline proxy. Bib entries come from `make_bib.py` with corporate authors {Qwen Team} and {DeepSeek-AI}. |
| 9 | MINOR | SGDR mis-attributed | Fixed. SGDR is cited only where the cosine schedule is defined. |
| 10 | MINOR | LUFFY wording; RLOO / RLVR refs | Fixed. LUFFY is described as "mixes off-policy demonstrations into on-policy RL". Added RLOO (2402.14740) and Tulu 3 (2411.15124), both verified on the arXiv API. |
| 11 | MAJOR | Method details incomplete | Fixed. §3 now gives the optimizer, per-objective batch sizes, RL sampling, all mixtures and controller hyperparameters, pool sizes, decoding, the four pass criteria and the statistics. J-R1's η is 1.0 per the frozen config (the review's 0.3 is not in the config). |
| 12 | MAJOR | Limitations, table CIs, packaging | Fixed or partly fixed. Limitations now cover the frozen DPO reference, −11.85 pp from PT, ~28% probe overhead, 12/12 RL-validation worsening, eval types, and the cross-protocol warning. The tables have a Base row and a charged-work column. SDR scrub and release tag remain as a TODO. |
| 13 | MINOR | No figure | Fixed. Fig. 1 shows the Exp 08 pooled endpoints, with a cross-protocol caveat in the caption. |
| 14 | NIT | Acronyms, split terminology | Fixed. SFT, DPO, RL and PT are expanded in the abstract, and the tune split is named consistently. |
| 15 | MINOR | Title scope | Fixed. The title now includes "Short Continual Training" and "Qwen2.5-1.5B". |

TLDR-end: All 15 round-1 findings are addressed in v1 (fcc386c). One factual correction stands against the reviewer: J-R1 η is 1.0, not 0.3. Packaging (SDR scrub, release tag) and the Exp 10 results remain TODOs.
