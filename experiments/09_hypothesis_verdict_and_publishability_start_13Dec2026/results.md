# Exp 09 — Hypothesis verdict (with numbers) and publishability for arXiv + Stanford SDR

**Date:** 12-13-2026 (Sunday)
**As-of:** 12-14-2026 00:05 PT (addendum §8; sections 1–7 are unchanged from 12-13-2026 17:18 PT, against origin/main `f5c7efe`). Exp 03 37/37, Exp 04 6/6, Exp 07 12/12, **Exp 08 9/9 COMPLETE (collected 12-13 23:18 PT; see §8)**; Exp 10 running.

**Update 12-20-2026:** Exp 10 is complete (11/11 cells): H10-A1 direction holds (the interval is not interpreted because the hardware-drift check failed), H10-B1 weakened; see Exp 10 `results.md`. The paper is at v3.3 (Gemini QA round 5 reviewed v3.1; the four-reviewer mega QA of 12-20-2026 reviewed v3.2, and the response is in Exp 11 `mega_qa/`). The status text below ("Exp 10 running", "Paper v2", "QA round 3 pending", B3 in progress, the to-do list) is the 12-14-2026 record. Wording change: the one-sentence verdict below should read "not supported", not "false": the best pre-registered joint method (Aioli) ties staged replay on GSM8K (-0.61 pp [-2.77, +1.56]), so there is no joint advantage in this regime but a tie is not refuted. Open on 12-20-2026: author block and advisor sign-off (B5), the two `\todo` macros in `paper/main.tex`, the SDR scrub and a release tag.
**Update 12-22-2026:** Exp 12 re-ran J-R1 on the same SNAP H200 stack as Exp 10's lr-matched sequential cells: J-R1 minus sequential `+4.51 pp [+1.66, +7.36]` GSM8K (`6/6`, `p=0.03125`), SAME-HARDWARE CONFIRMED (J-R1 realizes about 2.4 times the RL optimizer steps, 393 against 163); the paper is at v3.5. The verdict below is unchanged: no joint method beats staged replay. See Exp 12 `results.md`.
**Status:** COMPLETE as an analysis/verdict experiment (CPU only, no new training). Builds on — does not replace — `docs/HYPOTHESIS_AUDIT_11-29-2026.md`; adds Exp 07 final numbers, Exp 08 status, an independent hash-pinned recomputation from raw cells, and the arXiv / SDR publishability verdict.
**Compute:** 0 GPU-h; `verify_verdict.py` runs in ~0.1 s CPU. No Cursor cloud agents/credits. No emails.
**QA:** Cursor + Gemini (agy) by consensus — round 1 Gemini FAIL (6 MAJOR), all accepted and fixed; round 2 Gemini PASS; Cursor PASS → consensus PASS. See `qa/`.

## 1. Hypothesis under test

"We don't need separate post-training": one **joint** run mixing PT + SFT + DPO + RL concurrently (ideally under the adaptive **J-R1** controller) matches or beats **staged** training (PT → SFT → DPO → RL) on reasoning while retaining general capability, at matched charged work.

## 2. Verdict

Notation: paired differences are mean [95% Student-t CI] over paired seeds; "vs base" rows are one-sample (cell − fixed untouched base). Only `jr1 − sequential` in Exp 03 is pre-registered (exact sign-flip p=0.03125); every other p below is descriptive and unadjusted. Exp 04/07 are n=3 descriptive (df=2, minimum sign-flip p=0.25).

| Claim | Verdict | Key numbers |
|---|---|---|
| J-R1 is the best way to train jointly (Exp 03, n=6) | **FALSE** | J-R1 − replay GSM8K **−2.14 [−3.43, −0.84]** (0/6; descriptive p=0.031); J-R1 − Aioli −1.53 [−3.25, +0.19] (1/6); in Exp 03 J-R1 is the only arm whose mean ARC is below base (−1.05 [−3.10, +0.99], CI spans 0) and has the worst MATH-500 (−9.23 [−10.11, −8.36] vs base). J-R1 is *not* dominated on every metric: anytime GSM8K LC-AUC 61.27% vs replay 56.53% |
| Joint mixing beats staging on terminal reasoning | **FALSE in the tested setup (provisional: n=3 at lr 5e-6, Exp 08 pending), consistent with n=6 Exp 03** | Exp 04 (1,279 matched microbatches, lr 5e-6; charged 27.17M stage_sorted vs 29.21M interleaved tokens): stage_sorted − interleaved GSM8K **+10.34 [+6.34, +14.33]**, MATH-500 **+7.53 [+3.05, +12.01]**, 3/3. Exp 03 (n=6): staged `replay` (65.33%) has the highest GSM8K mean of all six arms. Not tested: interleaved at lr 1e-6 |
| Joint arms beat the Exp 03 `sequential` baseline | **TRUE but confounded** | aioli − sequential +4.44 [+3.38, +5.49], smooth_joint +4.31 [+3.37, +5.24], fixed_joint +3.53 [+2.38, +4.67] (descriptive); J-R1 − sequential +2.91 [+1.34, +4.47] (6/6, pre-registered p=0.03125). Staged replay − sequential is even larger: +5.04 [+3.20, +6.89]. Two independent confounds: dev-selected sequential lr=1e-6 and stage boundaries [0.55, 0.75, 0.85] leaving only ~138 RL updates (Exp 03/04 results) — a weak-baseline effect, not evidence for joint training |
| Joint mixing helps retention | **PARTLY SUPPORTED (modest)** | Exp 04: stage_sorted − interleaved ARC **−2.23 [−2.92, −1.55]** (0/3), but *both* arms are below base (interleaved −2.40, stage_sorted −4.63). Exp 03: Aioli ARC +3.14 [+2.57, +3.71] vs base, fixed_joint +2.63 [+2.10, +3.16] (both lr 1e-6) |
| The staged win comes from "RL last + cosine LR" | **PROVISIONALLY SUPPORTED (n=3; const-LR and RL-first arms confounded)** | Exp 07: joint PT/SFT/DPO prefix + RL tail recovers the GSM8K gain (+9.38 [+7.49, +11.26] vs interleaved; −0.96 [−6.25, +4.33] vs stage_sorted) but costs ARC (−7.37 [−11.00, −3.73] vs interleaved; −5.13 [−9.36, −0.91] vs stage_sorted; −9.76 vs base). RL-first −14.25 [−17.83, −10.67] vs stage_sorted (RL at peak lr on an un-warmed model, 43.09M charged tokens = 1.59×). Constant LR −24.29 [−40.36, −8.21] (also held lr constant in SFT/DPO; 973/1,319 GSM8K generations truncated on seed 1103) |
| PT replay in the RL tail cures forgetting | **NOT SUPPORTED** | stage_sorted_rl_pt_replay − stage_sorted ARC −0.62 [−6.16, +4.92] (n=3, CI spans 0; H7-2 FAIL) |
| MATH-500 is preserved | **FALSE for all Exp 03 arms and Exp 04 interleaved; INCONCLUSIVE (near base) for cosine stage-sorted / RL-last arms (const-LR arm drops −7.73)** | Exp 03 arms −6.27 to −9.23 vs base 45.20% (e.g. Aioli −6.27 [−7.45, −5.08]); Exp 04 interleaved −9.13; Exp 04 stage_sorted 43.60 [39.18, 48.02] (−1.60); Exp 07 rl_pt_replay 44.20 [28.21, 60.19] (−1.00) |
| Original from-scratch, emergence-scale hypothesis | **UNTESTED** | The 55 Qwen2.5-1.5B cells (Exp 03/04/07) are short continual runs. From-scratch runs exist only far below reasoning-emergence scale (Exp 01 70m; Exp 05 Pythia 14m–160m, 0–3% GSM8K) or in supervised vision (Exp 06 ViT-Tiny/Small). No from-scratch LLM run at reasoning-emergence scale exists |

**One-sentence verdict:** For short continual training of Qwen2.5-1.5B, "we don't need post-training" is **not supported** (earlier wording: "false"; see the 12-20-2026 update at the top). Staging with RL last under a cosine schedule beats interleaved joint training by about 10 pp GSM8K (n=3, Exp 04, matched microbatches). The J-R1 controller loses to simple staged replay (−2.14 pp, 0/6; Exp 03, W = 3.2e7). Joint mixing mainly buys about 2 pp of ARC retention. The from-scratch, emergence-scale version is **untested**, not refuted.

## 3. Evidence (recomputed from raw cells by `verify_verdict.py`; full output in `verify_output.txt`)

Exp 03 means [95% t-CI], 6 seeds, W = 3.2e7 (base: GSM8K 60.58, MATH-500 45.20, MMLU 60.77, ARC-E 71.59). LC-AUC = anytime GSM8K area under curve (from Exp 03 results.md).

| Arm (lr) | GSM8K | MATH-500 | MMLU | ARC-E | LC-AUC |
|---|---|---|---|---|---|
| sequential (1e-6) | 60.29 [59.60, 60.97] | 37.73 | 60.84 | 72.85 | 51.44 |
| replay — staged + 20% PT replay (5e-6) | **65.33** [63.64, 67.02] | 38.30 | 60.88 | 72.77 | 56.53 |
| fixed_joint (1e-6) | 63.81 [62.99, 64.64] | 38.53 | 60.84 | 74.22 | 65.90 |
| smooth_joint (5e-6) | 64.59 [63.73, 65.46] | 38.03 | 60.91 | 73.16 | 61.62 |
| aioli (1e-6) | 64.72 [63.94, 65.50] | **38.93** | 60.90 | **74.73** | **66.27** |
| jr1 (5e-6) | 63.19 [62.10, 64.28] | 35.97 | 60.89 | 70.54 | 61.27 |

Exp 04/07 arm means, n=3 (1,279 matched microbatches, lr 5e-6 peak):

| Arm | GSM8K | MATH-500 | ARC-E |
|---|---|---|---|
| Exp 04 interleaved | 63.10 [61.22, 64.99] | 36.07 | 69.19 |
| Exp 04 stage_sorted | 73.44 [69.14, 77.74] | 43.60 | 66.96 |
| Exp 07 joint_prefix_rl_tail | 72.48 [71.24, 73.71] | 41.33 | 61.83 |
| Exp 07 stage_sorted_rl_pt_replay | 72.83 [65.17, 80.49] | 44.20 | 66.34 |
| Exp 07 rl_first_then_joint_suffix | 59.19 [57.61, 60.77] | 34.60 | 68.62 |
| Exp 07 stage_sorted_const_lr | 49.15 [37.11, 61.20] | 37.47 | 57.60 |

Quoted, not recomputed (sources: Exp 03 results.md and the audit): sequential ~138 RL updates; J-R1/Aioli probe+validation overhead 28.4%/28.5% of W; LC-AUC column.

Input hashes (pinned, verified): Exp 03/04 `cell_summaries_final.json` `b3d66983…5816`; Exp 07 `cell_metrics.json` `395e7333…6fd1`.

## 4. Threats to validity (what a reviewer will raise)

1. **n=3 for Exp 04/07.** Exp 08 upgrades only {interleaved, stage_sorted, joint_prefix_rl_tail} to n=6; rl_pt_replay, rl_first and const_lr stay n=3.
2. **LR/schedule confounds.** Exp 03 arms used different dev-selected lrs (1e-6 vs 5e-6). Sequential got ~138 RL updates. Interleaved at lr 1e-6 was never tested. Do not compare Exp 03 (W-matched) numbers directly with Exp 04/07 (microbatch-matched).
3. **Frozen DPO reference.** Every Qwen run computes DPO KL against the untouched `ckpt_000`, never the post-SFT model as real pipelines do.
4. **Domain-skewed continual PT.** Narrow WikiText-103 continual PT costs −11.85 pp GSM8K during pure PT (Exp 04).
5. **Controller pathologies.** Aioli weights collapsed to near-uniform (0.23–0.28, 6/6). RL controller validation worsened in 12/12 aioli/jr1 cells. J-R1's retention guard fired 0/6 times. J-R1/Aioli spend ~28.4% of W on probes and validation.
6. **Flat preference accuracy.** UltraFeedback accuracy stays near chance (47.56% base → 47.67–48.90%), so DPO had no measurable effect.
7. **Reused controls.** Exp 07 contrasts use the Exp 04 cells (same seeds 1101–1103) as controls, not concurrent reruns. Exp 08 reruns them concurrently.
8. **One model, one scale, one data mix.** Qwen2.5-1.5B on H100 only; no ≥7B model and no from-scratch LLM at emergence scale.
9. **Review status.** `experiments/00_program/REVIEW_RECONCILIATION.md` (10-04-2026, Exp 01/02) and the 11-29-2026 Mid QA Stage 1/2 of Exp 03/04/07, the audit and the PDF (`docs/HYPOTHESIS_AUDIT_11-29-2026.md`) all went FAIL → builder FIXED. None has an independent post-fix PASS.

## 5. Publishability verdict

### arXiv — **NOT YET. Publishable as a negative/mechanism report after B1–B6 (est. 1–2 weeks; 0 GPU-h if Exp 08 finished, ~11–13 GPU-h if its 9 cells must rerun, +~10–12 H100 GPU-h for the recommended LR controls (9 cells; SNAP wall time may differ))**
The science is publishable: pre-registered criteria, paired seeds, matched work, hash-pinned receipts, and a clear negative-plus-mechanism story. RL-last staging beats joint training; joint mixing is a modest retention knob; the adaptive J-R1 controller does not help. The *artifact* is not ready: `latex/mega_tech_report.tex` is an 8-page chronological results dump with no abstract, no related work and zero citations.
- **B1** Collect and pool Exp 08 (n=6 order replication). Pre-commit to reporting the pooled effect honestly even if it shrinks.
- **B2 Scope decision.** v1 = Qwen continual study (Exp 03/04/07/08), with Exp 01/02/05/06 as appendix or excluded. Exp 06 n=5 results are optional-stopping exploratory.
- **B3 Write a real paper.** Narrow title and abstract ("short continual training of Qwen2.5-1.5B"), method, pre-registration, results, all §4 threats as limitations, related work (data-mixing / Aioli / DoReMi-style; continual post-training and forgetting; joint SFT+RL). Verify the CHERRY-RL citation or drop it. The source must compile with a `.bbl` and self-contained figures, plus a public code link.
- **B4** Independent post-fix reviewer PASS on the paper; this closes §4.9.
- **B5** Authors, affiliations, advisor sign-off, category (`cs.LG`, cross-list `cs.CL`).
- **B6** Claim nothing about from-scratch or emergence scale; list it as future work.
- **Strongly recommended** (removes the two most obvious reviewer objections): an LR-matched `sequential` at 5e-6 under the Exp 03 budget, and `interleaved` at 1e-6 under Exp 04.

### Stanford SDR (Stanford Digital Repository) — **NOT YET. Deposit the same frozen version as arXiv v1**
SDR has no peer review, but a deposit is permanent and citable (PURL/DOI), so the bar is self-imposed. Beyond B1–B6:
- **S1 Package.** Release tag/SHA; paper PDF; code at that SHA; configs and pre-registrations; per-cell metrics JSON and receipts; recomputation scripts; standalone README; `SHA256SUMS.txt`; pinned environment (torch 2.6.0+cu124, transformers version from receipts). No checkpoints and no raw third-party datasets: reference them by name, version and hash.
- **S2 Licensing.** Dual license: code (MIT or Apache-2.0) and paper/metrics (CC-BY-4.0). Confirm redistribution terms for derived eval outputs from GSM8K, MATH, MMLU, ARC, WikiText and UltraFeedback (and CIFAR-100, Tiny-ImageNet, Pythia if Exp 05/06 are archived). Exclude verbatim benchmark prompts and generations unless their terms allow it. Link to Qwen2.5-1.5B; do not rehost it.
- **S3 Metadata and linking.** Stanford depositor, collection and deposit agreement; abstract identical to arXiv. Either reserve the SDR PURL before arXiv v1, or add it in arXiv v2.
- **S4 Scrub.** Remove credentials, SUNetIDs in paths (`/scratch/users/…`), internal hostnames, local Mac paths and agent logs from the public deposit, or clear them against SDR curation guidance.

## 6. Exp 08 status

Array `54358695` (9 cells: seeds 1104–1106 × {interleaved, stage_sorted, joint_prefix_rl_tail}) was submitted 12-01-2026 16:21 PT. Today's read-only check from the Mac failed. Sherlock needs a SUNetID (stanford.edu) Kerberos/Duo login, and only a CS-realm ticket is present. Its state is therefore **unknown**, and nothing was resubmitted, so no work was duplicated. Next step (Brando, ~5 min, interactive Duo): `ssh sherlock`, then `sacct -j 54358695 -X`. If it COMPLETED, run `experiments/08_*/collect_exp08.sh` and `analyze_exp08.py`, then update Exp 08 `results.md` and the B1 rows here. If cells failed, rerun on SNAP first (~70–78 min/cell per the Exp 08 estimate).

## 7. Remaining to-dos (ranked)

1. B1: collect Exp 08 and run the pooled n=6 analysis (needs Brando's Duo).
2. B2/B3/B5: scope decision and paper rewrite. No compute needed.
3. Recommended LR controls (sequential at 5e-6; interleaved at 1e-6). SNAP-first (skampere/ampere if free), 6 sequential@5e-6 cells (Exp 03 seeds) + 3 interleaved@1e-6 cells (Exp 04 seeds) = 9 cells × ~1.1–1.3 GPU-h ≈ 10–12 H100 GPU-h.
4. B4: independent post-fix review → PASS.
5. S1–S4: SDR package after arXiv v1.
6. Future work, not needed to publish: refresh the DPO reference to post-SFT; diagnose the MATH-500 drop in joint arms (the GSM8K `####` short-chain hypothesis is unverified); fix ARC forgetting in RL-tail arms; run a ≥7B or from-scratch test of the original hypothesis.

## 8. QA (Cursor + Gemini, by consensus)
`qa/cursor_qa.md`, `qa/gemini_qa_round1.md` (FAIL, 6 MAJOR), `qa/gemini_qa_round2.md` (PASS), `qa/consensus.md` (CONSENSUS PASS).

## Reproduce
`python3 experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/verify_verdict.py` (stdlib only; aborts on an input-hash mismatch).

## 8. Addendum 12-14-2026 00:05 PT: Exp 08 collected, paper drafted, Exp 10 running

- **B1 DONE.** Exp 08 array 54358695 was collected read-only via sherlockctl. It is COMPLETE 9/9 (sacct 0:0), and nothing was resubmitted. Pooled n=6 H8-primary is CONFIRMED: stage_sorted − interleaved GSM8K **+10.12 pp [+7.48, +12.76]**, 6/6 seeds, p=0.03125 (fresh seeds alone +9.91 [+0.92, +18.89]). Also MATH-500 +8.37 [+5.50, +11.23] and ARC-Easy −3.30 [−5.11, −1.49]. joint_prefix_rl_tail − stage_sorted GSM8K −1.25 [−3.46, +0.96]. The §1 row "Joint mixing beats staging" is therefore FALSE at n=6 (no longer provisional) at lr 5e-6. Part B of Exp 10 tests interleaved at lr 1e-6. Independently recomputed by `paper/verify_paper_numbers.py`.
- **B3 IN PROGRESS.** Paper draft v2 is in `paper/` (main.tex/pdf/bbl, 26 arXiv-verified refs via `make_bib.py`, a vector Figure 1, Method details, Limitations). Gemini QA: round 1 FAIL (15 findings, all fixed) → round 2 FAIL (2 MAJOR + 4 minor, all fixed) → round 3 pending. QA trail is in `paper/qa/`.
- **LR confound (Exp 10).** Running on SNAP skampere2 (H200). Part A (sequential lr 5e-6 ×6 + 2 anchors) has an ETA of 12-14 05:00–07:00 PT. Part B (interleaved lr 1e-6 ×3) is launched and waiting for a GPU with ≥45 GiB free. See `experiments/10_*/RUNS.md`.
- **Remaining to-dos:** Exp 10 results into the paper under the pre-registered rules H10-A1/A2/B1; a final independent QA PASS (B4); B5 authors and sign-off; SDR scrub (cluster paths in committed JSON) and a release tag; boundary confound (~138 RL updates in Exp 03 sequential) not addressed; from-scratch at scale stays future work.

**TLDR-end (12-14-2026 snapshot; superseded by the update at the top):** [unified-training: "no post-training needed" is FALSE for short continual Qwen2.5-1.5B training. RL-last staging beats interleaved joint training by +10.12 pp GSM8K [+7.48, +12.76] (pooled n=6, 6/6, p=0.03125; Exp 08 CONFIRMED 12-13). J-R1 loses to staged replay by −2.14 pp (0/6). Joint mixing buys only ~2 pp ARC retention. From-scratch/emergence scale is UNTESTED. Paper v2 is in paper/, with Gemini QA round 3 pending. Exp 10 LR controls are running on SNAP. arXiv: after Exp 10, an independent PASS and author sign-off.]
