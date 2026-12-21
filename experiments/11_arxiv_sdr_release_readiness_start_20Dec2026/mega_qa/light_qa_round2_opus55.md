# Light QA of commit 90fd0e0: paper/main.tex v3.3 and the latest changes

## 1. What I verified

| Check | Result | How |
|---|---|---|
| Robustness script reproduces its committed output | PASS | `python3 paper/robustness_checks.py`, diffed against `paper/robustness_checks_output.txt`: identical apart from timing |
| Paper numbers | PASS | `python3 paper/verify_paper_numbers.py`: byte-identical to the committed output; "OK: hashes matched" |
| Exp 09 verdict | PASS | `python3 experiments/09_*/verify_verdict.py`: identical to `verify_output.txt` |
| Unit tests | PASS | Exp 11 15/15, Exp 10 8/8, Exp 07 5/5, Exp 08 9/9 (`python3 -m pytest -q`) |
| Audit tool against this tree | PASS | `audit_release.py --repo <snapshot> --tree`, without `--write`: exit 0, 518 files, 0 item dumps, 0 credential hits, NOTICE and CC BY found, 2 open `\todo` |
| Dumps gone and unread | PASS | 0 `items_*`/`log.jsonl` files under Exp 10; grep finds no verify/analyze script that reads them |
| Power and leave-one-out numbers | PASS, recomputed independently | My own loader with its own sha256 checks on the three pinned raw files. Bisection on the noncentral t gives MDEs 3.61, 2.14, 1.77, 2.96 and 3.02. A 200k-draw Monte Carlo gives 80.0–80.2% power at each. The 90% interval and leave-one-out ranges match. |
| `cmp -s AGENTS.md CLAUDE.md` | PASS | |
| Paper build | PASS | Two `pdflatex` passes in a scratch copy: 12 pages, no warnings |
| Docs describe the post-removal tree | FAIL | See A1 |
| Manifests against files; tarball location; committed PDF page count | NOT CHECKED | Files absent by design; PDF streams compressed |
| License facts | NOT CHECKED | Marked "from memory" below |

New CPU-only analyses I ran on the committed raw metrics:
- **Alternative scorers already stored in the files:** unnormalized ARC-Easy (`acc_raw`), a second MATH-500 checker (`hendrycks_correct`) and length-normalized preference accuracy (`pref acc_norm`).
- **Realized per-objective optimizer steps.**
- **Exp 10 drift tipping points:** how large an H200 penalty would have to be to change each result.
- **Bonferroni and leave-one-out intervals** for the headline contrasts.

## 2. Task A findings

**A1. Dump removal.** The code side is clean. No script reads the removed files, every test passes, and the tree audit reports 0 dumps. Seven documents still describe the old tree:
- `experiments/10_*/results.md:3` still says per-cell evals come with "(+ item files, `log.jsonl`, receipts)". That is false now.
- `experiments/README.md:29` still says "`165` per-item evaluation dumps (`46.7 MB`) are tracked against `AGENTS.md` policy".
- The tech report still describes the old state, in `latex/mega_results.tex:14`, `latex/results/11_*.tex:5,8,25,30` and therefore `latex/mega_tech_report.pdf`:
  - "165 per-item dumps … are tracked";
  - "still open: the 165 dumps and 11 training logs";
  - "copyright holder, NOTICE, CC-BY-4.0 … open";
  - "13 unit tests";
  - "165 of 165 `shasum` OK".
- `experiments/11_*/results.md` is stale in four places:
  - line 6 says "13 pass" (there are now 15 tests);
  - line 6 says "165 of 165 report OK", but on HEAD the files are absent, so that command now fails;
  - line 19, the S2 row, says "no `NOTICE`; no CC-BY-4.0 declaration", but both now exist;
  - the line 101 TLDR still lists the dumps and the license holder as open.

  Section 6 does not record the NOTICE or the two new tests.
- `docs/agent-docs/architecture.md:18` says "manifest of the tracked per-item dumps". They are no longer tracked, and the logs manifest is not mentioned.
- `ARCHIVED.md:3` says "every number in the paper is recomputed from the summary.json and receipt files". The paper's own Reproducibility paragraph (`main.tex:124`) says LC-AUC, RL-update counts and work totals are quoted, not recomputed. ARCHIVED.md also does not say where the tarball is kept.
- The committed `audit_output.json` describes commit `999aea7` (687 files, 165 dumps, no NOTICE). Re-running `--write` on HEAD would refresh it; the existing test shows the archived manifest is kept.
- `README.md:5` says "v3.2, 11 pages, Gemini … round 5 PASS". Line 25 of the same file says v3.3. My rebuild is 12 pages. Round 5 passed v3.1, and the four-seat QA of v3.2 returned 4/4 DO-NOT-MERGE.

**A2. `robustness_checks.py` and the Power item (`main.tex:113`).** The definitions are right:
- two-sided paired t test at α = 0.05;
- power from the noncentral t with noncentrality δ√n/σ, using the observed SD;
- the TOST margin is the smallest m whose [−m, m] contains the 90% interval.

Five wording problems:
1. "smaller differences cannot be resolved with this design" overstates. Smaller differences are detected, just with less than 80% power. The MDEs also rest on an SD estimated from 5 degrees of freedom, whose 95% range multiplies them by 0.62 to 2.45. For J-R1 vs sequential that puts the MDE anywhere from 1.3 to 5.2 pp.
2. "so p values are descriptive" contradicts two other statements. Setup (`main.tex:44`) declares two confirmatory contrasts with exact p values. Exp 08 `PROTOCOL.md:99` makes "p ≤ 0.05" gate 4 of H8-primary.
3. The leave-one-seed-out sign check is uninformative. The headline contrasts have all six seeds with the same sign (6/6 or 0/6), so the sign cannot change when one seed is dropped. The informative version holds: all six leave-one-out 95% t-intervals exclude zero for each headline contrast. The closest bounds are +6.48 for Exp 08, +0.76 for J-R1 minus sequential and −0.35 for J-R1 minus replay. For Aioli minus replay, none of the six excludes zero.
4. The 90% interval sentence should say each bound is a one-sided 5% test, and that the margin was read off the data rather than pre-specified.
5. The power quoted is for the t test, not the pre-registered sign-flip gate. At n = 6 that gate rejects only if all six seeds agree in sign. Its 80%-power MDE is 4.51, 2.68, 2.22 and 3.70 pp, against the t test's 3.61, 2.14, 1.77 and 2.96.

**A3. NOTICE and the README License section.** They agree with each other on the main split. Four gaps:
- **Overlapping clauses:** `paper/` holds four `.py` files, which fall under both clause 1 (code is Apache-2.0) and clause 2 (`paper/` is CC BY). Add "except code files" to clause 2.
- **Uncovered files:** Markdown docs, `results.md`/PROTOCOL files, PNG plots under `experiments/`, receipts, `analysis_output.json` and `mega_qa/` reports are assigned to neither license. Declare a default.
- **Clause 3 versus the public history:** "not redistributed in this repository" is true of the tree (only a one-sentence GSM8K-train fragment in `experiments/03_*/expt_v1/jr1/test_data.py:23`). It is not true of the public history: commits up to `c8f65fe` contain gold labels and generations on benchmark test items. From memory, ARC is CC BY-SA 4.0 and WikiText-103 is CC BY-SA 3.0, so the clause should say "the current tree".
- **Copyright holder:** "Copyright 2026 Brando Miranda" may need revisiting once the author list (B5) is settled. Stanford's copyright policy (from memory, NOT CHECKED) can claim software built with significant university resources.

From memory: Qwen2.5-1.5B is Apache-2.0, and GSM8K, MATH, MMLU and UltraFeedback are MIT. Putting aggregate metrics under CC BY does not conflict with any of these.

## 3. Verdicts, the review, and the ranked attacks

**Task B (strict advisor): WOULD IT PASS? CONDITIONAL.**
The arithmetic, the pre-registration bookkeeping and the ordering result are solid. But the title over-reads Exp 03, and the retention half of the trade-off depends on one scorer choice that the committed data show is fragile. All the fixes are wording or CPU-only.

**Task C (Reviewer 2): WOULD IT PASS? NO** (main track, as it stands).
The evidence is one 1.5B model at 32M tokens, with GSM8K as both training data and primary test, and n = 6 seeds. The work-matched joint-versus-staged comparison ends in a tie with the best joint method. The large effect is an ordering effect on a single schedule.

**Review as Reviewer 2.**
- **Summary.** A pre-registered comparison on Qwen2.5-1.5B of joint four-objective mixing (static, scheduled, Aioli, J-R1) against staged post-training at 3.2e7 charged tokens. It adds a matched-microbatch ordering test (Exps 04/08) and learning-rate controls (Exp 10). No joint method beats staged replay on GSM8K. J-R1 beats a sequential baseline. Staging a fixed set of microbatches beats interleaving it by about 10 pp.
- **Strengths.** Frozen protocols, complete denominators, paired seeds, byte-reproducible recomputation scripts, candid limitations, honest handling of the failed drift check, and a clean ordering design.
- **Weaknesses.**
  - Narrow scope.
  - The title overclaims.
  - The only reasoning metric is greedy exact match, using the same parser as the RL reward.
  - Retention conclusions change with the scorer.
  - Matching work leaves per-objective exposure unequal.
  - n = 6 with 5 degrees of freedom, no item-level uncertainty, and the pre-registered item bootstrap is missing.
  - The Exp 10 comparisons are cross-hardware.
  - The controllers barely adapted, so this is a weak test of adaptive mixing.
- **Questions.**
  - Can you report unnormalized ARC-Easy and the Hendrycks MATH-500 checker for every arm?
  - What share of GSM8K outputs contain "####", per arm?
  - Was there any same-seed, same-GPU rerun to calibrate the 2 pp drift threshold?
  - Why was stage_sorted never run at 1e-6?
  - Can you add a second model?
- **Rating:** 4/10. **Confidence:** 4/5.

**Five most likely rejection reasons:**
1. Narrow scope for a claim about post-training pipelines.
2. The title contradicts the work-matched experiment (Exp 03).
3. Measurement validity of the reasoning and retention metrics.
4. Confounded contrasts: exposure, learning rate and hardware.
5. Low power, and limited novelty: "RL last" is a known curriculum effect, and the controllers stayed near-uniform.

### Ranked attacks

**1. BLOCKER: the title.**
- **Claim:** "Staged Post-Training Still Wins … Work-Matched" (`main.tex:10`).
- **Evidence:** In the only work-matched experiment (Table 1, `main.tex:61`):
  - the pre-registered staged baseline (sequential) loses to all five joint methods, by +2.91 to +4.44 pp;
  - the best joint method ties the best staged method: Aioli minus replay is −0.61 [−2.77, +1.56], its 90% interval is [−2.30, +1.09], and its sign flips in one leave-one-out subset.

  Staging wins decisively only in Exps 04/08, which are matched on microbatches, not work. Exp 10 shows part of that margin comes from interleaved's learning rate.
- **Defended?** The abstract (`main.tex:18`) and Section 4 are careful; the title is not.
- **Why I disagree with the earlier disposition ("author's call", Exp 11 `results.md` §5 item 5):** for a pre-registered negative result, the title is the claim people cite. Exp 09's own verdict is "not supported", meaning joint did not beat staged. That is weaker than "staged wins".
- **Fix:** WORDING (see section 4).

**2. MAJOR: retention and transfer conclusions depend on the scorer.**
- **Claims:** `main.tex:18,61,64,87,122`.
- **Evidence (committed `cell_summaries_final.json`), length-normalized versus unnormalized ARC-Easy:**

  | Contrast | Length-normalized | Unnormalized |
  |---|---|---|
  | J-R1 minus base | −1.05 [−3.10, +0.99] | +0.16 [−0.46, +0.79] |
  | J-R1 minus sequential | −2.31 | −0.01 |
  | Aioli minus replay | +1.96 [+0.94, +2.99] | −0.08 [−0.33, +0.18] |
  | Exp 04 staged minus interleaved | −2.23 [−2.92, −1.55] | −1.00 [−2.56, +0.57] |

  Under the unnormalized scorer, J-R1 would pass criterion 3.
- **Primary retention metric:** MMLU, the pre-registered primary retention metric (Exp 03 `PROTOCOL.md:114`), shows no arm losing anything: 60.84–60.91 against 60.77 for base.
- **MATH-500 with the Hendrycks checker instead of math-verify:**
  - J-R1 minus sequential goes from −1.77 to −6.07;
  - the Exp 03 drops below base go from 6.3–9.2 pp to 8.2–16.0 pp;
  - Exp 04 staged minus interleaved goes from +7.53 [+3.05, +12.01] to +6.67 [−0.71, +14.04].
- **Defended?** No; the paper names neither alternative scorer.
- **Fix:** WORDING plus CPU-ONLY (report both scorers for Exps 03/04/10; Exp 08 fresh cells need their full `summary.json` from Sherlock).

**3. MAJOR: matched work is not matched exposure.**
- **Claims:** `main.tex:18,61`.
- **Evidence (receipts), realized optimizer steps PT/SFT/DPO/RL:**

  | Method | PT | SFT | DPO | RL |
  |---|---|---|---|---|
  | sequential | 717 | 1,019 | 133 | 138 |
  | J-R1 | 353 | 313 | 193 | 392 |
  | Aioli | 288 | 292 | 298 | 300 |
  | replay | 904 | 514 | 106 | 127 |

  So J-R1's advantage over sequential is confounded with 2.8 times the RL steps. Replay wins GSM8K with the fewest RL steps.
- **Defended?** Partly: `main.tex:61` compares sequential's 138 with Exp 04's 401, not with J-R1's 392.
- **Fix:** WORDING plus CPU-ONLY (an exposure table built from the receipts).

**4. MAJOR: GSM8K metric validity.**
- **Evidence:**
  - Every `summary.json` records `parser_source = jr1.common (the trainer's RL reward functions)`, so RL-last arms are tuned on the evaluation's own extraction.
  - Staged outputs are 46 tokens longer than interleaved ones [+27.5, +64.5] (Exp 04).
  - The base model averages 311 generated tokens with 30 truncations, against about 100 for trained arms. So "gain over base" partly measures format adaptation.
  - There is no continuous metric and no format-compliance split.
- **Defended?** Only "single-pass greedy" (`main.tex:118`).
- **Fix:** CPU-ONLY if the Exp 03/04/08 per-item outputs survive on Sherlock (Exp 10's can be restored from `c8f65fe`). Otherwise NEEDS NEW COMPUTE: re-evaluate saved checkpoints with gold-answer log-likelihood and pass@k.

**5. MAJOR: a pre-registered secondary analysis is missing, and item-level uncertainty is ignored.**
- **Evidence:** Exp 03 `PROTOCOL.md:115` says "Item bootstraps are secondary" and `PLAN.md:87` says the same; neither appears in the paper. The intervals are conditional on the fixed 1,319 items, while a single accuracy has a binomial SE of about 1.35 pp.
- **Defended?** No. `main.tex:44` reports every planned cell, not every planned analysis.
- **Fix:** CPU-ONLY given per-item data (a seed-by-item bootstrap); otherwise disclose the omission.

**6. MAJOR: Exp 10 Part A cannot survive the drift it measured.**
- **Evidence:** The per-seed differences are [+0.23, +4.47, +6.07, +6.07, −0.68, +6.14].
  - Any H200 penalty of at least 0.43 pp puts the interval across zero.
  - At the measured 1.44 pp: +2.27 [−1.01, +5.56], 4/6 seeds positive.
  - At the measured 2.88 pp: +0.83 [−2.45, +4.12], 4/6 seeds positive.
  - Part B survives: at 2.88 pp it is +4.63 [+1.02, +8.23].
  - With one anchor per arm, hardware drift cannot be separated from run-to-run nondeterminism.
- **Defended?** Partly: "rests on direction alone" (`main.tex:101–103`).
- **Fix:** WORDING plus CPU-ONLY. Settling it NEEDS NEW COMPUTE: run J-R1 at 5e-6 on H200 for seeds 1101–1106.

**7. MAJOR: external validity.**
- **Evidence:**
  - one model at 1.5B;
  - 3.2e7 tokens;
  - pretraining data is WikiText-103 only, and that stage alone costs 11.85 pp of GSM8K;
  - GSM8K is used for SFT, RL and the primary test;
  - one schedule realization, whose file is not in the repository.
- **Defended?** Yes, in Limitations (`main.tex:114,116`).
- **Fix:** NEEDS NEW COMPUTE (a second model family or size, a second reasoning domain, and at least two schedules).

**8. MINOR: wording in the Power item.** The five problems listed in A2, at `main.tex:113`. Fix: WORDING.

**9. MINOR: multiplicity and the status of the p values.**
- **Evidence:** At n = 6, neither confirmatory exact p can ever pass a Bonferroni correction across the two (0.03125 > 0.025), which is a design flaw. The t-based inference does survive it: 97.5% intervals of [+0.98, +4.84] for Exp 03 and [+6.87, +13.37] for Exp 08, with paired t p = 0.005 and 0.0002.
- **Fix:** WORDING plus CPU-ONLY.

**10. MINOR: contamination and the base model.**
- **Evidence:** The contamination audit is lexical only. The base scores 60.58 on GSM8K zero-shot. From memory, Qwen reports about 68.5% few-shot. Its rambling outputs suggest "gain over base" (criterion 1) is largely prompt and format adaptation.
- **Defended?** Partly, at `main.tex:39`.
- **Fix:** WORDING. Testing it NEEDS NEW COMPUTE (a few-shot base evaluation, or a GSM1k-style held-out set).

**11. MINOR: unreported asymmetries in the ordering experiments.**
- **Evidence:**
  - stage_sorted was never run at 1e-6;
  - staged got about 37% fewer informative RL groups (about 750–830 against about 1,200) and about 8% fewer RL steps;
  - the Exp 10 Part B interleaved arm charged 31.0–32.4M tokens against staged's 27.2M, yet the paper says this is "not reported" (`main.tex:41`).

  These cut in favor of staging, but they should be stated.
- **Fix:** WORDING plus CPU-ONLY.

**12. MINOR: the preference metric.**
- **Evidence:** Unnormalized preference accuracy is below 50% for every model, which signals a length bias. The stored normalized metric shows J-R1 +1.39 [+1.03, +1.75] over base and +1.28 over sequential, 6/6. "Minimal" still holds, but both metrics should be reported (`main.tex:87`).
- **Fix:** WORDING.

## 4. Replacement text (old → new)

**Title (`main.tex:10`)**
- Old: `Staged Post-Training Still Wins in Short Continual Training: A Pre-Registered, Work-Matched Negative Result for Joint PT+SFT+DPO+RL on Qwen2.5-1.5B`
- New: `Joint PT+SFT+DPO+RL Training Does Not Beat Staged Post-Training in Short Continual Training: A Pre-Registered Negative Result on Qwen2.5-1.5B`

**Abstract claim sentences (`main.tex:18`)**

A1.
- Old: `…beats the pre-registered sequential baseline on GSM8K ($+2.91$\pp\ci{+1.34}{+4.47}, 6/6 seeds, exact sign-flip $p=0.03125$).`
- New: `…beats the pre-registered sequential baseline on GSM8K ($+2.91$\pp\ci{+1.34}{+4.47}, 6/6 seeds, exact sign-flip $p=0.03125$), although within the same work budget it took about 2.8 times as many RL optimizer steps (392 vs.\ 138).`

A2.
- Old: `the J-R1 advantage keeps its direction, at $+3.71$\pp\ci{+0.43}{+7.00} (5/6 seeds, $p=0.094$).`
- New: `the J-R1 advantage keeps its direction, at $+3.71$\pp\ci{+0.43}{+7.00} (5/6 seeds, $p=0.094$); the interval would include zero under any H200 penalty above 0.43\pp, and the two H200 anchors measured 1.44 and 2.88\pp.`

A3.
- Old: `Among the six methods, J-R1 is also the only one whose mean ARC-Easy falls below the base model.`
- New: `Among the six methods, J-R1 is also the only one whose mean length-normalized ARC-Easy falls below the base model (unnormalized: $+0.16$\pp\ci{-0.46}{+0.79}); no method loses MMLU, the pre-registered primary retention metric.`

A4.
- Old: `at a cost of $3.30$\pp\ci{1.49}{5.11} ARC-Easy, ending $4.68$\pp\ below the base model on ARC-Easy.`
- New: `at a cost of $3.30$\pp\ci{1.49}{5.11} length-normalized ARC-Easy, ending $4.68$\pp\ below the base model (on the three Exp~04 seeds, where unnormalized scores are stored, the cost is $1.00$\pp\ci{-0.57}{2.56}).`

A5.
- Old: `In this regime, joint mixing is a modest retention knob, not a replacement for staged post-training.`
- New: `In this regime, no joint method beat the best staged method on GSM8K, and the retention benefit of joint mixing is small and scorer-dependent (about 1--2\pp\ of length-normalized ARC-Easy, under 1\pp\ unnormalized, none on MMLU).`

**Other edits**

E1 (`main.tex:113`).
- Old: `smaller differences cannot be resolved with this design.`
- New: `smaller differences would be detected with less than 80\% power. These are point estimates: the SD has five degrees of freedom, and its 95\% interval scales them by 0.62 to 2.45.`

E2 (`main.tex:113`).
- Old: `so $p$ values are descriptive and the intervals carry the inference.`
- New: `so $p<0.05$ requires all six seeds to agree in sign; apart from the two pre-registered confirmatory contrasts, $p$ values are descriptive and the intervals carry the inference. Bonferroni-adjusted (97.5\%) paired $t$-intervals for those two still exclude zero: \ci{+0.98}{+4.84} (Exp~03) and \ci{+6.87}{+13.37} (Exp~08).`

E3 (`main.tex:113`).
- Old: `The headline contrasts are not driven by one seed: leaving out any single seed keeps the sign of … in one of the six leave-one-out subsets.`
- New: `The headline contrasts are not driven by one seed: every leave-one-seed-out 95\% $t$-interval ($\mathrm{df}=4$) still excludes zero for the Exp~08 GSM8K contrast (lowest lower bound $+6.48$\pp), J-R1 minus sequential ($+0.76$) and J-R1 minus replay (highest upper bound $-0.35$); none of the six excludes zero for Aioli minus replay, whose sign changes in one subset.`

E4 (`main.tex:113`).
- Old: `the 90\% interval $[-2.30,+1.09]$ rules out differences larger than $2.3$\pp\ in either direction but not smaller ones.`
- New: `the 90\% interval $[-2.30,+1.09]$ rejects, each by a one-sided test at 5\%, a replay advantage above 2.30\pp\ and an Aioli advantage above 1.09\pp; this margin is read off the data, not pre-specified.`

E5 (`main.tex:61`).
- Old: `(ii) The $[0.55,0.75,0.85]$ boundaries leave only about 138 RL updates, compared with 401 in Exp~04/08.`
- New: `(ii) Matching work does not match exposure: sequential took about 138 RL optimizer steps, staged replay 127, Aioli 300 and J-R1 392 (about 370--400 in Exp~04/08), so the J-R1 advantage over sequential is confounded with RL exposure.`

E6 (`main.tex:61`).
- Old: `Aioli leads on ARC-Easy ($+1.96$\ci{+0.94}{+2.99})`
- New: `Aioli leads on length-normalized ARC-Easy ($+1.96$\ci{+0.94}{+2.99}; unnormalized $-0.08$\ci{-0.33}{+0.18})`

E7 (`main.tex:118`).
- Old: `The MATH-500 drops are unexplained.`
- New: `Retention and transfer conclusions depend on the scorer: with unnormalized ARC-Easy and the Hendrycks \texttt{is\_equiv} MATH-500 checker (both stored with every Exp~03/04/10 cell), J-R1 no longer falls below base on ARC-Easy, and Exp~03 MATH-500 drops widen from 6.3--9.2\pp\ to 8.2--16.0\pp. The RL reward and the GSM8K evaluation share one answer parser, and we report no format-compliance breakdown or continuous metric. The MATH-500 drops are unexplained.`

E8 (`main.tex:122`), two sentences in the same paragraph:
- Old: `Joint mixing bought a few points of retention.`
- New: `Joint mixing bought at most about two points of length-normalized ARC-Easy (under one point unnormalized, none on MMLU).`
- Old: `and failed ARC-Easy retention.`
- New: `and failed the pre-registered (length-normalized) ARC-Easy retention criterion.`

## 5. Venue

- As it stands, it fits a negative-results or "it didn't work" workshop: the reporting discipline is exceptional, but the scope is one 1.5B model at 32M tokens.
- After the CPU-only fixes, TMLR is the best full-paper fit, because it judges correctness and evidence rather than significance, and this paper's claims would then match its data.
- A main-track ML venue would need new compute: a second model or scale and a format-robust or continuous reasoning metric.

VERDICT: DO-NOT-MERGE
