I found no Blocker. The Exp 12 numbers are right, and SAME-HARDWARE CONFIRMED is correctly applied under the frozen rules. There are two Major fixes to make in the paper and several stale or inconsistent lines in the docs.

## 1. What I verified and how

All checks are in-snapshot, with no network; scratch files are deleted.

| Result | Check | How |
|---|---|---|
| PASS | Tests: 33 passed | `cd experiments/12_* && python3 -m pytest -q test_analyze_exp12.py` (pytest 9.0.3) |
| PASS | `analysis_output.json` and `analysis_stdout.txt` reproduce exactly | Re-ran `analyze_exp12.main()` into a scratch path and compared |
| PASS | Independent recomputation | My own code, starting from correct/n in each `jr1h200_s*/eval/full_100/summary.json`, the six `seq5e6` summaries and the Exp 03 `cell_summaries_final.json`. D = +4.511 [+1.660, +7.362], p = 0.03125, 6/6, smallest seed +0.531. δ = +0.796 [−0.315, +1.907], 90% interval [−0.075, +1.667], p = 0.15625, 5/6. C = +3.715 [+0.430, +7.000], p = 0.09375. Labels: CONFIRMED; WITHIN 2.0 PP; EQUIVALENT. SDs: J200 0.107, J100 1.038, S200 2.793 |
| PASS | t quantiles | Checked against scipy: 2.570582 and 2.015048 at df 5; the other table entries also match |
| PASS | Hash pins | Sequential summaries (SEQ_PIN), Exp 03 reference file (REF_SHA), Exp 03 `jr1.json` config (CFG_SHA), J200 summaries `14f271a9…35dd`, `analysis_output.json` `8ed8ef4b…60d3`, both wrapper scripts (`a7f94b4a…`, `6d00124f…`) |
| PASS | Paper scripts | `paper/verify_paper_numbers.py` and `paper/robustness_checks.py` outputs are byte-identical to the committed outputs |
| PASS | Robustness numbers | 98.33% interval [+0.59, +8.43]; leave-one-out lowest lower bound +0.58; t-test 80%-power MDE 3.90 (noncentral t). My own code |
| PASS | Cell integrity | `env.json` stamps 15:15:03 to 18:09:38 PST; `CELL_DONE` file contents match the table to the second; receipt timestamp ≈ start + `wall_s` + about 20 s; training 10.24 h and evaluation 4.41 h in total; status complete; resumes 0; host skampere2; H200; code commit `7556ea4` in env and receipt; config hash equals Exp 03; GSM8K n = 1,319 in all six; peak memory 34.62–35.09 GB |
| PASS | Exposure numbers | Controller actions 1,214–1,315; RL steps 379–403 (mean 392.8); PT 355, SFT 312, DPO 192; Exp 03 J-R1 RL 392; 66 files, 36 summaries |
| PASS | Each evaluation scored its own model | Six distinct checkpoint fingerprints, and each summary's recorded seed and exposure equal its receipt |
| PASS | Stopping rule | Every completion stamp inside the committed files is ≤ 21:09:56 PST 12-21, before the 07:15 bound |
| NOT CHECKED | Items outside the snapshot | `CELL_DONE` file-time epochs; commits `206853f`, `7556ea4`, `befc55f`; chain and watcher logs; guard-test REFUSED exits; `data_check.json`; host `stat` output. The logs are uncommitted by design. The outage story is only internally consistent (see minor finding 5) |
| PASS | Reproduction commands | All run from the repository root. Note: the default `analyze_exp12.py` call overwrites the committed `analysis_output.json`, byte-identically here |

## 2. Task A findings

**Blocker:** none.

**Major 1: the exposure caveat quotes the wrong comparator for the Exp 12 contrast.**
- Where: `paper/main.tex:119`, `results.md:76`, `latex/results/12_*.tex:54`.
- Evidence: Exp 12 subtracts the Exp 10 `seq5e6` cells. Their receipts (`experiments/10_*/collected/runs10/seq5e6_s*/receipt.json`) show RL optimizer steps of 164, 162, 157, 159, 168 and 167, a mean of **163**.
- The 138 used in all three places is Exp 03 sequential at lr 1e-6. The actual exposure gap is 393 vs 163 (2.4×), not 2.8×. PT is 355 vs 717 and SFT 312 vs 1,018.
- No script prints the `seq5e6` step counts (robustness_checks.py prints only their charged work), against the PREREG "Always" rule.
- Fix: quote 163, and add those counts to `robustness_checks.py`. The paper is not overclaiming here, but the comparator is wrong.

**Major 2: the paper's Methods section was not updated for a third confirmatory contrast.**
- `main.tex:44` still says "Two contrasts are pre-registered as confirmatory … Bonferroni … across the two (0.025)".
- `main.tex:116` says "Apart from the two pre-registered confirmatory contrasts", but the same bullet then splits over "three confirmatory contrasts (0.0167)".
- The denominator list on line 44 omits "Exp 12: 6/6".
- The hardware sentence on line 40 says shared H200 only "in Exp 10".
- Fix: replacement texts 1–4 below.

**Minor findings**

1. **`experiments/README.md:5` is stale.** It still says Exp 12 "is **RUNNING**" and "Experiments 00–10 are COMPLETE". Its headline keeps the Exp 10 "interval not interpreted" J-R1 wording and points to Exp 09 "for the current verdict". Line 30 of the same file says Exp 12 is Complete and CONFIRMED.
2. **Other stale records.**
   - `docs/agent-docs/overview.md:27` lists the paper as v3.4 and has no Exp 12 row.
   - `experiments/09_*/results.md:6`, which is the verdict record, has no Exp 12 update; its latest line cites v3.3 and Exp 10's direction-only result.
3. **The paper's ARC-Easy story was not updated.**
   - `main.tex:104` keeps the cross-hardware −2.94 "consistent with its Exp 03 retention failure" with no cross-hardware tag.
   - The paper never says that J-R1's own H200 ARC-Easy mean (72.33) is above base (71.59), while on H100 it was 70.54. `results.md:59` does say the sign "is not stable across the two stacks".
   - Criterion (3) would still narrowly fail on H200: the lower bound is 70.51 − 71.59 = −1.08 against the −1.0 threshold. So "failed criterion (3)" survives, but "mean below base" depends on the hardware.
4. **Two wording issues.**
   - `main.tex:112` calls the drift "upward on H200", but p = 0.156 and the interval includes 0.
   - The abstract (line 18) says Exp 12 "removes that caveat for the J-R1 contrast (Part A)". Part A's +3.71 is still cross-hardware; Exp 12 replaces it with a new contrast.
5. **Watcher exit codes conflict.** `RUNS.md:17` says the 16-hour bound gives exit 3. `RUNS.md:41`, `results.md:71` and `CKPT:16` all say the watcher "exited 4" at the 07:15 bound. Either `watch2.sh` changed its codes without this being documented, or the text is wrong.
6. **Two thresholds are weakly tested.** In `test_analyze_exp12.py:116-119`:
   - Replacing the 90% t value with the 95% one still passes all 33 tests.
   - So does setting the 2.0 pp drift threshold anywhere in roughly (1.0, 3.0).

   The primary-rule tests are good: a sign error, a wrong t value at df 5, a five-of-six case and an all-positive-but-wide-interval case each fail as they should. Add one test that pins the 90% interval bounds and one at a mean of 2.1.
7. **Do not delete the checkpoints yet.** `CKPT:28` plans to delete them now. Keep them until the seed-spread anomaly below is checked item by item.

## 3. Task B: the strict-advisor attack

**WOULD IT PASS? CONDITIONAL.**
The label follows the frozen rule exactly. The claim is mostly calibrated: the paper discloses the minimum attainable p, the +0.53 pp margin, leave-one-out intervals, power and Bonferroni. But "confirms the advantage" needs the exposure qualifier next to it, and the seed-spread anomaly needs an explanation.

**Single most damaging objection:** what Exp 12 confirms is the J-R1 pipeline at matched work, not that adaptive joint mixing helps. J-R1 got 2.4× the RL steps of its real comparator, and staged replay beat J-R1 with the fewest RL steps. The paper defends this only partly: `main.tex:61` (ii) and `main.tex:119` acknowledge the confound, but use the wrong count, and the abstract's Exp 12 sentence carries no exposure caveat.

Ranked attacks:

| # | Attack | Evidence in the repository | Paper's defense | Severity |
|---|---|---|---|---|
| 1 | Exposure confound | 393 vs 163 RL steps; SFT 312 vs 1,018 | Partial: lines 61, 119; wrong number (Major 1) | High |
| 2 | The gate is fragile | p is at its n = 6 minimum. Seed 1105 wins by 7 of 1,319 items. Item-level noise is outside the seed intervals (line 125, binomial SE 1.35 pp). The exact p fails a three-way Bonferroni | Yes: lines 110, 116, 118 | Medium |
| 3 | J-R1's H200 spread is implausibly small | GSM8K SD 0.11 pp. P(sample SD ≤ 0.11 \| true SD 1.04) ≈ 3.4×10⁻⁵, and 1.2×10⁻³ even at a true SD of 0.5. The seeds really did change the runs: different fingerprints and exposures, MATH-500 178–201/500, ARC-Easy 1,658–1,783, 256-item learning-curve GSM8K 162–172. If that subset comes from the test split (Exp 03 `PLAN.md:83` suggests a sealed GSM8K subset), the other ~1,063 items vary 671–682 with r = −0.94 against it. Because J200 is nearly constant, D amounts to six sequential scores compared with a near-constant 63.99 | Only reports the SD; `results.md:65` says "not investigated" | Medium |
| 4 | "Same stack" is not concurrent | No sequential anchor was re-run beside Exp 12. The sequential cells ran on GPU 4 a week earlier; J-R1 ran three at a time on GPU 1 | Yes: line 119 | Low–Medium |
| 5 | Measurement is in-distribution | Training uses GSM8K's train split, and the extra RL steps target the metric. The MATH-500 D, +2.27 [−0.36, +4.90], does not confirm transfer | Yes: "Scale and regime" bullet | Medium |
| 6 | Multiplicity is stated inconsistently | Methods says two confirmatory contrasts; Limitations says three | Partial (Major 2) | Low–Medium |
| 7 | "Equivalent within ±2 pp" at n = 6 | Valid two one-sided tests, but the margin exceeds D's lower bound (1.66), and δ applies to J-R1 only | Yes: line 102, "does not transfer" | Low |
| 8 | The follow-up was chosen after a promising result | Only the treatment arm was re-run; the comparator was reused | Rules frozen first: line 110 | Low |

## 3b. Task C: Reviewer 2

**WOULD IT PASS? NO** at a top ML venue.
The negative result is careful, but it covers one 1.5B model in a short continual regime, n = 3 to 6, with confounds the paper itself lists. It fits TMLR or a workshop better.

- **Summary:** a pre-registered, work-matched comparison of four-objective joint training against staged post-training on Qwen2.5-1.5B. Staging beats interleaving the same microbatches by about 10 pp GSM8K. J-R1 beats lr-matched sequential, now on the same hardware, but loses to staged replay. Retention benefits are small and depend on the scorer.
- **Weaknesses:** one narrow regime; tiny n with p at its minimum; learning rate, exposure and hardware confounds; under-tuned controllers (Aioli near uniform; J-R1's retention guard inactive); only greedy exact-match scoring; very dense presentation.
- **Rating:** 4/10. **Confidence:** 4/5.
- **Five most likely rejection reasons:**
  1. Limited scope and significance: the paper concedes that the strong hypothesis is about from-scratch training at scale.
  2. Underpowered and fragile statistics.
  3. Unresolved learning-rate and exposure confounds.
  4. The joint baselines may be weak, because their controllers are untuned.
  5. Weak measurement validity: format adaptation, scorer dependence, no item-level uncertainty.

## 4. Replacement text

1. `main.tex:44`
   - Old: "Two contrasts are pre-registered as confirmatory: $\text{jr1}-\text{sequential}$ GSM8K (Exp~03, $n=6$) and $\text{stage\_sorted}-\text{interleaved}$ GSM8K (Exp~08, pooled $n=6$, of which three seeds were already observed in Exp~04). At $n=6$ the smallest attainable two-sided exact $p$ is $0.03125$, which would not survive a Bonferroni correction across the two ($0.025$)."
   - New: "Three contrasts are pre-registered as confirmatory: $\text{jr1}-\text{sequential}$ GSM8K (Exp~03, $n=6$), $\text{stage\_sorted}-\text{interleaved}$ GSM8K (Exp~08, pooled $n=6$, of which three seeds were already observed in Exp~04) and the same-hardware $\text{jr1}-\text{sequential}_{5\text{e-}6}$ GSM8K (Exp~12, $n=6$). At $n=6$ the smallest attainable two-sided exact $p$ is $0.03125$, which would not survive a Bonferroni correction across two ($0.025$) or three ($0.0167$) contrasts."
2. `main.tex:44`
   - Old: "Exp~10: 11/11, with a pre-registered 2.0\pp\ hardware-drift rule, \S\ref{sec:exp10})"
   - New: "Exp~10: 11/11, with a pre-registered 2.0\pp\ hardware-drift rule; Exp~12: 6/6; \S\ref{sec:exp10})"
3. `main.tex:40`
   - Old: "and a shared NVIDIA H200 (cells start only with $\ge45$\,GiB free) in Exp~10 (\S\ref{sec:exp10})."
   - New: "and a shared NVIDIA H200 (cells start only with $\ge45$\,GiB free) in Exps~10 and 12, where the six Exp~12 cells ran three at a time on one GPU (\S\ref{sec:exp10})."
4. `main.tex:116`
   - Old: "Apart from the two pre-registered confirmatory contrasts, $p$ values are therefore descriptive"
   - New: "Apart from the three pre-registered confirmatory contrasts (Exps~03, 08 and 12), $p$ values are therefore descriptive"
5. `main.tex:119`
   - Old: "(J-R1 realized 393 RL optimizer steps on H200, as on H100)."
   - New: "(on H200, J-R1 realized 393 RL optimizer steps, as on H100, against 163 for the lr-matched sequential cells of Exp~10)."
6. `main.tex:18` (abstract)
   - Old: "and confirms the advantage: $+4.51$\pp\ci{+1.66}{+7.36} on GSM8K (6/6 seeds, exact sign-flip $p=0.03125$);"
   - New: "and confirms the advantage: $+4.51$\pp\ci{+1.66}{+7.36} on GSM8K (6/6 seeds, exact sign-flip $p=0.03125$, the minimum attainable at $n=6$; closest seed $+0.53$\pp), with J-R1 again taking about 2.4 times as many RL optimizer steps (393 vs.\ 163);"
7. `main.tex:112`
   - Old: "the six-seed J-R1 drift ($+0.80$\pp, upward on H200) means"
   - New: "the six-seed J-R1 drift ($+0.80$\pp\ci{-0.32}{+1.91}, not distinguishable from zero) means"
8. `main.tex:104`
   - Old: "On ARC-Easy, J-R1 trails lr-matched sequential by $2.94$\pp\ (difference $-2.94$\ci{-5.35}{-0.53}, 1/6 seeds positive), consistent with its Exp~03 retention failure."
   - New: "On ARC-Easy, J-R1 trails lr-matched sequential by $2.94$\pp\ cross-hardware (difference $-2.94$\ci{-5.35}{-0.53}, 1/6 seeds positive), but by only $1.15$\pp\ci{-3.35}{+1.05} on the same hardware (Exp~12, below)."
9. `main.tex:110`, a sentence inserted after "worse in 6/6 seeds)."
   - New: "J-R1's own mean ARC-Easy on H200 (72.33) is above base (71.59), whereas on H100 it was below base (70.54), so the sign of its ARC-Easy shortfall against base is not stable across the two stacks (drift $+1.79$\ci{-1.35}{+4.93})."
10. `experiments/README.md:5`
    - Old: "**Exp 12** ([…](…/PREREG.md)) is **RUNNING** (PREREG frozen 12-21-2026): it re-trains the six J-R1 cells on the same SNAP H200 stack as Exp 10's `sequential` cells to test whether the J-R1 advantage over lr-matched sequential survives a same-hardware contrast."
    - New: "**Exp 12** ([…](…/results.md)) is **COMPLETE** (`6/6`): SAME-HARDWARE CONFIRMED, J-R1 minus lr-matched `sequential` on the same H200 stack `+4.51 pp [+1.66, +7.36]` GSM8K (`6/6`, `p=0.03125`; closest seed `+0.53 pp`)."
    - Also change "Experiments 00–10 are" to "Experiments 00–10 and 12 are".

No Blocker was found; the two Majors and the stale documents should be fixed in the follow-up commit.

VERDICT: MERGE
