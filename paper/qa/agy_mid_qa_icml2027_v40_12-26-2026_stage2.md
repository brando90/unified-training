**TLDR-start:** [unified-training: stage-2 mid-QA audit of Draft v4.0 + Exp 17] Perform an adversarial International Conference on Machine Learning (ICML) 2027 Area Chair (AC) Stage 2 Medium Quality Assurance (Mid QA) audit of Draft v4.0 (`paper/main.tex`) against `paper/verify_paper_numbers_output.txt` and `experiments/17_math500_drop_mechanism_audit_start_26Dec2026/` (`PREREG.md`, `analyze_math500_drop.py`, `results.md`), verifying numeric accuracy, sign conventions, mathematical/code soundness, honest 1–10 scores, must-fix gaps, and an overall verdict.


## Overall Verdict: **`PASS-WITH-MINOR`**

- **Part (A) Numeric Parity & Sign Conventions:** **`PASS-WITH-MINOR`** — **0 numeric mismatches** across every number in Draft v4.0 ([main.tex](file:///Users/brandomiranda/unified-training/paper/main.tex)) covered by [verify_paper_numbers_output.txt](file:///Users/brandomiranda/unified-training/paper/verify_paper_numbers_output.txt); **1 real sign-convention bug** (a positive point estimate attached to a negative-centered 95% confidence interval (CI) so the point estimate falls outside its own interval) and **2 double-negative prose phrasing glitches**.
- **Part (B) Exp 17 (`experiments/17_math500_drop_mechanism_audit_start_26Dec2026`) Soundness:** **`PASS-WITH-MINOR`** — directional conclusions, net item-flip arithmetic, and statistical primitives are exact, but **4 concrete analytical/code/pre-registration gaps** must be fixed on central processing unit (CPU) before locking the manuscript.
- **Part (C) ICML 2027 Readiness:** **`5.0 / 10` TODAY** (Borderline Reject) $\rightarrow$ **`7.5 / 10` POST Exps 14+15+16** (Solid Accept) $\rightarrow$ **`2.5 / 10` TODAY / `4.5 / 10` POST Exps 14+15+16** for Best Paper / Award.

---

## (A) Number-by-Number & Sign-Convention Audit of Draft v4.0

### 1. Coverage & Numeric Parity (`0` errors)
Every overlapping value in [main.tex](file:///Users/brandomiranda/unified-training/paper/main.tex) matches [verify_paper_numbers_output.txt](file:///Users/brandomiranda/unified-training/paper/verify_paper_numbers_output.txt) to reported precision:

| Paper Section / Table | Checked Against `verify_paper_numbers_output.txt` | Numeric Errors |
|---|---|---:|
| Abstract | Exp 03 contrasts (via Exp 13 C3–C5), Exp 08 pooled & fresh, Exp 10 Part B, Exp 12 primary & drift, Exp 13 C1/C5/bootstrap, Exp 17 ranges | **0** |
| §1 Intro | High-level counts (`53/53`, `52`, `43/43`) | **0** |
| Table 1 & §4.1 (Exp 03) | MATH-500 means (Exp 17 block), J-R1 Grade School Math 8K (GSM8K) mean/CI (Exp 12 block), GSM8K contrasts C3–C6 & base diffs C7 (Exp 13 block). *(Other Table 1 cols verified externally by `verify_verdict.py`.)* | **0** |
| §4.2 & Fig. 1 (Exp 04/08) | Pooled `n=6` GSM8K (`+10.12 [+7.48, +12.76]`, fresh `+9.91 [+0.92, +18.89]`), MATH-500 (`+8.37`), Massive Multitask Language Understanding (MMLU; `-0.18`), AI2 Reasoning Challenge Easy (ARC-Easy; `-3.30`, arm means `66.91`/`70.21`, vs-base `-4.68`/`-1.38`) | **0** |
| Table 2 & §4.3 (Exp 07) | Exp 08 pooled `joint_prefix_rl_tail - stage_sorted` (`-1.25`, ARC-Easy `-4.31` vs staged / `-8.99` vs base); Exp 04 MATH-500 (`36.07`, `43.60`). *(Exp 07 `n=3` rows verified externally.)* | **0** |
| §4.4 (Retention / Prefs) | MATH-500 drops (`6.27–9.23` percentage points (pp) `math-verify`, `8.20–16.03` pp Hendrycks); preference ranges (`47.67–48.90%`, base `47.56%`, Exp 03 `47.67–48.10%`); controller direct preference optimization (DPO) loss (`0.640` / `0.646` vs `0.692`) | **0** |
| Table 3 & §4.5 (Exps 10 & 12) | All 3 H200 arm rows, anchors (`-1.44`, `-2.88`), H10-A1 (`+3.71`, `+5.24`, `+5.12`, `+4.33`, `+5.85`, `+0.81`, ARC-Easy `-2.94`), H10-B1 (`+7.51`, `+2.83`, `+5.47`, `0.00`, `-8.01`), Exp 12 primary (`+4.51 [+1.66, +7.36]`, `p=0.03125`, standard deviation (SD) `0.11`/`1.04`/`2.79`, range `+0.53`–`+6.90`), drift (`+0.80 [-0.32, +1.91]`, 90% `[-0.08, +1.67]`), secondary D & ARC-Easy drift (`+1.79`). *(WikiText secondary NLL verified externally by `analyze_exp10_secondary.py`.)* | **0** |
| Table 4 & §4.6 (Exp 13) | All 6 rows C1–C6 (verdicts, strict exact match (EM), lenient, `k=8` pass-rate, $-\mathrm{NLL}_{\mathrm{tok}}$, exact `p`), C1 bootstrap (`n=1,319`), C7 format ratios (`0.304`, `0.441`), M4 8-shot base (`864/1,319 = 65.50%`, `887/1,319 = 67.25%`). | **0** |
| Table 5 & §4.7 (Exp 17) | All 9 rows (`math-verify`, lenient `####`, `\boxed{}`, `####` w/o box, trunc, mean tok, lost/boxed-wrong) and all 5 Exp 04 paired contrasts + CIs | **0** |
| §5 Limitations & §6 Conclusion | Hendrycks contrasts (`-1.77` $\to$ `-6.07` pp; Exp 04 `+7.53` $\to$ `+6.67` pp), repeated headline numbers | **0** |

### 2. Sign-Convention & Precision Defects Found in Draft v4.0
1. **Real sign-convention bug (§4.5, Part A paragraph):**
   > *"On ARC-Easy, J-R1 trails lr-matched sequential by 2.94 pp cross-hardware (difference $-2.94$ $[-5.35, -0.53]$, 1/6 seeds positive), ... **but by only $1.15$ pp $[-3.35, +1.05]$ on the same hardware**"*
   - `+1.15` is placed **outside its own 95% CI `[-3.35, +1.05]`** (midpoint `-1.15`). Fix to: `by only 1.15 pp (difference -1.15 [-3.35, +1.05])`.
2. **Double-negative prose glitches (minor):**
   - §4.1: *"J-R1 **trails** staged replay by **$-2.14$** $[-3.43, -0.84]$ ... and aioli by **$-1.53$** $[-3.25, +0.19]$."* Should be `trails by 2.14 pp (difference -2.14 [-3.43, -0.84])`.
   - §4.2: *"but ARC-Easy **drops $-3.30$** $[-5.11, -1.49]$."* Should be `drops by 3.30 pp (difference -3.30 [-5.11, -1.49])`.
3. **Check on $-\mathrm{NLL}_{\mathrm{tok}}$ sign convention (Table 4 / §4.6 / Abstract / Conclusion):** **Clean and internally consistent.** Higher $-\mathrm{NLL}_{\mathrm{tok}}$ = better (lower negative log-likelihood (NLL)); C1 `-0.464` nats correctly means `stage_sorted` has `+0.464` nats higher/worse NLL than `interleaved`, C4 `+0.090` and C5 `+0.087` mean `replay` has worse NLL than `jr1`/`aioli`, and C3 `+0.020` means `jr1` improves both accuracy and NLL over `sequential`. Note that for C1 $-\mathrm{NLL}_{\mathrm{tok}}$ (`-0.464 [-0.571, -0.357]`), `verify_paper_numbers_output.txt` prints `p=0.03125` only once at line end (strict EM), though `|-0.464| > 2.04 * SD (~0.21)` mathematically forces 6/6 seeds negative and hence `p = 0.03125` for $-\mathrm{NLL}_{\mathrm{tok}}$ as well.
4. **Minor precision slip:** Abstract & §4.7 state completions shrink `43%` (`698 -> 379–397` tokens); exact shrinkage spans `43.1%–45.7%` (mean `44.0%`). Better written `43--46%`.

---

## (B) Mathematical & Code Audit of Exp 17 (`experiments/17_math500_drop_mechanism_audit_start_26Dec2026`)

Reviewed [PREREG.md](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/PREREG.md), [analyze_math500_drop.py](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/analyze_math500_drop.py), and [results.md](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/results.md).

### What Is Verified Sound
- **Statistical primitives:** `T_CRIT_95`, `_ci95` (sample SD, `ddof=1`), and `_signflip_p` (exact $2^n$ enumeration) in [analyze_math500_drop.py](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/analyze_math500_drop.py#L20-L224) are bug-free.
- **Net flip identity:** `(Gained - Lost) / 5 == trained_acc - 45.20` holds to rounding (`<= 0.01` pp) across all 8 trained arms in [results.md](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/results.md#L12-L19).
- **Headline refutations hold:** Truncation (`7.47–9.20%` vs base `9.80%`) is cleanly refuted, and lenient `####` rescue adds `<= +0.53` pp on top of `math-verify`.

### 4 Concrete Flaws / Bugs an Adversarial Area Chair Will Attack

1. **First clause of pre-registered H17-3 was NEVER computed in code (`gained_boxed_nontrunc` missing) — bidirectional churn confounds the "60–70% of regressions" claim:**
   - [PREREG.md](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/PREREG.md#L15) specifies: *"Even among non-truncated items with valid `\boxed{}` answers, `base ✓ -> trained ✗` exceeds `base ✗ -> trained ✓`"*.
   - Yet [analyze_math500_drop.py](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/analyze_math500_drop.py#L163-L178) only breaks down `b_ok_t_bad` (`lost_boxed_nontrunc_wrong`); inside `elif (not b_mv) and c_mv:` it records only total `b_bad_t_ok`, **never** `gained_boxed_nontrunc` or conditional accuracy `P(correct | boxed & non-trunc)`.
   - Why this matters mathematically: even `exp04_stage_sorted` (nearly tied with base, net `-8.0` items) has `51.0` `boxed_wrong` losses (`72.5%` of its `70.3` losses!) offset by `62.3` gains! Reporting only `boxed_wrong / Lost = 60–70%` measures **gross churn**, not the **net** drop (`Lost - Gained = 31.3–46.2` items). In fact, for `exp03_aioli`, `math_verify / has_boxed = 38.93 / 77.07 = 50.5%` vs base `45.20 / 88.20 = 51.2%` — suggesting a huge share of the net drop could be `\boxed{}` omission rather than lower conditional accuracy among boxed outputs! Without computing `P(correct | boxed & non-trunc)` and net `(gained - lost)` inside each stratum, H17-3 clause 1 is unverified.

2. **`math-verify` vs. Hendrycks `####` pre-rescue is hidden:**
   - Look at the `math-verify - Hendrycks` gap in [results.md](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/results.md#L11-L19): `base = +4.80 pp`, `sequential = +7.30 pp`, `aioli = +6.73 pp`, **jumping to `+11.60 pp` on `jr1` (`+6.80 pp` extra gap!) and `+10.40 pp` on `smooth_joint`**, tracking `h4_nobox` almost 1-to-1!
   - Why? Because `math-verify` *already* extracts non-`\boxed{}` answers (including after `####`), whereas Hendrycks `is_equiv` requires `\boxed{}`. Because [analyze_math500_drop.py](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/analyze_math500_drop.py#L146-L154) never counts `c_mv and is_hash4 and not is_boxed`, claiming *"lenient `####` rescues `<= +0.53 pp`"* omits that `math-verify` **already rescued ~5–7 pp** of `####` bleed-through (explaining why Hendrycks drops `16.03 pp` on `jr1` while `math-verify` drops `9.23 pp`).

3. **Non-disjoint triple in `results.md` + unexplained `~15%` "neither `\boxed{}` nor `####` nor truncated" bucket on low-LR arms:**
   - In [results.md](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/results.md#L12-L19), `Lost vs Base (no_box / trunc / boxed_wrong)` sums to **more than `Lost`** on every row (e.g., `sequential`: `27.0 + 4.0 + 64.5 = 95.5 > 91.8`) because `lost_no_boxed` and `lost_truncated` heavily overlap (`~95–100%` of truncated losses also lack `\boxed{}`). `Table 5` in `main.tex` safely drops `no_box`/`trunc`, but `results.md` should display a disjoint partition (`trunc` / `nontrunc_no_box` / `boxed_nontrunc_wrong` / `boxed_trunc`).
   - Worse, on low-learning-rate (`1e-6`) arms (`sequential`, `fixed_joint`, `aioli`), `\boxed{}` drops `11.1–11.3 pp` (`88.20% -> ~77.1%`) despite `<1.3%` `####` and *lower* truncation (`~7.6%` vs `9.8%`). That leaves **`~15%` of completions (`~75` items/cell, vs `2%` in base)** that are **neither `\boxed{}`, nor `####`, nor truncated** — completely unaddressed in §4.7 and `results.md`!

4. **Pre-registered H17-1 verdict softened + minor parser edge cases:**
   - [PREREG.md](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/PREREG.md#L13) requires **`>= 5/6` Exp 03 arms** with `h4_nobox >= +5.0 pp` **AND** **`>= 3.0 pp` lenient rescue**. **Both prongs failed** (`3/6` arms and `<= +0.53 pp`), yet [results.md](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/results.md#L23) grades H17-1 as `PARTIALLY SUPPORTED`. Under strict pre-registration discipline, H17-1 is **FAILED/REFUTED as the primary mechanism** (while noting secondary `####` bleed-through specifically on the three `5e-6` arms).
   - Minor code edge cases in [analyze_math500_drop.py](file:///Users/brandomiranda/unified-training/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/analyze_math500_drop.py#L53-L132): (i) `is_boxed` uses `("\\boxed{" in text)` (counts unclosed/empty `\boxed{`); (ii) `"####" in text` matches Markdown `#### ` headings (explaining `base hash4 = 0.20%`); (iii) `mv_parse(f"\\boxed{{{cand}}}")` can break if `cand` contains `$` or `\boxed{}`; (iv) `by_subject_acc` and `parse_fail_rate` are computed but never reported; (v) Exp 17 omits Exp 08's 3 fresh seeds (`n=3` descriptive for the Exp 04 recovery).

---

## (C) Brutally Honest ICML 2027 Area Chair Scores (1–10) & Must-Fix Gaps

*Calibration: `5 = Borderline Reject`, `6 = Weak Accept`, `7 = Solid Accept`, `8 = Strong Accept / Spotlight`, `9–10 = Oral / Best Paper`.*

| Target | Score (1–10) | AC Assessment |
|---|---:|---|
| **ICML 2027 Main Track — TODAY (Draft v4.0 + Exp 17)** | **5.0 / 10** *(Borderline Reject)* | Exceptional pre-registration, hash-pinned reproducibility, and honest statistics, **but** a ruthless ICML committee will reject on four grounds: (1) **single 1.5B model (`Qwen2.5-1.5B`)** in a tiny continual-training regime where **8-shot untouched base (`65.50%`) beats every Exp 03 trained arm (`<= 65.33%`)** and every Exp 03 arm loses `6.3–9.2 pp` on MATH-500; (2) **unmatched `2.4x` reinforcement learning (RL) exposure** in Exp 03/12 (`393` vs `163` steps) and **cross-hardware/unreliable `n=3`** Exp 10 Part B (never running `stage_sorted` at `1e-6`, conditional on one un-committed microbatch schedule); (3) **correlational mechanisms** (Exp 07 confounds order with learning rate (lr); Exp 13 Kullback–Leibler (KL)-free rationale-NLL reversal is *post hoc* without KL/entropy controls; Exp 17 lacks net conditional-accuracy stratification); (4) **universal title overclaim** (*"No Joint ... Method Beats..."*) when Aioli collapsed to near-uniform weights, J-R1's guard never fired, and DPO moved preferences `<1.4 pp`. |
| **ICML 2027 Main Track — POST Exps 14 + 15 + 16** | **7.5 / 10** *(Solid Accept)* | Assuming Exps 14 (same-hardware lr-matched both arms + schedule replication), 15 (second model family and/or larger scale), and 16 (causal within-RL lr decay + KL-anchoring ablations isolating NLL reversal and MATH-500 degradation) succeed cleanly: every fatal generality, confound, and mechanism critique is closed. Upgrades the paper from a single-model negative case study to a general, causal empirical finding with benchmark-grade rigor. |
| **Best Paper / Award (Oral / Outstanding)** | **2.5 / 10 TODAY** / **4.5 / 10 POST Exps 14–16** | Below Award bar. An ICML Best Paper on joint vs. staged post-training requires either from-scratch training at reasoning-emergence scale, multi-billion-token regimes that beat strong few-shot/instruct baselines on multiple out-of-distribution (OOD) reasoning suites (MATH-500, AIME, GPQA), or a new algorithm/scaling law derived from the causal mechanism that breaks the Pareto frontier across scales. Realistic ceiling post Exps 14–16 is **Spotlight (~7.5–8.0)** if Exp 16 yields a clean KL/lr fix that eliminates both NLL reversal and MATH-500 loss across families. |

---

## Remaining Must-Fix Gaps (Prioritized)

1. **`[p 10/10]` Fix Exp 17 (`analyze_math500_drop.py` + `results.md` + §4.7) on CPU (0 GPU-hours):**
   - Compute `gained_boxed_nontrunc`, conditional accuracy `P(correct | boxed & non-trunc)`, `P(c_mv | hash4 & not boxed)` (to quantify `math-verify` pre-rescue vs Hendrycks), and net `(gained - lost)` per disjoint stratum (`trunc`, `nontrunc_no_box_hash4`, `nontrunc_no_box_plain`, `boxed_nontrunc`).
   - Explain the `~15%` non-boxed, non-`####`, non-truncated bucket on low-LR arms; test whether `lost_boxed_nontrunc_wrong` items specifically show larger length drops than retained/gained items (to support the compression link).
   - Align the H17-1 verdict in `results.md` strictly with `PREREG.md` (FAILED pre-registered primary-mechanism criteria; secondary bleed-through on `5e-6` arms), replace overlapping `no_box / trunc / boxed_wrong` with disjoint counts, and tighten `is_boxed` / `####` regexes.
2. **`[p 10/10]` Fix Draft v4.0 prose sign-convention bugs (`main.tex`):**
   - §4.5: change `by only $1.15$\pp\ci{-3.35}{+1.05}` $\to$ `by only 1.15 pp (difference -1.15 [-3.35, +1.05])`.
   - §4.1 & §4.2: remove double negatives (`trails ... by -2.14` / `drops -3.30`); tighten `43%` $\to$ `43--46%`.
3. **`[p 9/10]` Complete Exps 14 + 15 + 16 before ICML submission:**
   - **Exp 14:** Same-hardware `stage_sorted` vs `interleaved` at matched `1e-6` and `5e-6`, `n=6`, and commit the microbatch schedule file(s) to Git.
   - **Exp 15:** Second model family and/or 7B–8B scale (and ideally confirm training beats 8-shot base so the regime is indisputably non-degenerate).
   - **Exp 16:** Causal within-RL lr decay + KL-anchoring ablation (logging KL and policy entropy) to prove whether KL eliminates both rationale-NLL reversal (`-0.464 nats`) and MATH-500 regression.
4. **`[p 8/10]` Scope the title & clean submission blockers:**
   - Soften universal title claim (*"No Joint PT+SFT+DPO+RL Method Beats..."* $\to$ *"Tested Joint PT+SFT+DPO+RL Mixtures Do Not Beat Staged Post-Training with Replay..."*) to prevent instant reviewer pushback on weak/collapsed controllers.
   - Resolve both `\todo{...}` markers (author list / advisor sign-off; scrub cluster paths for Stanford Digital Repository (SDR) deposit), convert from `article` to ICML template, and add `n=1,319` paired item-bootstrap CIs beyond C1 (at least C3–C6).

**TLDR-end:** [unified-training: stage-2 mid-QA audit of Draft v4.0 + Exp 17] Verdict `PASS-WITH-MINOR`: Draft v4.0 has 0 numeric mismatches against `verify_paper_numbers_output.txt`, but has 1 sign-convention bug (`1.15 [-3.35, +1.05]` in §4.5), 2 double-negative phrasing glitches, and 4 CPU-fixable analytical/prereg gaps in Exp 17 (uncomputed `gained_boxed_nontrunc` for H17-3, unquantified `math-verify` pre-rescue of `####`, overlapping `no_box`/`trunc` display plus unexplained ~15% plain-text bucket, and softened H17-1 verdict). Honest ICML 2027 scores: `5.0/10` today, `7.5/10` post Exps 14+15+16, and `2.5/10` (`4.5/10` post) for Best Paper / Award.
