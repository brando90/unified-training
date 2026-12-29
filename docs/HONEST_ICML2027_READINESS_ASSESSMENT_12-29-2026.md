# Honest ICML 2027 Readiness & Award Assessment — `unified-training` (As of 12-29-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/docs/HONEST_ICML2027_READINESS_ASSESSMENT_12-29-2026.md>
**Date:** 12-29-2026 (`America/Los_Angeles`)
**Direct answer to Brando's honesty prompt:**
> *"Honestly, what is the state of this project? Do you think it's ready to be submitted (given the results, knowing the manuscript might need more work) to ICML 2027 (or its true target venue)? Or to be an award paper? Be as honest as possible."*

---

## 1. Bottom-Line Honest Verdict

*(Calibration: `4.5` = Weak Reject, `5.5` = Borderline, `6.5–7.0` = Solid Accept, `8.0+` = Spotlight/Oral, `9.0+` = Award. No ungrounded point acceptance probabilities are invented.)*

| Target | Readiness TODAY (`12-29-2026`: Exps 14 & 16 COMPLETE; Exp 15 interim `7/26`) | Readiness POST Exp 15 (`26/26` Complete, Conditional on Clean 3B + Granite Replication) | Brutal Truth |
|---|---:|---:|---|
| **ICML 2027 Main Track** | **`5.0–5.5 / 10` (Borderline — HOLD until Exp 15 finishes; Codex `5.0`, `agy` `5.2`, lead `5.5`)** | **`6.0–6.5 / 10` realistic (Borderline / Weak Accept; Codex `6.0`, `agy` `6.3`, lead `6.5`); up to `6.8–7.0 / 10` optimistic** *(or `5.0–5.5 / 10` if 3B/Granite `n=3` reverses or is noisy)* | **Meaningful jump since 12-28 (`4.5 -> 5.0–5.5/10`)** because **two of the three top empirical gaps are now addressed with complete denominators** (`Exp 14 16/16`, `Exp 16 9/9`). Still **DO NOT submit today** with single-model completed LLM evidence (`Qwen2.5-1.5B`) and `0` completed `stage_sorted` cells in Exp 15 (`7/26`). Once Exp 15 replicates cleanly (completion alone is not enough — the results must support the claims), this is a solid, publishable ICML 2027 Main Track submission. |
| **ICML 2027 Award (Oral / Outstanding Paper)** | **`1.5 / 10` (No)** | **`2.0–2.5 / 10` (No; Codex `2/10`)** | **Definitely NOT an Award paper.** Even with Exp 14 + 16 complete and Exp 15 clean, this is a disciplined negative-result + mechanism poster/accept paper, not an Award contender. |
| **True Target Venue (if submitted with completed-only Exps 03–14, 16, 17)** | **TMLR (`8.0 / 10` READY TODAY)** | **ICML 2027 Main Track or COLM 2027** | **Completed-only work today is already a very strong TMLR paper (`8.0/10`)** — pre-registered negative result, full mechanism isolation (Exps 13, 14, 16, 17), zero missing cells across 10 completed studies. For **ICML 2027 Main Track**, finish Exp 15 (`26/26`) first. |

---

## 2. What Changed Today (`12-29-2026`) — Two Major Empirical Gaps Addressed

1. **Exp 14 (`16/16` COMPLETE, `0` failed, `H100_SXM5`) addresses the hardware-drift, equal-LR, and single-schedule questions:**
   - **Temporal anchor PASS:** `anchor_stage_sorted_s1101` scores `73.84%` vs historical Exp 04 `72.55%` (`+1.29 pp <= 2.0 pp` gate).
   - **Nominal confirmatory `H14-A2` (`n=6`) CONFIRMED:** Same-hardware H100 `stage_sorted@5e-6` (`73.69%`) beats `interleaved@1e-6` (`65.29%`) by **`+8.40 pp [+7.93, +8.88]`** (`SD = 0.45 pp`, `6/6`, nominal $p = 0.03125$; MATH-500 `+6.17 pp [+4.60, +7.73]`).
   - **Second-schedule `H14-B` (`n=3`) CONFIRMED:** On `schedule_smooth_joint_9002.jsonl` (`576 PT, 256 SFT, 128 DPO, 319 RL`), `stage_sorted` beats `interleaved` by **`+9.60 pp [+5.31, +13.90]`** GSM8K (`3/3`) and **`+8.07 pp [+7.31, +8.83]`** MATH-500 (`3/3`), with mean ARC-Easy `72.26% [71.41, 73.12]` above untouched base `71.59%` (arm CI spans base; `+1.71 pp [-0.70, +4.12]`, `3/3`).
   - **Equal-LR `1e-6` `H14-A1` (`n=3`) WEAKENED\_OR\_NULL:** `+1.09 pp [-5.65, +7.83]` (`+2.65, -2.05, +2.65`, `2/3`, $p = 0.500$), an attenuated, inconclusive $n=3$ difference consistent with staging's edge depending on peak LR / cosine decay rather than holding uniformly across learning rates.
2. **Exp 16 (`9/9` COMPLETE, `0` failed, `H100_SXM5`) addresses the causal within-RL LR & KL-anchoring mechanism questions:**
   - **`H16-2` (`beta_KL = 0.02`) CAUSAL NLL-DRIFT RESCUE MET:** Gold-rationale $-\mathrm{NLL}_{\mathrm{tok}}$ improves **`+0.349 nats [+0.262, +0.435]`** (`3/3`, `M1` `1.10 -> 0.75` nats), `k1` KL drops `-0.149 [-0.249, -0.048]` (`3/3`), and GSM8K stays within `2.0 pp` in `3/3` seeds (`73.64%`, `-0.45 pp [-3.72, +2.81]`). (Pre-registered ARC-Easy Pareto bonus not met: `+2.08 pp [-3.64, +7.79]`, `3/3` positive but only `1/3 >= +1.5 pp`.)
   - **Striking exploratory finding (strictly labeled non-preregistered):** `stage_sorted_rl_kl002` raises MATH-500 by **`+10.27 pp [+4.82, +15.72]`** (`3/3`: `54.40%, 52.40%, 55.60%`, mean **`54.13%`**, **`+8.93 pp` above untouched base `45.20%`**) — the ONLY arm in the entire repository that beats base on MATH-500.
   - **`H16-1` (`rl_const_lr`, `3/3`):** Every seed degrades (`53.60%, 0.53%, 60.88%`, paired `-20.39, -73.54, -13.34 pp`), ARC-Easy drops `-11.11 pp [-18.96, -3.27]` (`3/3`), and `M1` gold NLL explodes (`2.36–5.52` vs `1.08–1.14` nats), while the frozen $n=3$ CI rule formally scores `REFUTED_OR_INCONCLUSIVE` (`[-117.51, +45.99]`) because collapse severity varies $5.5\times$ across seeds.
3. **Manuscript Draft v5.1 (`paper/main.pdf`, official `icml2027.sty`) + Mechanism Figure 2:**
   - Exps 14 (`16/16`) and 16 (`9/9`) are now promoted into main-body §4.7 with a new publication-grade 2-panel mechanism figure ([`paper/figs/fig2_mechanism_exp14_exp16.pdf`](../paper/figs/fig2_mechanism_exp14_exp16.pdf)), strict 8-page main body, `0` overfull/undefined/Type-3/anonymity leaks, and hash-pinned `verify_paper_numbers.py` (`paper/main_preprint.pdf` preserves both untouched B5 `\todo`s).

---

## 3. Honest Remaining Weaknesses Reviewers Will Hit

1. **Exp 15 (`7/26` INTERIM, zero `stage_sorted` cells yet — the #1 remaining blocker for ICML 2027):** All completed LLM results still sit on a single 1.5B model (`Qwen2.5-1.5B`). Exp 15 has completed `3/3` `interleaved_3b` (reproducing `-13.53 pp` MATH-500 drop below `base_3b`) and `2/3` `interleaved_granite_lr5e-6` (`46.17–48.22%` GSM8K with only `72–80` realized RL steps), with `9` tasks queued on Sherlock H100s (`57105555`, `57225917`, `57324367`, `57410840`) and `10` staged (`Part B 7-9,12` + `Part C 0-5`) awaiting `gpu` QOS `< 100`. Never submit to ICML 2027 with `0` completed `stage_sorted` cells on 3B/Granite.
2. **Nuanced negative / mixed signals that must stay transparent:**
   - Equal-LR `H14-A1` (`1e-6`) returned `WEAKENED_OR_NULL` (`+1.09 pp [-5.65, +7.83]`).
   - `H16-1` formally returns `REFUTED_OR_INCONCLUSIVE` under the frozen $n=3$ CI rule despite `3/3` negative collapses, and `H16-2`'s ARC-Easy Pareto bonus failed (`1/3 >= +1.5 pp`).
   - `H16-2`'s `+10.27 pp` MATH-500 jump (`54.13%` vs `45.20%` base) was not pre-registered and must stay explicitly labeled exploratory.
3. **Structural ceilings remaining even AFTER Exp 15 finishes:**
   - **Single-model Exp 03 benchmark:** Exp 15 tests ordering (`Exp 04/08`), not the full 6-method work-matched benchmark (`Exp 03`), which remains on `Qwen2.5-1.5B`.
   - **Inert DPO objective:** Unnormalized UltraFeedback preference accuracy stays `< 49%` across all 63 completed Qwen-1.5B cells (`49.9–50.2%` on interim Granite).
   - **Short horizon & single RL domain:** $W = 3.2 \times 10^7$ tokens, GSM8K-only RL (8-shot base `65.50%` matches Exp 03 arms), `n = 3` descriptive Exps 15 & 16, and no direct constructive decoupled-LR interleaved test yet.

---

## 4. Could This Be an ICML 2027 Award Paper? (Honest Answer: **No — `1.5–2.0/10` Today, `2.0–2.5/10` Post-Exp 15**)

No. Even if Exp 15 (`26/26`) replicates cleanly on `Qwen2.5-3B` and `Granite-3.3-2B`, this is a rigorous **Borderline / Solid Poster Accept** negative-result + mechanism paper, not an Award paper. Award level would require `7B–14B+` scale, `10×–30×` token horizon, multiple RL domains where DPO actively improves preferences, and a constructive generalizable method (e.g., decoupled per-objective LR + KL scheduling) proven to beat staged replay.

---

## 5. Ranked Next Steps (`[p N/10]`)

1. **`[p 10/10]` Finish & harvest Exp 15 (`26/26` on Sherlock H100s)** — submit the remaining `10` staged tasks (`Part B 12, 7-9` + `Part C 0-5`) as Sherlock `gpu` QOS drops below `100`, verify `receipt.json` commit parity (`22e2a426...`), and fold complete `Qwen2.5-3B` and `Granite-3.3-2B` $2\times 2$ results into Draft v6.0.
2. **`[p 8/10]` Author-only B5 sign-off (Brando):** confirm final author list, affiliations, advisor sign-off, release tag, and SDR identifier-scrubbing decision (preserved in `paper/main_preprint.pdf`), and scrub `github.com/brando90` header links when zipping the anonymous ICML supplementary archive.
3. **`[p 7/10]` Optional constructive Exp 18 (decoupled per-objective LR + $\beta_{\mathrm{KL}}=0.02$ for `interleaved`):** if Sherlock H100 cycles remain after Exp 15, directly test the post-hoc phase-decoupling hypothesis and prospectively confirm the exploratory `rl_kl002` MATH-500 rescue (`54.13%` vs `45.20%` base).
