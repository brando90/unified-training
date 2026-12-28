# Honest ICML 2027 Readiness & Award Assessment — `unified-training` (As of 12-28-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/docs/HONEST_ICML2027_READINESS_ASSESSMENT_12-28-2026.md>
**Date:** 12-28-2026 (`America/Los_Angeles`)
**Direct answer to Brando's honesty prompt:**
> *"Honestly, what is the state of this project? Do you think it's ready to be submitted (given the results, knowing the manuscript might need more work) to ICML 2027 (or its true target venue)? Or to be an award paper? Be as honest as possible."*

---

## 1. Bottom-Line Honest Verdict

*(Calibration: `5.5` = borderline, `6.5–7.0` = solid Accept, `8.0+` = Spotlight/Oral, `9.0+` = Award. No ungrounded point acceptance probabilities are invented.)*

| Target | Readiness TODAY (`12-28-2026`, Exps 14/15/16 interim) | Readiness POST Exps 14+15(A+B+C)+16 Complete (Conditional on Clean Replication) | Brutal Truth |
|---|---:|---:|---|
| **ICML 2027 Main Track** | **4.5 / 10 (Weak Reject)** | **6.5 / 10 (Borderline / Weak Accept; up to `7.0 / 10` if symmetric `stage_sorted@1e-6` + second schedule + KL readouts hold cleanly)** | **NOT ready to submit today:** completed LLM evidence still sits on a single 1.5B model (`Qwen2.5-1.5B`), and Exps 14 (`8/16`), 15 (`4/26`, zero `stage_sorted` cells yet), and 16 (`5/9`) are incomplete. **Submittable to ICML 2027 only after those queued H100 arrays complete** and are reconciled cleanly. |
| **ICML 2027 Award (Oral / Outstanding Paper)** | **1.5 / 10 (No)** | **3.0 / 10 (No)** | **Definitely NOT an Award paper.** See §4 for why. |
| **True Target Venue (if submitted with completed-only Exps 03–13+17)** | **TMLR (`7.5–8.0 / 10` today)** | **ICML 2027 Main Track or COLM 2027** | Today's completed-only work is already strong for **TMLR** (which rewards pre-registered negative results and methodological rigor without demanding multi-family scale). **ICML 2027 Main Track** requires Exps 14–16 to finish first. |

---

## 2. What Improved Today (`12-28-2026`) — And What Remains Strictly Interim

1. **Draft v5.0 in Official ICML 2027 Format:**
   - [`paper/main.pdf`](../paper/main.pdf) now builds under official `icml2027.sty` (44th ICML, Rio de Janeiro, Brazil), double-blind anonymous (`0` author/institution/cluster leaks, `0` overfull/undefined warnings, `0` Type-3 fonts, strict 8-page main body ending on Page 6 with room to promote completed Exps 14–16 results).
   - [`paper/main_preprint.pdf`](../paper/main_preprint.pdf) preserves Brando's author block and both untouched author-only B5 `\todo` macros.
2. **Interim Sherlock H100 Harvest (`8/16` Exp 14, `5/9` Exp 16, `4/26` Exp 15 — zero failed cells) Motivates a Post-Hoc Phase-Decoupling Hypothesis:**
   - **Exp 14 (`8/16` interim):** All `6/6` same-hardware H100 `interleaved@1e-6` cells are complete (`65.29% [64.19, 66.39]`), provisionally trailing historical H100 `stage_sorted@5e-6` (`73.69%`) by **`+8.40 pp [+7.93, +8.88]`** (`6/6`, $p=0.03125$, pending formal temporal anchor `_15`). However, on the first `2/3` equal-LR `stage_sorted@1e-6` cells (`67.17%`, `64.90%`), seed `1102` is **`-2.05 pp` negative** vs `interleaved@1e-6`, meaning **pre-registered `H14-A1` already fails its `3/3` positive gate**.
   - **Exp 16 (`5/9` interim):** All `3/3` `stage_sorted_logged` cells score `74.10% [73.81, 74.38]` (`+0.66 pp [-3.73, +5.04]` vs historical Exp 04); holding `lr=5e-6` *only inside RL* collapses both completed seeds (`53.60%` [`-20.39 pp`], `0.53%` [`-73.54 pp`], `M1` gold NLL exploding to `2.36–5.52` nats). **Important caveat (flagged by cross-family Claude QA):** terminal KL does *not* cleanly separate collapsed `s1102` (`k1=0.239, k3=0.233`) from healthy `logged_s1103` (`k1=0.227, k3=0.238`), and `k3` falls on `logged_s1102` (`0.274 -> 0.128`).
   - **Post-hoc synthesis (explicitly NOT pre-registered):** Taken together, the `n=2` interim cells are consistent with an exploratory **order $\times$ LR phase-decoupling hypothesis** (high RL lr collapses KL-free RL; low peak lr `1e-6` starves late staged RL; staging at `5e-6` places late RL in a moderate decayed tail). Because this was formulated after seeing `n=2` interim cells and lacks a direct decoupled-lr interleaved control, it does **not** raise today's readiness score above `4.5/10`.
3. **Exp 15 Part C (`AMENDMENT_02.md`) Frozen & Staged Pre-Harvest (`941d06f`):**
   - Adds the 6-cell `stage_sorted@1e-6` symmetric $2 \times 2$ control on `Qwen2.5-3B` and `ibm-granite/granite-3.3-2b-base`, closing Round-5 QA's asymmetric-design risk once Sherlock `gpu` QOS slots open. Note that **zero `stage_sorted` cells have completed yet on 3B or Granite** (`4/26` total: `base_3b`, `interleaved_3b_s1101..1102`, `base_granite`).

---

## 3. Honest Weaknesses Reviewers Will Hit

1. **Pending Sherlock compute (primary blocker TODAY):** Exp 14 needs `8` more cells (including the second schedule and temporal anchor), Exp 16 needs `4` more cells (including all `3` KL-anchored cells), and Exp 15 needs `22` more cells (all `stage_sorted` 3B and all trained Granite cells). Never submit with interim denominators.
2. **Negative interim signals that must be faced honestly:**
   - Equal-LR `H14-A1` (`stage_sorted@1e-6 - interleaved@1e-6`) already failed `3/3` positive (`s1102 = -2.05 pp`). That narrows the claim: staging at identical `lr=1e-6` does *not* beat interleaving; the `+8.40` to `+10.12 pp` gain depends on the peak-LR / schedule regime.
   - Terminal KL in Exp 16 does not monotonically track collapse (`s1102` collapsed to `0.53%` at `k3=0.233`), so `H16-2` ($\beta_{\mathrm{KL}}=0.02$) could easily turn out partial or nuanced.
3. **Structural ceilings remaining even AFTER Exps 14–16 finish:**
   - **Single-model Exp 03 benchmark:** Exp 15 tests ordering (`Exp 04/08`), not the full 6-method work-matched benchmark (`Exp 03`), which stays on `Qwen2.5-1.5B`.
   - **Inert DPO objective:** Unnormalized UltraFeedback preference accuracy stays `< 49%` across all 63 completed cells.
   - **Short horizon & single RL domain:** $W = 3.2 \times 10^7$ tokens (~1.3 H100 hours/cell), GSM8K-only RL (8-shot base `65.50%` matches Exp 03 arms; MATH-500 degrades below base), and descriptive `n = 3` in Exps 15 & 16.

---

## 4. Could This Be an ICML 2027 Award Paper? (Honest Answer: **No — `1.5/10` Today, `3.0/10` Post-Harvest**)

No. Even if Exps 14, 15, and 16 finish cleanly, this is a rigorous **Solid Poster / Borderline-Weak Accept** negative-result + mechanism paper, not an Award paper. Award level would require `7B–14B+` scale, `10×–30×` token horizon, multiple RL domains where DPO actively improves preferences, and a constructive generalizable method (e.g., decoupled per-objective LR scheduling) proven to beat staged replay.

---

## 5. Ranked Next Steps (`[p N/10]`)

1. **`[p 10/10]` Harvest completed Sherlock H100 arrays (Exps 14, 15A, 15B, 16) & submit remaining queued slots (`Exp 15B --array=7-12` + `Exp 15C --array=0-5`)** as `gpu` QOS drops below `100/100`. Fold complete denominators into `paper/main.tex` (Draft v5.1/v6.0), `verify_paper_numbers.py`, and `mega_tech_report.pdf`.
2. **`[p 9/10]` Add a clean mechanism figure (`fig2_phase_decoupling.pdf`) once Exps 14 + 16 hit `16/16` and `9/9`** comparing GSM8K, `M1` gold NLL, and `k1`/`k3` KL across `stage_sorted@1e-6`, `stage_sorted@5e-6`, `stage_sorted_rl_const_lr`, and `stage_sorted_rl_kl002`.
3. **`[p 8/10]` Author-only B5 sign-off (Brando):** confirm final author list, affiliations, advisor sign-off, release tag, and SDR identifier-scrubbing decision (preserved in `paper/main_preprint.pdf`).
4. **`[p 7/10]` Optional constructive Exp 18 (decoupled per-objective LR for `interleaved`):** if H100 cycles remain after Exps 14–16, directly test the post-hoc phase-decoupling hypothesis by giving `interleaved` a `0.2x` RL LR relative to PT/SFT/DPO.
