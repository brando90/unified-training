# Exp 15 AMENDMENT 02: Symmetric $2 \times 2$ Equal-LR `1e-6` Controls (`stage_sorted@1e-6` on `Granite-3.3-2B` & `Qwen2.5-3B`, frozen 12-28-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/AMENDMENT_02.md>
**Status:** FROZEN pre-execution amendment (`0/6` `stage_sorted@1e-6` cells submitted yet; reuses the exact frozen `exp15_granite33_2b_lr1e-6.json` and `exp15_qwen25_3b_lr1e-6.json` configs from `AMENDMENT_01.md`).
**Date:** 12-28-2026 (`America/Los_Angeles`).

## 1. Scientific Motivation (Closing Round-5 Mid QA `[p 9/10]` Design Risk)
`PREREG.md` (Part A) and `AMENDMENT_01.md` (Part B) ran an asymmetric 3-arm design (`stage_sorted@5e-6`, `interleaved@5e-6`, `interleaved@1e-6`) on `Qwen/Qwen2.5-3B` and `ibm-granite/granite-3.3-2b-base`, omitting `stage_sorted@1e-6`. As Round-5 adversarial ICML Area Chair QA (`paper/qa/agy_mid_qa_icml2027_exp15b_readme_12-27-2026_stage2.md`) noted, two risks remained:
1. If `lr = 5e-6` overshoots on either `Qwen2.5-3B` or `granite-3.3-2b-base`, `stage_sorted@5e-6` could degrade relative to `interleaved@1e-6`, producing a false negative because `stage_sorted@1e-6` was never tested.
2. Even when `stage_sorted@5e-6 > interleaved@1e-6`, `H15-A2` and `H15-B2` are cross-`lr` contrasts rather than equal-`lr` controls at `1e-6` (unlike `H14-A1` on `Qwen2.5-1.5B`).

Adding 6 `H100_SXM5` cells (`stage_sorted_granite_lr1e-6_s{1101..1103}` and `stage_sorted_3b_lr1e-6_s{1101..1103}`) completes the full symmetric $2 \times 2$ factorial (`order` $\in \{\text{stage\_sorted}, \text{interleaved}\} \times \text{lr} \in \{5\times10^{-6}, 10^{-6}\}$) on both the 2×-scale model and the non-Qwen family.

## 2. Pre-Registered `6`-Cell `H100_SXM5` Array (`cells15_partC_stage_sorted_lr1e6.sbatch`)
Using frozen `jr1.train` + `jr1.evaluate` (`JR1_CODE_COMMIT = 22e2a426a4bd40fa83e825f0b0d498af9a300ba0`), `schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`), `--mem=96G`, `-t 06:00:00`, inherited `_jr1_on_usr1` requeue handler (`JR1_MAX_REQUEUE=3`), and SHA-256 verification on schedule and config:

| Array | Cell | Model | Order | LR | Config SHA-256 | Seed |
|---:|---|---|---|---|---|---:|
| `0..2` | `stage_sorted_granite_lr1e-6_s{1101..1103}` | `ibm-granite/granite-3.3-2b-base` | `stage_sorted` | `1e-6` | `d471c389...` | `1101..1103` |
| `3..5` | `stage_sorted_3b_lr1e-6_s{1101..1103}` | `Qwen/Qwen2.5-3B` | `stage_sorted` | `1e-6` | `74e1c783...` | `1101..1103` |

## 3. Pre-Registered Equal-LR `1e-6` Contrasts (`n = 3` Paired Seeds, Descriptive 95% Student-$t$ CI)
- **H15-B3 (Non-Qwen equal-LR `1e-6` ordering):** `stage_sorted_granite_lr1e-6 - interleaved_granite_lr1e-6` on GSM8K (`n = 1,319`).
- **H15-A3 (`Qwen2.5-3B` equal-LR `1e-6` ordering):** `stage_sorted_3b_lr1e-6 - interleaved_3b_lr1e-6` on GSM8K (`n = 1,319`).
- **Decision rule (identical to `PREREG.md` and `AMENDMENT_01.md`):**
  - **REPLICATES:** `3/3` seeds positive AND 95% Student-$t$ CI lower bound `> 0.0 pp`.
  - **ATTENUATED_OR_INCONCLUSIVE:** CI includes `0.0 pp` (or `< 3/3` positive).
  - **REVERSES:** `3/3` seeds negative AND 95% CI upper bound `< 0.0 pp`.
- **Secondary metrics:** MATH-500, ARC-Easy (`acc_norm` and `acc_raw`), MMLU, WikiText-103 NLL, UltraFeedback preference accuracy, and realized RL optimizer steps / informative-group counts from `receipt.json`.

## 4. Provenance, Multiplicity, and Complete-Denominator Policy
- **Pre-harvest freeze timing:** This amendment (`941d06f`) was frozen and pushed on 12-28-2026 *before* Sherlock harvest run `52360721979` returned any Exp 14 `stage_sorted@1e-6` or Exp 15 Part A/B measured cell values (`0/6` Part C cells started or submitted).
- **Multiplicity:** All six Exp 15 contrasts (`H15-A1..A3` on `Qwen2.5-3B` and `H15-B1..B3` on `Granite-3.3-2B`) are `n = 3` paired-seed descriptive contrasts (minimum exact two-sided sign-flip $p = 0.25$); intervals are reported unadjusted and interpreted jointly rather than as independent confirmatory tests.
- **Complete denominators:** Every planned cell (`6/6` in Part C; `26/26` across Parts A+B+C) is retained in the denominator; failed, timed-out, or unstarted cells are never dropped, and final verdicts are emitted only when all cells for a contrast carry `CELL_DONE`.
