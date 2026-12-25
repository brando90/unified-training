# Exp 14 PREREG: Same-Hardware H100 Equal-LR Controls & Second Microbatch Schedule (frozen 12-25-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/PREREG.md>
**Status:** FROZEN before submitting any Exp 14 GPU job on Sherlock.
**Date:** 12-25-2026 (`America/Los_Angeles`).

## 1. Scientific Questions & Motivation

Two of the four remaining reviewer blockers identified in Exp 11 Light QA (`light_qa_round2_TRIAGE.md`) are:
1. **Cross-hardware and unequal-LR caveat in Exp 10 Part B:** Exp 10 ran `interleaved_lr1e-6` on SNAP H200 (`n=3`) and compared it against Exp 04 `stage_sorted_lr5e-6` on Sherlock `H100_SXM5` (`+7.51 pp [+3.90, +11.11]`), which failed the cross-hardware drift gate (`replay` anchor `-2.88 pp`) and never ran `stage_sorted` at `lr=1e-6`.
2. **Single microbatch schedule realization:** Every ordering experiment in Exps 04, 07, 08, and 10 Part B reused a single recorded schedule multiset (`schedule_jr1_9001.jsonl`: `352 PT, 326 SFT, 200 DPO, 401 RL`).

Exp 14 closes both gaps on **identical Sherlock `H100_SXM5` hardware** using the **exact frozen `jr1.train` code** (`22e2a426a4bd40fa83e825f0b0d498af9a300ba0`) and base model (`Qwen/Qwen2.5-1.5B`, revision `8faed761d45a263340a0528343f099c05c9a4323`).

## 2. Design & Complete Denominator (12 Prospective `H100_SXM5` Cells)

All 12 cells run on Sherlock `-p gpu -C GPU_SKU:H100_SXM5`, bf16 compute, fp32 master weights, gradient checkpointing enabled, cosine LR schedule (warmup 2%, min LR ratio 0.1), full `jr1.evaluate --backend hf` suite (`gsm8k`, `math500`, `mmlu`, `arc_easy`, `wikitext`, `pref`, plus `lc` checkpoints). No cell may be dropped from the denominator.

| Part | Arm | Schedule | Order | LR | Seeds (`n=3`) | Cells |
|---|---|---|---|---|---|---:|
| A | `interleaved_lr1e-6` | `schedule_jr1_9001.jsonl` (sha256 `db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`; `352 PT, 326 SFT, 200 DPO, 401 RL`) | `interleaved` | `1e-6` | `1101, 1102, 1103` | 3 |
| A | `stage_sorted_lr1e-6` | `schedule_jr1_9001.jsonl` (sha256 `db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`) | `stage_sorted` | `1e-6` | `1101, 1102, 1103` | 3 |
| B | `interleaved_sched2` | `schedule_smooth_joint_9002.jsonl` (sha256 `4c7e5c18bf70a2c63cfc93428eff96d3dd32555ea5d2dd82b18beb786bc358f6`; `576 PT, 256 SFT, 128 DPO, 319 RL`, total `1,279` actions) | `interleaved` | `5e-6` | `1101, 1102, 1103` | 3 |
| B | `stage_sorted_sched2` | `schedule_smooth_joint_9002.jsonl` (sha256 `4c7e5c18bf70a2c63cfc93428eff96d3dd32555ea5d2dd82b18beb786bc358f6`) | `stage_sorted` | `5e-6` | `1101, 1102, 1103` | 3 |

Frozen config SHA-256 pins:
- `configs/exp14_lr1e-6.json`: `f1b5b43b2c041dac99265a97844783eef8036ab433f2d952af54c660226e03e9`
- `configs/exp14_lr5e-6.json`: `ad04f3e08642697939c497a424dfb11ee2d7e787156c871d52aa57d0c6b7ff6d`

## 3. Pre-Registered Contrasts & Decision Rules

All contrasts are paired by seed (`n=3`, descriptive 95% Student's `t` CI with `df=2`; exact sign-flip `p` has minimum `0.25`, reported as descriptive alongside `n_pos/3`). Subtraction order is always `A - B` in percentage points (pp).

- **H14-A1 (Equal-LR same-hardware staging test):** `stage_sorted_lr1e-6 (H100) - interleaved_lr1e-6 (H100)` on GSM8K (`n=1,319`).
  - **PASS (staging survives at equal `1e-6` LR):** `3/3` seeds positive AND 95% CI lower bound `> 0 pp` (strong survival if `>= +4.0 pp`).
  - **WEAKENED / NULL:** CI crosses `0 pp` or `< 3/3` seeds positive.
- **H14-A2 (Same-hardware replacement of Exp 10 Part B):** `Exp 04 stage_sorted_lr5e-6 (H100) - Exp 14 interleaved_lr1e-6 (H100)` on GSM8K (`n=1,319`, both on Sherlock `H100_SXM5`, zero cross-hardware drift).
  - **CONFIRMED:** `3/3` seeds positive AND 95% CI lower bound `>= +4.0 pp`.
  - **WEAKENED:** `3/3` seeds positive AND CI excludes `0` but lower bound `< +4.0 pp`.
- **H14-B (Second microbatch schedule generalization):** `stage_sorted_sched2 (H100) - interleaved_sched2 (H100)` on GSM8K (`n=1,319`).
  - **CONFIRMED:** `3/3` seeds positive AND 95% CI lower bound `>= +4.0 pp`.
  - **WEAKENED:** `3/3` seeds positive AND CI excludes `0` but lower bound `< +4.0 pp`.
  - **REFUTED:** CI crosses `0 pp` or favors `interleaved_sched2`.

Secondary metrics reported for all contrasts: `MATH-500` (`n=500`), `MMLU` (`n=14,042`), `ARC-Easy` (`n=2,376`), `WikiText-103` NLL (`n=62`), `UltraFeedback` preference accuracy (`n=1,985`), realized optimizer steps, charged work, and GPU wall hours.

## 4. Compute Budget & Guardrails

- Estimated wall time: `12` cells × `~1.3–1.6` H100 GPU-hours = `~16–20` GPU-hours on Sherlock (`$0.00` dollar cost).
- Per-item dumps (`items_*.jsonl`) and raw training logs (`log.jsonl`) remain on Sherlock scratch and are NEVER committed to Git.
