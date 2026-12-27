# Exp 15 AMENDMENT 01: Non-Qwen Second Family (`ibm-granite/granite-3.3-2b-base`) & `Qwen2.5-3B` `lr=1e-6` Control (frozen 12-27-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/AMENDMENT_01.md>
**Status:** FROZEN before submitting any Exp 15 Part B / `3B lr=1e-6` cell on Sherlock.
**Date:** 12-27-2026 (`America/Los_Angeles`).

## 1. Wave-2 Non-Qwen Readiness Gate Summary (`57105580`, `readiness_wave2_summary.json`)
All four ungated non-Qwen 2B–3B base models were probed on `NVIDIA H100 80GB HBM3` (`44m05s`, `0:0`) with AdamW-warmed worst-case DPO (`8×1024`) & RL (`16×1024`, `32×1024`, `32×1536`) VRAM tests and `no_bos`/`with_bos` evaluation:

| Candidate | Params | `no_bos` GSM8K / RL inf | `with_bos` GSM8K / RL inf | Peak VRAM (`dpo` / `rl_32x1536`) | Gate |
|---|---:|---|---|---|---|
| `tiiuae/Falcon3-3B-Base` | 3.23B | `6.25%` / `37.50%` | *(no BOS)* | `66.34 GB` / `66.80 GB` | **FAIL** (dev `< 10%`) |
| `HuggingFaceTB/SmolLM3-3B-Base` | 3.08B | `4.69%` / `31.25%` | *(no BOS)* | `63.27 GB` / `64.30 GB` | **FAIL** (dev `< 10%`) |
| **`ibm-granite/granite-3.3-2b-base`** | **2.53B** | **`29.69%` / `43.75%`** | `0.78%` / `0.00%` | **`52.07 GB` / `56.44 GB`** | **PASS (`5/5`, `no_bos_passed: true`)** |
| `microsoft/phi-2` | 2.78B | `11.72%` / `37.50%` | `39.06%` / `56.25%` | `57.63 GB` / `68.03 GB` | **PASS (`5/5`, `no_bos_passed: true`)** |

**Winner selected:** **`ibm-granite/granite-3.3-2b-base`** (`rev: c15dc681f4b2aeb4e576cdaae5434edfc17ed14d`, Apache-2.0, `had_pad_token: true`) because its native optimal mode is `no_bos` (`29.69%` vs `0.78%` with BOS — 100% compatible with frozen `jr1.train` / `jr1.evaluate` with zero BOS mismatch), it has `32.81%` extractable GSM8K outputs, `43.75%` RL informative groups, massive headroom below ceiling, and `24 GB` VRAM headroom (`56.44 GB` peak on `rl_32x1536`).

## 2. Pre-Registered `13`-Cell `H100_SXM5` Array (`cells15_partB_and_3b_lr.sbatch`)
Using frozen `jr1.train` + `jr1.evaluate`, `schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`), `--mem=96G`, `-t 03:30:00`, explicit `USR1` requeue trap, and SHA-256 verification on both schedule and config:

| Array | Cell | Model | Order | LR | Seed |
|---:|---|---|---|---|---:|
| `0` | `base_granite` | `granite-3.3-2b-base` | untouched | — | — |
| `1..3` | `interleaved_granite_lr5e-6_s{1101..1103}` | `granite-3.3-2b-base` | `interleaved` | `5e-6` | `1101..1103` |
| `4..6` | `stage_sorted_granite_lr5e-6_s{1101..1103}` | `granite-3.3-2b-base` | `stage_sorted` | `5e-6` | `1101..1103` |
| `7..9` | `interleaved_granite_lr1e-6_s{1101..1103}` | `granite-3.3-2b-base` | `interleaved` | `1e-6` | `1101..1103` |
| `10..12` | `interleaved_3b_lr1e-6_s{1101..1103}` | `Qwen2.5-3B` | `interleaved` | `1e-6` | `1101..1103` |

## 3. Pre-Registered Contrasts (`n = 3` Paired Seeds, Descriptive 95% Student-$t$ CI)
- **H15-B1 (Non-Qwen matched-LR ordering):** `stage_sorted_granite_lr5e-6 - interleaved_granite_lr5e-6` on GSM8K (`n = 1,319`).
- **H15-B2 (Non-Qwen LR-controlled ordering):** `stage_sorted_granite_lr5e-6 - interleaved_granite_lr1e-6` on GSM8K (closes the Exp 10 Part B LR confound on the second family).
- **H15-A2 (`Qwen2.5-3B` LR-controlled ordering):** `stage_sorted_3b - interleaved_3b_lr1e-6` on GSM8K (closes Round-4 `agy` Mid QA's `[p 9/10]` LR-confound catch on Part A).
- **Decision rule (applied identically to `H15-B1`, `H15-B2`, `H15-A2`):**
  - **REPLICATES:** `3/3` seeds positive AND 95% Student-$t$ CI lower bound `> 0.0 pp`.
  - **ATTENUATED_OR_INCONCLUSIVE:** CI includes `0.0 pp` (or `< 3/3` positive).
  - **REVERSES:** `3/3` seeds negative AND 95% CI upper bound `< 0.0 pp`.

## Pre-Launch Methodological Caveats (Disclosed from Round-5 Mid QA)

1. **Asymmetric 3-arm design (no `stage_sorted@1e-6` yet):** Part A + Part B test equal-`lr` `stage_sorted` vs `interleaved` at `lr=5e-6` (`H15-A1`, `H15-B1`) and cross-`lr` `stage_sorted (5e-6)` vs `interleaved (1e-6)` (`H15-A2`, `H15-B2`). If `5e-6` destabilizes either `Qwen2.5-3B` or `granite-3.3-2b-base`, or for a full symmetric $2 \times 2$ equal-`lr` contrast at `1e-6`, a 6-cell Amendment 02 (`stage_sorted_granite_lr1e-6` + `stage_sorted_3b_lr1e-6`, `n=3` each) is the clean follow-up.
2. **RL `STOP`-string difference (`readiness_exp15.py` vs frozen `jr1.train`):** The Wave-2 readiness probe truncated RL rollouts at `STOP = ["\nProblem:", "\nSolve the problem."]`, whereas frozen `jr1.train` `loss_rl` does not apply `STOP` splitting before `extract_answer`. Realized `informative_groups` and mean RL rollout length will be inspected on the first completed Granite cell and reported in `results.md`.
3. **Granite WikiText-103 `<|endoftext|>` document prefix:** Frozen `jr1.evaluate` (`rolling_requests`) prepends `[tok.eos_token_id]` (`<|endoftext|>`) to WikiText-103 documents. Because prepending `<|endoftext|>` degraded Granite's GSM8K dev accuracy (`29.69% -> 0.78%`), absolute Granite WikiText NLL may be elevated at document openings; within-Granite paired deltas remain internally valid.
4. **Cross-tokenizer replay:** Replaying `schedule_jr1_9001.jsonl` (recorded on `Qwen2.5-1.5B`, 152k vocab) on `granite-3.3-2b-base` (49k vocab) preserves exact example-level matching between `stage_sorted` and `interleaved` while changing realized token counts and `max_len=1024` truncation rates; realized token counts are logged per cell in `receipt.json`.
