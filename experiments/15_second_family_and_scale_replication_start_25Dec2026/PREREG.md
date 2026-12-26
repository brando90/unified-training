# Exp 15 PREREG: 2× Scale Replication (`Qwen/Qwen2.5-3B`) & Second-Family Wave-2 Readiness Gate (frozen 12-26-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/PREREG.md>
**Status:** FROZEN before submitting any Exp 15 Part A training cell on Sherlock.
**Date:** 12-26-2026 (`America/Los_Angeles`).

## 1. Wave-1 Readiness Gate Summary (`57098450`, `readiness_wave1_summary.json`)
All three Wave-1 Apache-2.0 candidates were probed on `NVIDIA H100 80GB HBM3` with AdamW-warmed worst-case DPO (`8×1024`) and RL (`16×1024`, `32×1024`, `32×1536`) VRAM tests plus `no_bos`/`with_bos` evaluation:
- **`Qwen/Qwen2.5-3B`** (`rev: 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`, `3.09B`): **PASSED 5/5 gates (`no_bos_passed: true`)** — `dev_gsm8k = 76.56%` (`98/128`), `rl_informative = 81.25%` (`13/16`), peak VRAM `63.50 GB` (`dpo_8x1024`) to `64.57 GB` (`rl_32x1536`).
- **`allenai/OLMo-2-0425-1B`** (`1.48B`): **FAILED RL variance gate** (`no_bos`: `2.34%` dev / `6.25%` inf; `with_bos`: `11.72%` dev / `18.75%` inf < `25%`; VRAM OK `30.6–36.3 GB`).
- **`HuggingFaceTB/SmolLM2-1.7B`** (`1.71B`): **FAILED accuracy & RL gates** (`no_bos`: `0.78%`; `with_bos`: `1.56%` / `6.25%` inf; VRAM OK `35.2–40.0 GB`).

## 2. Part A — 2× Scale Replication on `Qwen/Qwen2.5-3B` (`7` `H100_SXM5` Cells)
Using exact frozen `jr1.train` + `jr1.evaluate` (`exp15_qwen25_3b_lr5e-6.json`, `schedule_jr1_9001.jsonl` `sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`, `lr = 5e-6`, `-t 02:30:00`):

| Array | Cell | Order | Seed | Role |
|---:|---|---|---:|---|
| `0` | `base_3b` | untouched | — | Full `jr1.evaluate --suite full` baseline |
| `1..3` | `interleaved_3b_s{1101..1103}` | `interleaved` | `1101..1103` | Joint microbatch-matched arm (`n = 3`) |
| `4..6` | `stage_sorted_3b_s{1101..1103}` | `stage_sorted` | `1101..1103` | Staged microbatch-matched arm (`n = 3`) |

### Pre-Registered Contrast (`H15-A1`, `n = 3` Paired Seeds, Descriptive 95% Student-$t$ CI)
- **Primary metric:** `stage_sorted_3b - interleaved_3b` on GSM8K (`n = 1,319`).
  - **REPLICATES AT 2× SCALE:** `3/3` seeds positive AND 95% CI lower bound `> 0.0 pp`.
  - **ATTENUATED / INCONCLUSIVE:** `3/3` positive with CI crossing `0`, or `< 3/3` positive with CI crossing `0`.
  - **REVERSES:** `3/3` negative AND 95% CI upper bound `< 0.0 pp`.
- **Secondary metrics:** MATH-500, ARC-Easy (`acc_norm` and `acc_raw`), MMLU, WikiText-103 NLL, UltraFeedback preference accuracy, and shift vs `base_3b`.

## 3. Part B — Wave-2 Non-Qwen Second-Family Readiness Gate (`readiness15_wave2.sbatch`)
Probing four ungated non-Qwen 2B–3B base models on `H100_SXM5` with the exact same hardened readiness gate:
1. `tiiuae/Falcon3-3B-Base`
2. `HuggingFaceTB/SmolLM3-3B-Base`
3. `ibm-granite/granite-3.3-2b-base`
4. `microsoft/phi-2`

Once Wave-2 readiness completes, the highest-scoring passing non-Qwen candidate will be frozen in `AMENDMENT_01.md` and launched under the same 7-cell `stage_sorted` vs `interleaved` + `base` protocol.
