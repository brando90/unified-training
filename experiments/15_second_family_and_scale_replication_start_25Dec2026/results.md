# Exp 15 Results: 2× Scale Replication (`Qwen/Qwen2.5-3B`) & Non-Qwen Family (`ibm-granite/granite-3.3-2b-base`)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/results.md>
**Status:** Wave-1 (`57098450`) & Wave-2 (`57105580`) readiness **COMPLETE**; **Part A (`57105555`, `Qwen/Qwen2.5-3B`, `3/7` DONE: `base_3b`, `interleaved_3b_s1101..1102`, `_3..6` PENDING)**; **Part B (`AMENDMENT_01.md`, `1/13` DONE: `base_granite` on `57225917_0`; `_1..5` PENDING; `_6` [`stage_sorted_granite_lr5e-6_s1103`] queued in `57324367`; `_7..12` staged & ready as `gpu` QOS slots open)**; **Part C (`AMENDMENT_02.md`, 6-cell symmetric `stage_sorted@1e-6` control, `0/6`, frozen at `941d06f` and staged on Sherlock `sha256: dafe46a2...`, ready as `gpu` QOS slots open)**.
**Last updated:** 12-28-2026 (`America/Los_Angeles`). Source snapshot: [`interim_harvest_12-28-2026.json`](interim_harvest_12-28-2026.json) (`sha256: f061b86d5ff03037d1f209bdebdf266659d8d927a81f5a37a6c9e50d2fd3bfc3`, Sherlock bridge run `52360721979`).

## 1. Wave-1 Readiness Gate Results (`57098450`, `NVIDIA H100 80GB HBM3`, [`readiness_wave1_summary.json`](readiness_wave1_summary.json))

| Candidate | Params | `no_bos` GSM8K / RL inf | `with_bos` GSM8K / RL inf | Peak VRAM (`dpo_8x1024` / `rl_32x1536`) | Gate |
|---|---:|---|---|---|---|
| `allenai/OLMo-2-0425-1B` | 1.48B | `2.34%` / `6.25%` | `11.72%` / `18.75%` | `30.58 GB` / `36.29 GB` | **FAIL** (RL inf `< 25%`) |
| `HuggingFaceTB/SmolLM2-1.7B` | 1.71B | `0.78%` / `0.00%` | `1.56%` / `6.25%` | `35.22 GB` / `40.01 GB` | **FAIL** (dev `< 10%`, RL inf `< 25%`) |
| **`Qwen/Qwen2.5-3B`** | **3.09B** | **`76.56%` / `81.25%`** | *(no BOS token)* | **`63.50 GB` / `64.57 GB`** | **PASS (`5/5`, `no_bos_passed: true`)** |

## 2. Wave-2 Non-Qwen Readiness Gate Results (`57105580`, `44m05s`, [`readiness_wave2_summary.json`](readiness_wave2_summary.json))

| Candidate | Params | `no_bos` GSM8K / RL inf | `with_bos` GSM8K / RL inf | Peak VRAM (`dpo_8x1024` / `rl_32x1536`) | Gate |
|---|---:|---|---|---|---|
| `tiiuae/Falcon3-3B-Base` | 3.23B | `6.25%` / `37.50%` | *(no BOS)* | `66.34 GB` / `66.80 GB` | **FAIL** (dev `< 10%`) |
| `HuggingFaceTB/SmolLM3-3B-Base` | 3.08B | `4.69%` / `31.25%` | *(no BOS)* | `63.27 GB` / `64.30 GB` | **FAIL** (dev `< 10%`) |
| **`ibm-granite/granite-3.3-2b-base`** | **2.53B** | **`29.69%` / `43.75%`** | `0.78%` / `0.00%` | **`52.07 GB` / `56.44 GB`** | **PASS (`5/5`, `no_bos_passed: true`)** |
| `microsoft/phi-2` | 2.78B | `11.72%` / `37.50%` | `39.06%` / `56.25%` | `57.63 GB` / `68.03 GB` | **PASS (`5/5`, `no_bos_passed: true`)** |

## 3. Interim Completed Measured Cells (`4/26` across Parts A+B+C — INCOMPLETE DENOMINATOR; NO FINAL VERDICTS)

| Cell | Model | Order / LR | GSM8K (%) | MATH-500 (%) | ARC-E norm (%) | ARC-E raw (%) | MMLU (%) | WikiText NLL | Work (M) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base_3b` | `Qwen2.5-3B` | untouched | 71.57 | 58.60 | 73.15 | 77.61 | 65.60 | 2.1355 | — |
| `interleaved_3b_s1101` | `Qwen2.5-3B` | interleaved `5e-6` | 73.24 | 42.40 | 75.67 | 78.87 | 65.85 | 2.0060 | 29.20 |
| `interleaved_3b_s1102` | `Qwen2.5-3B` | interleaved `5e-6` | 73.54 | 48.20 | 74.33 | 77.86 | 65.50 | 2.0023 | 29.64 |
| `base_granite` | `Granite-3.3-2B` | untouched | 19.48 | 19.00 | 74.28 | 74.20 | 52.50 | 8.6765* | — |

*\*`base_granite` absolute WikiText-103 NLL (`8.6765`) confirms Round-5 QA's pre-launch Caveat #3 in [`AMENDMENT_01.md`](AMENDMENT_01.md): frozen `jr1.evaluate` prepends `<|endoftext|>` to WikiText articles, which degrades Granite's document openings; within-Granite paired deltas remain internally valid.*

## 4. Interim Observations & Remaining Queue (`4/26` Complete, `0` Failed)
- **2× Scale MATH-500 drop replicates:** On `Qwen2.5-3B`, `interleaved@5e-6` raises GSM8K slightly above base (`71.57% -> 73.24%, 73.54%`) while dropping MATH-500 sharply by **`-16.20 pp`** (`s1101`: `42.40%`) and **`-10.40 pp`** (`s1102`: `48.20%`) below `base_3b` (`58.60%`), mirroring Exp 03/04 on `Qwen2.5-1.5B`.
- **Live Sherlock Queue:**
  - Part A (`57105555`): `3/7` DONE, `_3..6` (`interleaved_3b_s1103`, `stage_sorted_3b_s1101..1103`) PENDING.
  - Part B (`57225917` + `57324367`): `1/13` DONE (`base_granite`), `_1..5` + `_6` (`57324367`) PENDING (`7/13` submitted/done); `--array=7-12` (`interleaved_granite_lr1e-6_s1101..1103`, `interleaved_3b_lr1e-6_s1101..1103`) staged at `/scratch/users/brando9/ut_jr1/exp15/cells15_partB_and_3b_lr.sbatch` awaiting `gpu` QOS slots (`100`-task user cap currently at `100/100`).
  - Part C ([`AMENDMENT_02.md`](AMENDMENT_02.md), frozen at `941d06f`): `0/6` (`stage_sorted_granite_lr1e-6_s1101..1103`, `stage_sorted_3b_lr1e-6_s1101..1103`) staged at `/scratch/users/brando9/ut_jr1/exp15/cells15_partC_stage_sorted_lr1e6.sbatch` (`sha256: dafe46a2...`) awaiting `gpu` QOS slots.
- Final contrasts (`H15-A1/A2/A3`, `H15-B1/B2/B3`) will be computed by [`analyze_exp15.py`](analyze_exp15.py) once complete.
