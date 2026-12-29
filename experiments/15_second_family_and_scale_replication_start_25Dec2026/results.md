# Exp 15 Results: 2× Scale Replication (`Qwen/Qwen2.5-3B`) & Non-Qwen Family (`ibm-granite/granite-3.3-2b-base`)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/results.md>
**Status:** Wave-1 (`57098450`) & Wave-2 (`57105580`) readiness **COMPLETE**; **Part A (`57105555`, `Qwen/Qwen2.5-3B`, `4/7` DONE: `base_3b`, `interleaved_3b_s1101..1103` `3/3` DONE; `_4..6` `stage_sorted_3b` PENDING)**; **Part B (`AMENDMENT_01.md`, `3/13` DONE: `base_granite` + `interleaved_granite_lr5e-6_s1101..1102` on `57225917_0..2`; `_3..5` PENDING; `_6` [`stage_sorted_granite_lr5e-6_s1103`] queued in `57324367`; `_10..11` [`interleaved_3b_lr1e-6_s1101..1102`] queued in `57410840` at `-t 04:00:00`; `_7..9` & `_12` staged awaiting `gpu` QOS slots)**; **Part C (`AMENDMENT_02.md`, 6-cell symmetric `stage_sorted@1e-6` control, `0/6`, frozen at `941d06f` and staged on Sherlock `sha256: dafe46a2...`, awaiting `gpu` QOS slots)**.
**Last updated:** 12-29-2026 (`America/Los_Angeles`). Source snapshot: [`interim_harvest_12-29-2026.json`](interim_harvest_12-29-2026.json) (`sha256: 7aa1ab7d2189dd2aa097eaaa8eebca934a8cbcf5a9ff16bb23154b7e415c7c33`, Sherlock bridge run `52582053653`, `7/26` complete, `0` failed, all `all_complete=true`, `code_commit=22e2a426a4bd40fa83e825f0b0d498af9a300ba0`).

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

## 3. Interim Completed Measured Cells (`7/26` across Parts A+B+C — INCOMPLETE DENOMINATOR; NO FINAL VERDICTS)

| Cell | Model | Order / LR | GSM8K (%) | MATH-500 (%) | ARC-E norm (%) | ARC-E raw (%) | MMLU (%) | Pref (%) | WikiText NLL | Work (M) | RL Steps (Inf. Grps) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base_3b` | `Qwen2.5-3B` | untouched | 71.57 | 58.60 | 73.15 | 77.61 | 65.60 | 48.46 | 2.1355 | — | — |
| `interleaved_3b_s1101` | `Qwen2.5-3B` | interleaved `5e-6` | 73.24 | 42.40 | 75.67 | 78.87 | 65.85 | 49.12 | 2.0060 | 29.20 | `398` (`1,138/1,604`) |
| `interleaved_3b_s1102` | `Qwen2.5-3B` | interleaved `5e-6` | 73.54 | 48.20 | 74.33 | 77.86 | 65.50 | 48.72 | 2.0023 | 29.64 | `395` (`1,149/1,604`) |
| `interleaved_3b_s1103` | `Qwen2.5-3B` | interleaved `5e-6` | 73.01 | 44.60 | 75.59 | 78.96 | 65.73 | 49.37 | 2.0147 | 29.05 | `398` (`1,142/1,604`) |
| `base_granite` | `Granite-3.3-2B` | untouched | 19.48 | 19.00 | 74.28 | 74.20 | 52.50 | 48.01 | 8.6765* | — | — |
| `interleaved_granite_lr5e-6_s1101` | `Granite-3.3-2B` | interleaved `5e-6` | 46.17 | 14.00 | 66.79 | 71.89 | 48.95 | 49.92 | 1.8231 | 33.36 | `80` (`90/1,604`) |
| `interleaved_granite_lr5e-6_s1102` | `Granite-3.3-2B` | interleaved `5e-6` | 48.22 | 10.80 | 66.33 | 71.93 | 50.95 | 50.23 | 1.7999 | 32.99 | `72` (`76/1,604`) |

*\*`base_granite` absolute WikiText-103 NLL (`8.6765`) confirms Round-5 QA's pre-launch Caveat #3 in [`AMENDMENT_01.md`](AMENDMENT_01.md): frozen `jr1.evaluate` prepends `<|endoftext|>` to WikiText articles, which degrades untouched Granite's document openings; once trained on PT with that same tokenization, Granite WikiText NLL drops to `1.800–1.823`.*

## 4. Interim Observations & Remaining Queue (`7/26` Complete, `0` Failed, `0` `stage_sorted` Cells Yet)
- **`Qwen2.5-3B` `interleaved@5e-6` (`3/3` DONE):** Mean GSM8K is **`73.26% [72.60, 73.92]`** (`+1.69 pp` above `base_3b` `71.57%`), ARC-Easy norm `75.20%`, MMLU `65.69%`, while MATH-500 drops sharply to **`45.07% [37.79, 52.34]`** (`-13.53 pp` below `base_3b` `58.60%`, `3/3` negative: `-16.20, -10.40, -14.00 pp`), replicating the Exp 03/04/17 MATH-500 drop at 2× scale.
- **`Granite-3.3-2B` `interleaved@5e-6` (`2/3` DONE):** GSM8K rises from `19.48%` (`base_granite`) to **`46.17%`** (`s1101`) and **`48.22%`** (`s1102`), while MATH-500 drops (`19.00% -> 14.00%, 10.80%`), ARC-Easy drops (`74.28% -> 66.79%, 66.33%`), and MMLU drops (`52.50% -> 48.95%, 50.95%`). Notably, `interleaved_granite_lr5e-6` generates `12.0–12.4M` RL rollout tokens with only **`76–90 / 1,604` informative prompt groups (`72–80 / 401` realized RL optimizer steps)** because early interleaved RL hits Granite before SFT stabilizes formatting; runtime was `5h25m–5h34m` (completing cleanly within `-t 06:00:00`).
- **Live Sherlock Queue (`9` tasks pending, `10` staged awaiting QOS slots):**
  - Part A (`57105555`): `4/7` DONE; `_4..6` (`stage_sorted_3b_s1101..1103`, `-t 04:00:00`) PENDING (`Priority`).
  - Part B (`57225917` + `57324367` + `57410840`): `3/13` DONE; `_3..5` (`57225917`) + `_6` (`57324367`) + `_10..11` (`57410840`, `interleaved_3b_lr1e-6_s1101..1102`, `-t 04:00:00`) PENDING (`9/13` done/queued); `_7..9` (`interleaved_granite_lr1e-6`) and `_12` (`interleaved_3b_lr1e-6_s1103`) staged awaiting `gpu` QOS `< 100`.
  - Part C ([`AMENDMENT_02.md`](AMENDMENT_02.md), frozen at `941d06f`): `0/6` (`stage_sorted_granite_lr1e-6_s1101..1103`, `stage_sorted_3b_lr1e-6_s1101..1103`) staged at `/scratch/users/brando9/ut_jr1/exp15/cells15_partC_stage_sorted_lr1e6.sbatch` (`sha256: dafe46a2...`) awaiting `gpu` QOS `< 100`.
- Final contrasts (`H15-A1..A3`, `H15-B1..B3`) will be computed by [`analyze_exp15.py`](analyze_exp15.py) once complete.
