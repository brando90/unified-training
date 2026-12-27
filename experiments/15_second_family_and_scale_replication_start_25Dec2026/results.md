# Exp 15 Results: 2× Scale Replication (`Qwen/Qwen2.5-3B`) & Second-Family Readiness

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/results.md>
**Status:** Wave-1 (`57098450`) & Wave-2 (`57105580`) readiness **COMPLETE** (`Qwen/Qwen2.5-3B`, `ibm-granite/granite-3.3-2b-base`, and `microsoft/phi-2` all **PASSED 5/5 gates** with `no_bos_passed: true`); Part A (`1/7` complete: `base_3b` done on `57105555`); Part B (`ibm-granite/granite-3.3-2b-base` + `3B lr=1e-6`, `13` cells, `-t 06:00:00`) frozen in [`AMENDMENT_01.md`](AMENDMENT_01.md) with batch 1 (`--array=0-5`) queued on Sherlock (`57225917`) and batch 2 (`--array=6-12`) ready once 7 `gpu` QOS slots open.
**Last updated:** 12-27-2026 (`America/Los_Angeles`).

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

## 3. Part A (`Qwen/Qwen2.5-3B`, `1/7` complete — Sherlock `57105555`, `-t 04:00:00`) & Part B (`Granite-3.3-2B` + `3B lr=1e-6`, `0/13` — batch 1 `57225917` queued, `-t 06:00:00`)
- **Interim completed cell (`1/7`):** `base_3b` — GSM8K **`71.57%`**, MATH-500 **`58.60%`**, ARC-Easy **`73.15%`**, MMLU **`65.60%`**, WikiText NLL **`2.1355`**.
- **Part B Slurm batch 1 (`57225917`, `--array=0-5`, `-t 06:00:00`):** `base_granite`, `interleaved_granite_lr5e-6_s1101..1103`, `stage_sorted_granite_lr5e-6_s1101..1102`. Batch 2 (`--array=6-12`: `stage_sorted_granite_lr5e-6_s1103`, `interleaved_granite_lr1e-6_s1101..1103`, `interleaved_3b_lr1e-6_s1101..1103`) is staged at `/scratch/users/brando9/ut_jr1/exp15/cells15_partB_and_3b_lr.sbatch` and ready to submit once 7 `gpu` QOS slots open (`100`-task user cap).
- Remaining Part A (`6` trained cells) and Part B (`13` cells) will be analyzed by [`analyze_exp15.py`](analyze_exp15.py) once complete.
