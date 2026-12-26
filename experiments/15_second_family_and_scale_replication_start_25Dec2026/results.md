# Exp 15 Results: 2× Scale Replication (`Qwen/Qwen2.5-3B`) & Second-Family Readiness

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/results.md>
**Status:** Wave-1 readiness **COMPLETE** (`57098450`, `Qwen/Qwen2.5-3B` **PASSED 5/5 gates**); Part A (`7` `H100_SXM5` cells on `Qwen2.5-3B`) & Wave-2 non-Qwen readiness (`Falcon3-3B-Base`, `SmolLM3-3B-Base`, `granite-3.3-2b-base`, `phi-2`) frozen and queued.
**Last updated:** 12-26-2026 (`America/Los_Angeles`).

## 1. Wave-1 Readiness Gate Results (`57098450`, `NVIDIA H100 80GB HBM3`, [`readiness_wave1_summary.json`](readiness_wave1_summary.json))

| Candidate | Params | `no_bos` GSM8K / RL inf | `with_bos` GSM8K / RL inf | Peak VRAM (`dpo_8x1024` / `rl_32x1536`) | Gate |
|---|---:|---|---|---|---|
| `allenai/OLMo-2-0425-1B` | 1.48B | `2.34%` / `6.25%` | `11.72%` / `18.75%` | `30.58 GB` / `36.29 GB` | **FAIL** (RL inf `< 25%`) |
| `HuggingFaceTB/SmolLM2-1.7B` | 1.71B | `0.78%` / `0.00%` | `1.56%` / `6.25%` | `35.22 GB` / `40.01 GB` | **FAIL** (dev `< 10%`, RL inf `< 25%`) |
| **`Qwen/Qwen2.5-3B`** | **3.09B** | **`76.56%` / `81.25%`** | *(no BOS token)* | **`63.50 GB` / `64.57 GB`** | **PASS (`5/5`, `no_bos_passed: true`)** |

## 2. Part A (`Qwen/Qwen2.5-3B`, `0/7` cells complete — Sherlock Slurm array `57105555`, `-t 02:30:00`)
- `base_3b` (`1` cell), `interleaved_3b_s{1101..1103}` (`3` cells), `stage_sorted_3b_s{1101..1103}` (`3` cells).
- Wave-2 non-Qwen readiness (`Falcon3-3B-Base`, `SmolLM3-3B-Base`, `granite-3.3-2b-base`, `phi-2`): Sherlock Slurm job `57105580` (`-t 01:00:00`).
- Results will be populated by [`analyze_exp15.py`](analyze_exp15.py) once all `7/7` `CELL_DONE` markers land.
