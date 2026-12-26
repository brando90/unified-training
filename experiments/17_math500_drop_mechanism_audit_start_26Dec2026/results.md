# Exp 17 Results: Zero-GPU-Hour Mechanistic Audit of the MATH-500 Drop Below Base

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/results.md>
**Status:** **COMPLETE & VERIFIED** (`43/43` retained `items_math500.jsonl` files audited on Sherlock CPU, `21,500` completions, `has_math_verify = True`, `0` GPU-hours, `$0.00` spend).
**Input/Output Provenance:** [`analysis_exp17.json`](analysis_exp17.json) (`sha256: 23d831ae90e26b17d8b295a466908b81b36c41a2b9684fe6823de62de118689e`; `0` raw completions stored; full 43-file SHA-256 manifest inside).
**Last updated:** 12-26-2026 (`America/Los_Angeles`).

## 1. Per-Arm MATH-500 Decomposition (`n = 500` items per cell)

| Arm | Cells | `math-verify` (%) | Hendrycks (%) | Lenient `####` (%) | `####` Rescue (pp) | Has `\boxed{}` (%) | Has `####` (%) | `####` w/o `\boxed{}` (%) | Truncated (%) | Mean Gen Tok | Lost vs Base (`no_box` / `trunc` / `boxed_wrong`) | Gained vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `exp03_base` | 1 | **45.20** | **40.40** | 45.20 | +0.00 | **88.20** | 0.20 | 0.00 | 9.80 | **698.1** | — | — |
| `exp03_sequential` (`1e-6`) | 6 | 37.73 | 30.43 | 37.73 | +0.00 | 77.13 | 0.27 | 0.07 | 7.57 | 397 | 91.8 (`27.0` / `4.0` / `64.5`) | 54.5 |
| `exp03_replay` (`5e-6`) | 6 | 38.30 | 28.63 | 38.37 | +0.07 | 71.63 | 5.63 | 5.63 | 7.60 | 379 | 93.5 (`33.5` / `4.2` / `59.8`) | 59.0 |
| `exp03_fixed_joint` (`1e-6`) | 6 | 38.53 | 32.00 | 38.53 | +0.00 | 76.87 | 1.17 | 1.13 | 7.47 | 386 | 88.7 (`26.8` / `3.2` / `61.8`) | 55.3 |
| `exp03_smooth_joint` (`5e-6`) | 6 | 38.03 | 27.63 | 38.23 | +0.20 | 70.07 | 17.70 | 16.77 | 8.87 | 391 | 91.8 (`31.7` / `6.8` / `59.2`) | 56.0 |
| `exp03_aioli` (`1e-6`) | 6 | 38.93 | 32.20 | 38.93 | +0.00 | 77.07 | 1.30 | 1.30 | 7.73 | 395 | 86.8 (`25.8` / `3.3` / `61.0`) | 55.5 |
| `exp03_jr1` (`5e-6`) | 6 | 35.97 | 24.37 | 36.50 | +0.53 | **66.50** | **25.93** | **20.57** | 9.20 | 396 | 96.5 (`37.8` / `7.3` / `58.3`) | 50.3 |
| `exp04_interleaved` (`5e-6`) | 3 | 36.07 | 26.00 | 36.40 | +0.33 | 69.87 | 19.33 | 17.93 | 9.67 | 387 | 99.3 (`31.7` / `6.7` / `67.7`) | 53.7 |
| `exp04_stage_sorted` (`5e-6`) | 3 | **43.60** | 32.67 | 43.73 | +0.13 | 77.47 | 10.20 | 10.07 | **5.07** | 419 | **70.3** (`19.3` / `3.7` / `51.0`) | **62.3** |

## 2. Pre-Registered Hypothesis Verdicts (`H17-1`–`H17-4`)

- **H17-1 (GSM8K `####`-format bleed-through): PARTIALLY SUPPORTED (real bleed-through on high-LR RL arms, NOT a parser-only artifact).**
  - High-LR RL arms exhibit severe `####` bleed-through and `\boxed{}` loss: `jr1` drops `\boxed{}` from `88.20% -> 66.50%` (`-21.70 pp`) with `25.93%` `####` (`20.57%` without `\boxed{}`); `smooth_joint` has `16.77%` `####` without `\boxed{}`; `exp04_interleaved` has `17.93%`. Low-LR (`1e-6`) arms (`sequential`, `fixed_joint`, `aioli`) show minimal `####` (`0.07–1.30%`), yet still lose `11.1–11.3 pp` of `\boxed{}`!
  - **Crucially**, lenient `####`-fallback rescoring with `math-verify` recovers at most **`+0.53 pp`** (`jr1`: `35.97% -> 36.50%`; `0.00 pp` on `sequential`/`fixed_joint`/`aioli`) — ruling out the hypothesis that the MATH-500 drop is merely a scoring/parser artifact.
- **H17-2 (Truncation / verbosity collapse): REFUTED.**
  - Every trained arm truncates **less** than `base` (`7.47–9.20%` vs `base 9.80%`; `stage_sorted` `5.07%`), because mean generation length shrinks by **~43%** (`698.1 -> 379–397` tokens), matching short GSM8K rationales.
- **H17-3 (Genuine reasoning / chain-of-thought compression shift): SUPPORTED.**
  - Across every Exp 03 arm, **`58.3–64.5` items per cell (60%–70% of all `base ✓ -> trained ✗` regressions)** have a valid `\boxed{}` answer, are non-truncated, and are mathematically wrong — leaving `6.27–8.70 pp` of drop even after lenient `####` rescue.
- **H17-4 (Exp 04 `stage_sorted - interleaved`, `n = 3`, descriptive):**
  - Staging recovers `+7.53 pp [+3.05, +12.01]` `math-verify` (`+7.33 pp` lenient `####`) by simultaneously restoring `\boxed{}` (`+7.60 pp [+3.63, +11.57]`), cutting `####`-without-`\boxed{}` (`-7.87 pp [-13.79, -1.94]`), cutting truncation (`-4.60 pp [-7.18, -2.02]`), lengthening reasoning (`+31.72 [+13.71, +49.72]` tokens), and reducing boxed non-truncated wrong answers (`67.7 -> 51.0` items).
