# Exp 17 Results: Zero-GPU-Hour Mechanistic Audit of the MATH-500 Drop Below Base

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/17_math500_drop_mechanism_audit_start_26Dec2026/results.md>
**Status:** **COMPLETE & QA-HARDENED** (`43/43` retained `items_math500.jsonl` files audited on Sherlock CPU, `21,500` completions, `has_math_verify = True`, `0` GPU-hours, `$0.00` spend; hardened per Round-3 2-stage `agy` Mid QA with two-sided H17-3 conditional accuracy, `math-verify` pre-rescue quantification, and strictly disjoint 4-way loss partition).
**Input/Output Provenance:** [`analysis_exp17.json`](analysis_exp17.json) (`sha256: a4296c8502d36e093f4133fb2e7405d2f38a70dc4a0ba05cf19b00f85643c4f7`; `0` raw completions stored; full 43-file SHA-256 manifest inside).
**Last updated:** 12-26-2026 (`America/Los_Angeles`).

## 1. Per-Arm MATH-500 Decomposition (`n = 500` items per cell)

| Arm | Cells | `math-verify` (%) | Hendrycks (%) | Valid `\boxed{}` (%) | $P(\text{ok}\mid\text{box},\neg\text{tr})$ (%) | Plain no-box (%) | `####` w/o box (%) | `mv` pre-rescued `####` (pp) | Trunc. (%) | Disjoint Lost (`tr`/`h4`/`pl`/`vbn`) | Net `vbn` (`gain-lost`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `exp03_base` | 1 | **45.20** | **40.40** | **88.20** | **49.77** | 3.40 | 0.00 | 0.00 | 9.80 | — | — |
| `exp03_sequential` (`1e-6`) | 6 | 37.73 | 30.43 | 77.13 | 41.10 | 15.30 | 0.07 | 0.03 | 7.57 | 91.8 (`4.0`/`0.2`/`23.2`/`64.5`) | `-18.2` |
| `exp03_replay` (`5e-6`) | 6 | 38.30 | 28.63 | 71.63 | 42.21 | 15.33 | 5.63 | 3.40 | 7.60 | 93.5 (`4.2`/`6.0`/`23.5`/`59.8`) | `-11.2` |
| `exp03_fixed_joint` (`1e-6`) | 6 | 38.53 | 32.00 | 76.87 | 42.70 | 14.57 | 1.13 | 0.37 | 7.47 | 88.7 (`3.2`/`3.0`/`20.7`/`61.8`) | `-13.3` |
| `exp03_smooth_joint` (`5e-6`) | 6 | 38.03 | 27.63 | 70.07 | 41.26 | 4.77 | 16.77 | 7.87 | 8.87 | 91.8 (`6.8`/`20.2`/`5.7`/`59.2`) | `-15.2` |
| `exp03_aioli` (`1e-6`) | 6 | 38.93 | 32.20 | 77.07 | 43.04 | 13.90 | 1.30 | 0.47 | 7.73 | 86.8 (`3.3`/`2.8`/`19.7`/`61.0`) | `-13.8` |
| `exp03_jr1` (`5e-6`) | 6 | 35.97 | 24.37 | 66.50 | **38.27** | 4.07 | **20.57** | **8.93** | 9.20 | 96.5 (`7.3`/`25.2`/`5.7`/`58.3`) | **`-20.0`** |
| `exp04_interleaved` (`5e-6`) | 3 | 36.07 | 26.00 | 69.80 | 38.75 | 2.67 | 17.93 | 8.20 | 9.67 | 99.3 (`6.7`/`20.3`/`4.7`/`67.7`) | **`-24.0`** |
| `exp04_stage_sorted` (`5e-6`) | 3 | **43.60** | 32.67 | 77.47 | **44.94** | 7.40 | 10.07 | 6.13 | **5.07** | **70.3** (`3.7`/`9.7`/`6.0`/`51.0`) | **`+2.0`** |

## 2. Pre-Registered Hypothesis Verdicts (`H17-1`–`H17-4`, Strictly Graded Against `PREREG.md`)

- **H17-1 (GSM8K `####`-format bleed-through as primary parser mechanism): REFUTED on pre-registered gate (`3/6` Exp 03 arms `>= +5 pp`, incremental lenient rescue `<= +0.53 pp`); secondary `####` bleed-through confirmed on `5e-6` arms.**
  - High-LR RL arms show large `####` bleed-through (`jr1` `20.57%` `####` without `\boxed{}`, `smooth_joint` `16.77%`, `exp04_interleaved` `17.93%`), and `math-verify` *already* pre-rescues `+7.87` to `+8.93 pp` of those unboxed `####` answers (explaining why Hendrycks `is_equiv`, which strictly requires `\boxed{}`, drops up to `-16.03 pp` on `jr1` while `math-verify` drops `-9.23 pp`); additional lenient `####` rescoring adds `<= +0.53 pp`. Meanwhile, low-LR (`1e-6`) arms (`sequential`, `fixed_joint`, `aioli`) emit `<1.30%` `####` yet still lose `11.1–11.3 pp` of `\boxed{}` via plain non-boxed non-truncated outputs (`13.90–15.30%` vs `base 3.40%`).
- **H17-2 (Truncation / verbosity collapse): REFUTED.**
  - Every trained arm truncates **less** than `base` (`7.47–9.20%` vs `base 9.80%`; `stage_sorted` `5.07%`) as mean completion length shrinks by `43.1%–45.7%` (`698.1 -> 379–397` tokens).
- **H17-3 (Genuine reasoning loss even among valid non-truncated `\boxed{}` outputs): SUPPORTED (two-sided verified).**
  - Conditional accuracy $P(\text{correct} \mid \text{valid\_boxed}, \neg\text{trunc})$ drops from **`49.77%`** (`base`) to **`38.27%–43.04%`** across all six Exp 03 arms (`-6.73` to `-11.50 pp`), and the two-sided net flip count inside that stratum (`gained_valid_boxed_nontrunc - lost_valid_boxed_nontrunc`) is strictly negative in **6/6 Exp 03 arms** (`-11.2` to `-20.0` items/cell; `-24.0` on `exp04_interleaved`).
- **H17-4 (Exp 04 `stage_sorted - interleaved`, `n = 3`, descriptive):**
  - Staging recovers `+7.53 pp [+3.05, +12.01]` `math-verify` by reversing **both** mechanisms simultaneously: restoring conditional accuracy among valid non-truncated `\boxed{}` outputs (`38.75% -> 44.94%`, flipping net boxed items from `-24.0` to `+2.0`), restoring `\boxed{}` (`+7.67 pp`), cutting `####`-without-`\boxed{}` (`-7.87 pp`), and cutting truncation (`-4.60 pp`).
