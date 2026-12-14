# Exp 10 results — learning-rate-matched controls (SNAP skampere2, H200)

**Collected 12-14-2026 (PT).** All 11/11 planned cells have `CELL_DONE` (12-14 PT: seq5e6 s1104 01:18, s1101 01:25, s1102 03:45, s1105 04:23, s1103 05:36, s1106 06:05; int1e6 s1101 03:10, s1103 03:34, s1102 05:45; anchor_seq1e6 06:57; anchor_replay 07:12). No failures, OOMs, reruns or resumes. Source of every number: `analyze_exp10.py` output (`analysis_stdout.txt`, `analysis_output.json`), independently recomputed by `paper/verify_paper_numbers.py` (summary-file sha256 `4291b2d2…d7d8`, output in `paper/verify_paper_numbers_output.txt`). Per-cell evals are in `collected/runs10/<cell>/eval/full_100/summary.json` (+ item files, `log.jsonl`, receipts). No checkpoints were copied. All contrasts use Exp 03/04 cells run on H100 against Exp 10 cells run on H200 (see H10-A2).

## Arms (GSM8K terminal accuracy, %, mean [95% one-sample t-CI])
| Arm | n | GSM8K | MATH-500 | MMLU | ARC-Easy |
|---|---|---|---|---|---|
| sequential_lr5e-6 (H200) | 6 | 59.48 [56.55, 62.41] | 35.17 [33.07, 37.27] | 60.80 [60.68, 60.91] | 73.48 [72.11, 74.85] |
| interleaved_lr1e-6 (H200) | 3 | 65.93 [65.22, 66.65] | 38.13 [36.13, 40.14] | 60.87 [60.81, 60.93] | 74.97 [73.30, 76.64] |

Base: GSM8K 60.58, MATH-500 45.20, MMLU 60.77, ARC-Easy 71.59.

## H10-A2 hardware/code drift (H200 − H100, seed 1101)
| Anchor | GSM8K Δ | MATH-500 Δ | MMLU Δ | ARC-E Δ |
|---|---|---|---|---|
| frozen sequential (lr 1e-6): 59.89 vs 61.33 | −1.44 | −0.20 | +0.05 | −0.08 |
| frozen replay (lr 5e-6): 62.40 vs 65.28 | −2.88 | +1.00 | +0.01 | +0.25 |

Rule: any |Δ| > 2.0 pp ⇒ cross-hardware contrasts UNRELIABLE. The replay anchor has |Δ| = 2.88 > 2.0, so **UNRELIABLE**. Per PREREG, the verdict then uses only the direction of H10-A1 with the caveat stated. Both anchors are lower on H200 (n=1 each). In both H10-A1 and H10-B1 the H200 arm is the subtrahend, so a systematic H200 penalty would, if real, OVERSTATE both the H10-A1 contrasts and the H10-B1 contrast (corrected after Gemini QA round 4; an earlier draft had the H10-A1 sign backwards). Drift is not subtracted (PREREG).

## H10-A1 (primary): Exp 03 arm − sequential_lr5e-6, GSM8K, n = 6, paired
| Contrast | mean [95% t-CI] | exact sign-flip p | seeds positive |
|---|---|---|---|
| **jr1 − sequential_lr5e-6** | **+3.71 [+0.43, +7.00]** | 0.09375 | 5/6 |
| aioli | +5.24 [+2.64, +7.85] | 0.03125 | 6/6 |
| smooth_joint | +5.12 [+2.35, +7.89] | 0.03125 | 6/6 |
| fixed_joint | +4.33 [+0.81, +7.85] | 0.06250 | 5/6 |
| replay | +5.85 [+2.33, +9.37] | 0.03125 | 6/6 |
| sequential (lr 1e-6, Exp 03) | +0.81 [−2.25, +3.87] | 0.59375 | 4/6 |

**Verdict (prereg rule): SURVIVES LR matching** (CI excludes 0 and is positive, direction used because the hardware check is UNRELIABLE). Caveats: the CI lower bound is only +0.43 pp; the sign-flip p = 0.094 at n = 6 (min 0.031) is not significant at 0.05; the Exp 03 headline +2.91 [+1.34, +4.47] became larger, not smaller, against the lr-matched baseline. Raising sequential's lr to 5e-6 did not help it: the Exp 03 sequential (lr 1e-6) minus sequential_lr5e-6 is +0.81 [−2.25, +3.87] GSM8K (4/6 seeds, p = 0.59; cross-hardware).
Secondary (descriptive): jr1 − sequential_lr5e-6 MATH-500 +0.80 [−1.71, +3.31]; MMLU +0.09 [−0.10, +0.28]; ARC-Easy −2.94 [−5.35, −0.53] (1/6 seeds positive). Retention vs base: sequential_lr5e-6 MMLU 60.80 vs 60.77 and ARC-Easy 73.48 vs 71.59 (no retention loss).

## H10-B1: Exp 04 arm − interleaved_lr1e-6, GSM8K, n = 3, descriptive
| Contrast | mean [95% t-CI] |
|---|---|
| **stage_sorted − interleaved_lr1e-6** | **+7.51 [+3.90, +11.11]** (3/3 positive) |
| interleaved (lr 5e-6, Exp 04) − interleaved_lr1e-6 | −2.83 [−4.72, −0.94] (0/3 positive) |
Other benchmarks, stage_sorted − interleaved_lr1e-6: MATH-500 +5.47 [−0.82, +11.76]; MMLU −0.00 [−0.30, +0.30]; ARC-Easy −8.01 [−12.63, −3.39].

**Verdict (prereg rule): WEAKENED.** The lower CI bound (+3.90) is above 0 but not above the +4 pp survival threshold (it misses by 0.10 pp), so the claim is neither "survives" nor "LR-dependent". The staging advantage shrinks from +10.34 (Exp 04, lr 5e-6) to +7.51 once interleaving gets its own lower lr; the 3/3-seed direction holds, but n = 3 (min p 0.25) and the hardware flag apply. Staging still costs ARC-Easy (−8.01), i.e. the retention trade-off is larger against the lower-lr (1e-6) interleaved arm.

## Summary
Does the staged/sequential-over-joint/interleaved win survive matched learning rates? (A) The J-R1 > sequential result survives (and all other joint methods and staged replay also beat sequential_lr5e-6 descriptively). (B) The staged > interleaved gain survives in direction and size (+7.5 pp) but falls just under the pre-registered +4 pp lower-bound threshold, so it is WEAKENED, not refuted. Both verdicts carry the UNRELIABLE cross-hardware flag (replay anchor −2.88 pp).
