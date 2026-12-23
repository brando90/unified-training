# Exp 10 results — learning-rate-matched controls (SNAP skampere2, H200)

**Collected 12-14-2026 (PT).** All 11/11 planned cells have `CELL_DONE` (12-14 PT: seq5e6 s1104 01:18, s1101 01:25, s1102 03:45, s1105 04:23, s1103 05:36, s1106 06:05; int1e6 s1101 03:10, s1103 03:34, s1102 05:45; anchor_seq1e6 06:57; anchor_replay 07:12). No failures, OOMs, reruns or resumes. Source of every number: `analyze_exp10.py` output (`analysis_stdout.txt`, `analysis_output.json`), independently recomputed by `paper/verify_paper_numbers.py` (summary-file sha256 `4291b2d2…d7d8`, output in `paper/verify_paper_numbers_output.txt`). Per-cell evals are in `collected/runs10/<cell>/eval/full_100/summary.json` (+ receipts; the item files and `log.jsonl` were archived on 12-20-2026, see `collected/runs10/ARCHIVED.md`). No checkpoints were copied. All contrasts use Exp 03/04 cells run on H100 against Exp 10 cells run on H200 (see H10-A2).

**Update 12-22-2026:** Exp 12 re-ran J-R1 on this H200 stack (`../12_jr1_h200_same_hardware_control_start_21Dec2026/results.md`): J-R1 minus lr-matched sequential, both on H200, is `+4.51 pp [+1.66, +7.36]` GSM8K (`6/6`, `p=0.03125`), SAME-HARDWARE CONFIRMED, and the six-seed J-R1 drift (H200 minus H100) is `+0.80 pp [-0.32, +1.91]`. The H10-A1 verdict below is the Exp 10 verdict as recorded on 12-14-2026 (direction holds); it is not edited.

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

**Verdict (prereg rules H10-A2, then H10-A1): DIRECTION HOLDS.** The hardware check is UNRELIABLE, so the pre-registered verdict uses only the direction of the contrast, and the direction is positive (5/6 seeds). The interval is reported but does not decide it. Caveats: the CI lower bound is only +0.43 pp; the sign-flip p = 0.094 at n = 6 (min 0.031) is not significant at 0.05; the Exp 03 headline +2.91 [+1.34, +4.47] became larger, not smaller, against the lr-matched baseline. Raising sequential's lr to 5e-6 did not help it: the Exp 03 sequential (lr 1e-6) minus sequential_lr5e-6 is +0.81 [−2.25, +3.87] GSM8K (4/6 seeds, p = 0.59; cross-hardware; the interval does not exclude an effect of a few points).
Secondary (descriptive): jr1 − sequential_lr5e-6 MATH-500 +0.80 [−1.71, +3.31]; MMLU +0.09 [−0.10, +0.28]; ARC-Easy −2.94 [−5.35, −0.53] (1/6 seeds positive). Retention vs base: sequential_lr5e-6 MMLU 60.80 vs 60.77 and ARC-Easy 73.48 vs 71.59 (no retention loss).

## H10-B1: Exp 04 arm − interleaved_lr1e-6, GSM8K, n = 3, descriptive
| Contrast | mean [95% t-CI] |
|---|---|
| **stage_sorted − interleaved_lr1e-6** | **+7.51 [+3.90, +11.11]** (3/3 positive) |
| interleaved (lr 5e-6, Exp 04) − interleaved_lr1e-6 | −2.83 [−4.72, −0.94] (0/3 positive) |
Other benchmarks, stage_sorted − interleaved_lr1e-6: MATH-500 +5.47 [−0.82, +11.76]; MMLU −0.00 [−0.30, +0.30]; ARC-Easy −8.01 [−12.63, −3.39].

**Verdict (prereg rule): WEAKENED.** The lower CI bound (+3.90) is above 0 but not above the +4 pp survival threshold (it misses by 0.10 pp), so the claim is neither "survives" nor "LR-dependent". The staging advantage shrinks from +10.34 (Exp 04, lr 5e-6) to +7.51 once interleaving gets its own lower lr; the 3/3-seed direction holds, but n = 3 (min p 0.25) and the hardware flag apply. Staging still costs ARC-Easy (−8.01), i.e. the retention trade-off is larger against the lower-lr (1e-6) interleaved arm.

## Summary
Does the staged/sequential-over-joint/interleaved win survive matched learning rates? (A) The J-R1 > sequential direction holds (5/6 seeds; thin, cross-hardware, interval not interpreted), and all other joint methods and staged replay also beat sequential_lr5e-6 descriptively. (B) The staged > interleaved gain survives in direction and size (+7.5 pp) but falls just under the pre-registered +4 pp lower-bound threshold, so it is WEAKENED, not refuted. Both verdicts carry the UNRELIABLE cross-hardware flag (replay anchor −2.88 pp).

## Registered secondary endpoint and compute (added 12-20-2026; `analyze_exp10_secondary.py`, output in `secondary_output.json`)

`PREREG.md` lists WikiText-103 NLL per token as a secondary metric for both contrasts and promises GPU-hours as wall time of one shared GPU. The first analysis reported neither. This supplement uses the same cells and the same pinned Exp 03/04 reference file. Lower NLL is better, so a positive contrast means the first arm is worse. Two numbers were computed independently by the Codex review seat and are reproduced here to six decimals (checked by `test_analyze_exp10.py`).

| Contrast (WikiText NLL per token) | n | mean [95% t-CI] | exact sign-flip p | seeds where the first arm is worse |
|---|---|---|---|---|
| `jr1` (Exp 03) minus `sequential_lr5e-6` | 6 | +0.001705 [+0.000573, +0.002837] | 0.0312 | 6/6 |
| `aioli` minus `sequential_lr5e-6` | 6 | +0.026180 [+0.024916, +0.027443] | 0.0312 | 6/6 |
| `smooth_joint` minus `sequential_lr5e-6` | 6 | -0.006279 [-0.007306, -0.005251] | 0.0312 | 0/6 |
| `fixed_joint` minus `sequential_lr5e-6` | 6 | +0.010573 [+0.009675, +0.011471] | 0.0312 | 6/6 |
| `replay` minus `sequential_lr5e-6` | 6 | -0.013564 [-0.014280, -0.012848] | 0.0312 | 0/6 |
| `sequential` (Exp 03, lr 1e-6) minus `sequential_lr5e-6` | 6 | +0.007087 [+0.006307, +0.007867] | 0.0312 | 6/6 |
| `stage_sorted` (Exp 04) minus `interleaved_lr1e-6` | 3 | -0.014114 [-0.014453, -0.013775] | 0.2500 | 0/3 |
| `interleaved` (Exp 04, lr 5e-6) minus `interleaved_lr1e-6` | 3 | -0.018522 [-0.018888, -0.018155] | 0.2500 | 0/3 |

1. J-R1 ends with slightly higher WikiText NLL than learning-rate-matched sequential (about 0.08 percent of the 2.1 nats per token level), in 6/6 seeds. This is the opposite direction from its GSM8K advantage, so the GSM8K gain is not accompanied by a language-modeling gain. The size is small.
2. `stage_sorted` has lower NLL than `interleaved` at 1e-6, in 3/3 seeds. Raising interleaved from 1e-6 to 5e-6 lowers its NLL further (the last row), so NLL moves with the learning rate, as GSM8K does.
3. The two H200 anchors differ from their H100 cells by -0.000039 (frozen sequential) and +0.000050 (frozen replay) nats per token, two orders of magnitude below the contrasts above. WikiText NLL is therefore not sensitive to the hardware drift that flagged the GSM8K contrasts. The pre-registration sets no NLL threshold, so this is descriptive.
4. Compute, as wall time of one GPU shared with other users' jobs (not dedicated GPU-hours): training plus full evaluation was 10.96 h for the six `sequential_lr5e-6` cells (1.11 h training and 0.72 h evaluation per cell), 8.66 h for the three `interleaved_lr1e-6` cells (2.06 h and 0.82 h), 1.15 h and 0.87 h for the two anchors, and 21.64 h for all 11 cells. The `lc_050` suite and queueing are excluded.

## Errata and clarifications (12-20-2026, after the four-reviewer QA)

1. **Freeze time.** `PREREG.md` line 3 reads "Frozen: 12-13-2026 23:00 PT, before any Exp 10 cell started". The file has exactly one commit, `7556ea4`, authored and committed 2026-12-13 22:40:18 -08:00, and `git diff 7556ea4 HEAD -- experiments/10_lr_matched_controls_snap_start_13Dec2026/PREREG.md` is empty, so the text has not changed since. The first cell (`seq5e6_s1101`) started at 22:46:55 PT and the second (`seq5e6_s1104`) at 22:50:38 PT (`slurm.json` and `env.json` in each cell), and every cell recorded `code_commit` `7556ea4`. The decision rules therefore predate every cell by about six minutes. The "23:00 PT" label is a nominal freeze time that is later than both the commit and the first two starts, and the sentence "the Sherlock runner was offline at 23:00 PT" (line 16) is written in the past tense yet sits in that same 22:40 commit, so it is also a nominal, not an observed, time (the commit message likewise says "frozen 23:00 PT"). `PREREG.md` is left unedited; read "frozen" as "frozen at commit `7556ea4`, 22:40 PT". No result existed before 01:18 PT on 12-14-2026.
2. **Verdict basis.** The H10-A2 override ("the verdict then uses only the direction of H10-A1") covers H10-A1 only. With the drift check failed, the A1 verdict is "direction holds" (5/6 seeds positive, mean +3.71 pp); the interval [+0.43, +7.00] is reported but does not decide it. H10-B1 is an interval rule, and its verdict is WEAKENED (lower bound +3.90 against the +4 threshold), reported with the cross-hardware caveat. `analyze_exp10.py` now prints these bases explicitly (amended 12-20-2026; no number changed).
3. **Labels.** The part B contrast compares `stage_sorted` at 5e-6 (H100, Exp 04) with `interleaved` at 1e-6 (H200, Exp 10), so only the interleaved arm is learning-rate lowered; it is "interleaved at its own lower rate", not "lr-matched" in the sense of equal rates. The base-model row in tables headed "H200" was evaluated on H100.
