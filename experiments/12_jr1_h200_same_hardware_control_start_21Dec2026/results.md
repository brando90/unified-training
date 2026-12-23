# Exp 12 results — J-R1 same-hardware control (SNAP skampere2, H200)

**Status:** DONE. All 6/6 planned cells finished (`CELL_DONE`) and were collected 12-22-2026 22:29 PST.
**Last updated:** 12-22-2026 23:02 PST (all times PST; the Mac that supervised the run shows CST, two hours later). Light QA of commit `2034b56` done; its fixes are in the next commit.

**Verdict (pre-registered H12-1): SAME-HARDWARE CONFIRMED.** J-R1 (the adaptive joint-mixing controller of Exp 03) beats the learning-rate-matched `sequential` baseline on GSM8K (the grade-school math benchmark, 1,319 items) when both arms run on the same SNAP (Stanford Network Analysis Project) `skampere2` H200 stack: **D = +4.51 percentage points (pp) [+1.66, +7.36]**, 95% Student-t interval, 6/6 seeds positive, exact sign-flip p = 0.03125. Both pre-registered criteria hold (lower bound > 0 and p ≤ 0.05). The six-seed J-R1 drift between GPU types is **δ = +0.80 pp [−0.32, +1.91]** (5/6 seeds positive, p = 0.15625): label **WITHIN 2.0 PP; EQUIVALENT WITHIN ±2.0 PP** (90% interval [−0.08, +1.67]).

Pre-registered question (`PREREG.md`, commit `206853f`, frozen 12-21-2026 15:12 PST, before the first cell started at 15:15:00 PST): does J-R1 beat the lr-matched `sequential` baseline on GSM8K once hardware is matched? Exp 10's cross-hardware contrast (J-R1 on H100 minus `sequential_lr5e-6` on H200) was +3.71 pp [+0.43, +7.00], 5/6 seeds, p = 0.09375, and its hardware-drift check had failed (one-seed anchors).

Source of every number: `analyze_exp12.py` (`analysis_stdout.txt`, `analysis_output.json`, sha256 `8ed8ef4b…60d3`), unit-tested (`test_analyze_exp12.py`, 33 passed), and recomputed independently by `paper/verify_paper_numbers.py` (summary-file sha256 `14f271a9…35dd`, output in `paper/verify_paper_numbers_output.txt`) and `paper/robustness_checks.py`.

## Denominator: 6 planned, 6 DONE, 0 FAILED, 0 UNSTARTED
| Seed | Cell start (`env.json` stamp, 12-21-2026) | `CELL_DONE` (12-21-2026) | Train h | Eval h | GSM8K (correct / 1,319) | Resumes |
|---|---|---|---|---|---|---|
| 1101 | 15:15:03 | 17:31:27 | 1.39 | 0.68 | 63.99 (844) | 0 |
| 1102 | 15:25:03 | 17:57:36 | 1.65 | 0.70 | 64.06 (845) | 0 |
| 1103 | 15:35:03 | 18:09:36 | 1.72 | 0.66 | 63.91 (843) | 0 |
| 1104 | 17:31:29 | 20:24:46 | 1.85 | 0.79 | 63.99 (844) | 0 |
| 1105 | 17:57:39 | 20:37:23 | 1.75 | 0.72 | 64.14 (846) | 0 |
| 1106 | 18:09:38 | 21:09:56 | 1.89 | 0.86 | 63.84 (842) | 0 |

`CELL_DONE` modification times read on the host with `stat -c %Y` at 12-22-2026 22:29 PST: 1797903087, 1797904656, 1797905376, 1797913486, 1797914243, 1797916196 (the order above). The pre-registered 16 h bound is epoch 1797952500 (07:15:00 PST 12-22-2026); the last cell finished 10 h 5 min before it, and the whole run took 5 h 55 min from the first start. No failure, `REFUSED`, "train did not complete", out-of-memory or resume appears in the three chain logs. Chains: A = 1101, 1104; B = 1102, 1105; C = 1103, 1106, all three on GPU 1 of `skampere2` (three cells at a time, peak 34.6–35.1 GB each). Compute: 10.24 h training plus 4.41 h evaluation, summed over the six cells (wall time of one GPU shared by three of these cells; not dedicated GPU-hours).

## GSM8K per seed (%, full evaluation at `ckpt_100`)
J200 = Exp 12 `jr1h200` (H200); S200 = Exp 10 `sequential_lr5e-6` (H200); J100 = Exp 03 `jr1` (H100).

| Seed | J200 | S200 | J100 | D = J200 − S200 | δ = J200 − J100 | C = J100 − S200 |
|---|---|---|---|---|---|---|
| 1101 | 63.99 | 62.17 | 62.40 | +1.82 | +1.59 | +0.23 |
| 1102 | 64.06 | 57.92 | 62.40 | +6.14 | +1.67 | +4.47 |
| 1103 | 63.91 | 57.09 | 63.15 | +6.82 | +0.76 | +6.07 |
| 1104 | 63.99 | 59.14 | 65.20 | +4.85 | −1.21 | +6.07 |
| 1105 | 64.14 | 63.61 | 62.93 | +0.53 | +1.21 | −0.68 |
| 1106 | 63.84 | 56.94 | 63.08 | +6.90 | +0.76 | +6.14 |
| mean (SD) | 63.99 (0.11) | 59.48 (2.79) | 63.19 (1.04) | **+4.51** (2.72) | **+0.80** (1.06) | +3.71 (3.13) |

The identity C = D − δ holds per seed (|error| < 1e-9), and mean C = +3.7149 reproduces the committed Exp 10 H10-A1 mean. Base model GSM8K: 60.58.

| Contrast (GSM8K, n = 6) | mean pp [95% t-CI] | exact sign-flip p | seeds positive |
|---|---|---|---|
| **H12-1 D = jr1(H200) − sequential_lr5e-6(H200)** | **+4.51 [+1.66, +7.36]** | 0.03125 | 6/6 |
| H12-2 δ = jr1(H200) − jr1(H100) | +0.80 [−0.32, +1.91]; 90% [−0.08, +1.67] | 0.15625 | 5/6 |
| Exp 10 cross-hardware C = jr1(H100) − sequential_lr5e-6(H200) | +3.71 [+0.43, +7.00] | 0.09375 | 5/6 |

**Reading, in the pre-registered order.** (H12-1) lower bound +1.66 > 0 and p = 0.03125 ≤ 0.05, so the claim "J-R1 beats lr-matched sequential on GSM8K" is confirmed on the same hardware; it is no longer a cross-hardware direction. (H12-2) |mean δ| = 0.80 < 2.0 pp, and the 90% interval lies inside (−2.0, +2.0): the J-R1 drift from H100 to H200 is small and, if anything, upward. δ is not subtracted from D, because D is already same-hardware; the Exp 10 +3.71 is the same-hardware +4.51 minus 0.80 pp of drift. The one-seed anchors of Exp 10 were for other arms (frozen sequential −1.44 pp, frozen replay −2.88 pp) and moved the other way, so the six-seed J-R1 estimate does not transfer to them.

## H12-3 (descriptive, no decision, no multiplicity correction): other benchmarks
Positive = J-R1 better, except WikiText negative log-likelihood (NLL, nats per token), where positive = J-R1 worse.

| Metric | D same-hardware | δ drift | C cross-hardware (Exp 10) |
|---|---|---|---|
| MATH-500 (pp) | +2.27 [−0.36, +4.90], p 0.09375, 5/6 | +1.47 [−0.91, +3.84], p 0.18750, 4/6 | +0.80 [−1.71, +3.31], p 0.53125, 3/6 |
| MMLU (pp) | +0.15 [+0.01, +0.30], p 0.03125, 6/6 | +0.07 [−0.09, +0.23], p 0.34375, 4/6 | +0.09 [−0.10, +0.28], p 0.43750, 3/6 |
| ARC-Easy (pp, length-normalized) | −1.15 [−3.35, +1.05], p 0.31250, 2/6 | +1.79 [−1.35, +4.93], p 0.34375, 4/6 | −2.94 [−5.35, −0.53], p 0.06250, 1/6 |
| WikiText NLL | +0.0017 [+0.0005, +0.0029], p 0.03125, 6/6 | +0.0000 [−0.0002, +0.0002], p 0.71875, 4/6 | +0.0017 [+0.0006, +0.0028], p 0.03125, 6/6 |

Arm means on H200, mean [95% one-sample t-CI], n = 6: J-R1 GSM8K 63.99 [63.88, 64.10], MATH-500 37.43 [35.49, 39.37], MMLU 60.95 [60.79, 61.12], ARC-Easy 72.33 [70.51, 74.15]; `sequential_lr5e-6` (Exp 10) 59.48 [56.55, 62.41], 35.17 [33.07, 37.27], 60.80 [60.68, 60.91], 73.48 [72.11, 74.85]. Base: 60.58, 45.20, 60.77, 71.59.

Reading: on the same hardware J-R1's ARC-Easy deficit against lr-matched sequential is smaller than the cross-hardware −2.94 and its interval includes zero; its WikiText NLL stays slightly worse in 6/6 seeds (the language-modeling cost seen in Exp 10); its MMLU is marginally higher (+0.15). J-R1's own mean ARC-Easy on H200 (72.33) is above base (71.59), whereas on H100 it was 70.54, below base (the Exp 03 retention failure); the stack difference (+1.79 [−1.35, +4.93]) is not significant, so the sign of J-R1's ARC-Easy shortfall against base is not stable across the two stacks.

## Robustness (post hoc; `paper/robustness_checks.py`, output `paper/robustness_checks_output.txt`)
- **Margin.** The smallest per-seed D is +0.53 pp (seed 1105: 7 of 1,319 items). p = 0.03125 is the minimum attainable at n = 6 and needs all six seeds positive, so the CONFIRMED label rests on that seed staying positive. Every leave-one-seed-out 95% interval (df = 4) still excludes zero (lowest lower bound +0.58 pp; leave-one-out means +4.03 to +5.31).
- **Multiplicity.** As for the paper's other confirmatory contrasts, p = 0.03125 cannot pass a Bonferroni split of 0.05 over three confirmatory contrasts (0.0167), but the 98.33% t interval [+0.59, +8.43] still excludes zero.
- **Power.** At the observed SD of the differences (2.72 pp) the 80%-power minimum detectable effect is 3.90 pp for a t test and 4.87 pp for the sign-flip gate itself, against an observed +4.51 pp. PREREG's `power_sim.py` said the design could not resolve effects below about 4 pp.
- **Seed spread.** J-R1's H200 accuracies are nearly seed-independent (SD 0.11 pp, against 1.04 pp for the same configuration on H100 and 2.79 pp for sequential), so most of the spread in D comes from the sequential arm. The six cells are not duplicates: controller actions per cell range 1,214–1,315 and RL optimizer steps 379–403 (mean 393, against 392 on H100; PT 355, SFT 312, DPO 192), and the six cells end with different correct counts (842–846). Item-level check (post hoc, added after the light QA; `item_level_check.py`, output `item_level_check_output.txt`; the per-item files are not committed, their sha256 sums are in the output): the six J-R1 cells disagree pairwise on 235–295 of the 1,319 GSM8K items (mean 21.1%) and 621 items are solved by some but not all six, yet their totals are 842–846 correct (SD 1.4 items); the six sequential cells disagree on 283–345 items (23.1%) with totals 751–839 (SD 36.8 items). So the cells are distinct models, and the cause of J-R1's tight totals on H200 is not identified (an untested reading: J-R1's larger RL exposure brings every seed to a common GSM8K level while the sequential cells stop short of it; the same configuration spread 1.04 pp on H100).

## Run integrity (all checked before the analysis)
- Host `skampere2.stanford.edu`, NVIDIA H200 (every `env.json` and evaluation device), Python 3.12.3, torch 2.6.0+cu124, transformers 4.57.6, evaluation backend `hf`; code commit `7556ea4e3857d279fd0ae9854dafe17faa20deed` (host checkout, read at 22:29 PST) and every receipt's `repo_head`; config sha256 `00a61b20…8b05` equals Exp 03 `jr1.json`; wrapper scripts `run_chain12.sh` `a7f94b4a…acb9bf` and `run_chain12_anygpu.sh` `6d00124f…ec0fc` match the PREREG; Exp 10 `sequential` summaries hash `17498478…c0` and the Exp 03 reference file `b3d66983…5816` match their pins (asserted by the analysis).
- All six evaluations are complete on all four benchmarks plus WikiText (GSM8K n = 1,319 each). No accuracy was read before all six cells had `CELL_DONE` (progress checks read only logs and process state).
- Collected files: only `summary.json` (36), `receipt.json`, `env.json`, `slurm.json`, `protocol_config.json` and `CELL_DONE` per cell (624 KB), copied twice (watcher staging and a direct rsync) and found identical by `diff -r`. No checkpoint, per-item dump or log was copied or committed; the host keeps 34 GB per cell (204 GB in all). Deleting the checkpoints is irreversible, so it waits for Brando's go-ahead, and the light QA reviewer advised keeping them while the seed-spread question (below, Caveats) is open.
- **Connectivity gap.** The Mac lost its route to SNAP between 18:16 PST (last good poll) and 18:37 PST (first failed poll) on 12-21-2026 (the SNAP gateway accepted connections but sent no SSH greeting) and regained it 22:28 PST on 12-22-2026, about 28 h. The cells run detached on the host and were unaffected: all six finished by 21:09:56 PST on 12-21-2026, inside the 16 h bound, so the bound and the stopping rule did not bind. The bound was judged on host file times, not on when the Mac could collect. The first watcher exited 4 at 19:18 PST (three failed polls); its link-aware replacement exited 4 at 22:37 PST (3 h link-down allowance) and at 07:15 PST on 12-22-2026, when the 16 h bound passed with the link down and its stop notice said cell status was unverified (it was in fact complete, as the host showed on 12-22-2026 22:29 PST). Each exit was re-armed with a longer allowance, two `[RUN WATCH]` stop notices were mailed, and the last watcher staged the files and exited 0 when the route returned; no model call was used.

## Caveats
1. n = 6 seeds, one task (GSM8K, in-distribution: the SFT and RL stages train on its training split), one model scale (Qwen2.5-1.5B), one hardware pair. The sign-flip criterion is at its minimum attainable p and the closest seed has a margin of 0.53 pp.
2. "Same stack" is not "same everything": the Exp 10 sequential cells ran on 12-13/14-2026 on GPU 4 beside other jobs, the Exp 12 cells on 12-21-2026 on GPU 1, three at a time. GPU-index and co-tenant effects are not estimated separately, and δ bundles hardware, driver, environment, the trainer commit (Exp 03 receipts cite `22e2a426`, Exp 12 runs `7556ea4`) and run-to-run nondeterminism.
3. Matched work is not matched exposure: J-R1 realizes 393 RL optimizer steps (PT 355, SFT 312, DPO 192) against 163 RL steps (PT 717, SFT 1,018, DPO 133; six-cell mean, range 157–168) for the lr-matched sequential cells of Exp 10, about 2.4 times as many (138 was the Exp 03 sequential at lr 1e-6, not the comparator here). Exp 12 does not address this confound, and staged replay, with the fewest RL steps, still beats J-R1 (Exp 03). `paper/robustness_checks.py` prints both counts.
4. H12-3 contrasts are descriptive with no multiplicity correction. Exp 12 does not test J-R1 against staged replay (it lost in Exp 03) or Part B of Exp 10 (the staging claim keeps its cross-hardware caveat).

## What this changes
Paper v3.4 → v3.5 (`paper/main.tex`): the J-R1 versus lr-matched sequential contrast is now primary same-hardware evidence (the PREREG rule for CONFIRMED); the Exp 10 cross-hardware +3.71 becomes secondary; the six-seed drift replaces the one-seed anchors in the J-R1 drift discussion; the hardware caveat for that contrast is dropped while the Part B caveat stays. The paper's headline (no joint method beats staged replay) is unchanged. No arXiv submission; the author block (B5) stays open. A follow-up with more seeds is for Brando to decide; none was launched.

## Quality assurance
Light QA, **1 model, 1 stage**. The user's model rule allows only Sonnet 5.5, Opus 5.5 and Fable 5.2 or 5.1, so the usual opposite model family was not available: one pass by `claude-opus-5-5` at max effort (a probe call listed only `claude-opus-5-5` in its `modelUsage`) through the mega-QA runner, on a throwaway snapshot of the pinned commit `2034b56` (12-22-2026 22:46 to 22:56 PST, 589 s; the other three seats were not requested, so the runner's overall status reads INCOMPLETE by design). The seat is `ok` and its verdict is **MERGE** (no Blocker). It independently recomputed D, delta, C, the intervals, the exact p values, the labels, the pins and the robustness numbers, ran the 33 tests, and found the cell-integrity claims consistent with the committed files. Findings: Major 1 (the exposure caveat quoted the Exp 03 sequential's 138 RL steps; the Exp 10 comparator has 163), Major 2 (the paper's Methods still said two confirmatory contrasts), and seven Minor items (stale records, ARC-Easy and drift wording, watcher exit codes, two weakly tested thresholds, checkpoint deletion, the seed-spread question). All were fixed or answered in the follow-up commit: [`light_qa/TRIAGE.md`](light_qa/TRIAGE.md); report [`light_qa/report_claude_opus55.md`](light_qa/report_claude_opus55.md); question and seat file in the same folder. Reviewer's Task B: CONDITIONAL (on the exposure qualifier and the seed-spread explanation, both now in the paper); Task C: 4/10 at a top venue, a better fit for TMLR or a workshop (no action; no submission is planned). Fix, retest, stop: no second pass.

## Reproduce
```
rsync -a -m skampere2:/lfs/skampere2/0/brando9/ut_exp10/runs/12/ experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/collected/runs12/ --include='*/' --include='summary.json' --include='receipt.json' --include='env.json' --include='CELL_DONE' --include='slurm.json' --include='protocol_config.json' --exclude='*'
python3 experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/analyze_exp12.py
python3 paper/verify_paper_numbers.py && python3 paper/robustness_checks.py
```

**TLDR-end:** [unified-training: Exp 12 J-R1 same-hardware control] DONE 6/6 cells: J-R1 beats lr-matched sequential on the same H200 stack by +4.51 pp [+1.66, +7.36] GSM8K, 6/6 seeds, p = 0.03125, SAME-HARDWARE CONFIRMED; six-seed drift +0.80 pp [−0.32, +1.91], within 2.0 pp.
