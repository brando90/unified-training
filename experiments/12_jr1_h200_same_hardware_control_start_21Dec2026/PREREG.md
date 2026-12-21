# Exp 12 PREREG — same-hardware control for the J-R1 versus sequential contrast (SNAP H200, start 21Dec2026)

**Date:** 12-21-2026 (Monday). **Frozen:** 12-21-2026 15:12 PST (17:12 CST on the Mac), before any Exp 12 cell started.
**Owner:** Claude Code (Sonnet 5.5) side session, for Brando (task relayed from the session that started it). **Compute:** Stanford Network Analysis Project (SNAP) host `skampere2`, $0.

**Why.** Exp 10 Part A measured J-R1 (the adaptive joint-mixing method of Exp 03) minus `sequential` at the matched learning rate (lr) 5e-6 on GSM8K: +3.71 percentage points (pp) [+0.43, +7.00], n = 6, 5/6 seeds positive, exact sign-flip p = 0.094. That contrast mixes hardware: the six J-R1 cells ran on Sherlock H100 (Exp 03), the six `sequential_lr5e-6` cells on SNAP `skampere2` H200 (Exp 10). The pre-registered drift check H10-A2 failed (one-seed anchors, H200 minus H100: −1.44 pp for frozen `sequential`, −2.88 pp for frozen `replay`; threshold 2.0 pp), so Exp 10 and paper v3.4 use only the direction of the contrast. A light quality-assurance pass on paper v3.4 found that the claim "J-R1 beats the lr-matched sequential baseline" therefore rests on direction alone. Exp 12 trains the six J-R1 cells again on the same H200 stack as the `sequential_lr5e-6` cells. The primary contrast becomes same-hardware, and the six paired J-R1 H200 minus H100 differences estimate the drift directly.

**How this tests the project goal.** The goal is a verdict on "joint training removes the need for separate post-training". The paper's one remaining positive J-R1 claim is that it beats an lr-matched sequential baseline on GSM8K. Exp 12 tests whether that claim survives removal of the hardware confound.

## Arm

| Arm | Config (unchanged) | Seeds | Cells |
|---|---|---|---|
| `jr1h200` | Exp 03 `experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/configs/protocol_v1/jr1.json` (method `jr1`, lr 5e-6, work target W = 3.2e7 forward-equivalent tokens, FROZEN protocol string), sha256 `00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05` | 1101–1106 | 6 |

`configs/jr1_lr1e-6.json` of Exp 10 is **not** used. It was run in Exp 10 as Part B (`interleaved_lr1e-6`): a fixed replayed Exp 04 schedule at lr 1e-6, not the adaptive J-R1 controller, so it adds nothing to a J-R1 versus sequential contrast at matched lr 5e-6. Changing J-R1's lr would also create a new treatment instead of re-running the Exp 03 one.

## Reference arms (existing, read from pinned files; no new run)

| Seed | `S200` = Exp 10 `sequential_lr5e-6`, H200 | `J100` = Exp 03 `jr1`, H100 | `C` = J100 − S200 (Exp 10 cross-hardware contrast) |
|---|---|---|---|
| 1101 | 62.17 | 62.40 | +0.23 |
| 1102 | 57.92 | 62.40 | +4.47 |
| 1103 | 57.09 | 63.15 | +6.07 |
| 1104 | 59.14 | 65.20 | +6.07 |
| 1105 | 63.61 | 62.93 | −0.68 |
| 1106 | 56.94 | 63.08 | +6.14 |
| mean | 59.48 | 63.19 | +3.71 (SD 3.13) |

GSM8K terminal accuracy in %, full evaluation at `ckpt_100` (1,319 items). Pins: the six `seq5e6_s*/eval/full_100/summary.json` files concatenated in seed order have sha256 `17498478f366551d82ac16b3e27c2ab8d9ad8b9a8b050437d03302badfa493c0`; the Exp 03 values come from `experiments/03_*/collect/cell_summaries_final.json`, sha256 `b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816` (`exp03["jr1_s<seed>"]["full"]["gsm8k"]["acc"]`). Base model GSM8K: 60.58.

## Hardware, code and environment (identical to the Exp 10 `seq5e6` cells)

- **Host:** SNAP `skampere2.stanford.edu`, NVIDIA H200 (8 GPUs, shared with other users' jobs; none of their processes is touched). Root `/lfs/skampere2/0/brando9/ut_exp10` (the Exp 10 root: same venv, data and model cache; new output folder `runs/12/`).
- **Code:** unified-training commit `7556ea4e3857d279fd0ae9854dafe17faa20deed` (the Exp 10 PREREG commit), checked out at `$ROOT/code` and clean except an untracked `CODE_COMMIT` marker; this is the checkout that ran the six `sequential_lr5e-6` cells. Nothing in it is edited; `run_chain12.sh` refuses to start if `HEAD` differs. The Exp 03 receipts cite trainer commit `22e2a426…` (not in the public history; no `repo_head` in the receipts), so the drift δ below includes any trainer difference between that commit and `7556ea4`, as the Exp 10 anchors did.
- **Environment:** Python 3.12.3, torch 2.6.0+cu124, transformers 4.57.6 (the Exp 03 H100 cells used the same torch and transformers versions and Python 3.12.1). Qwen2.5-1.5B revision `8faed761…`. Data check `receipts/data_check.json` is ok (26/26 files match the committed manifest). Evaluation backend `hf`.
- **Wrapper scripts** (this folder, `snap/`; copied to `$ROOT/bin/` on the host; they are Exp 10's `run_chain.sh` and `run_chain_anygpu.sh` with only the Exp 12 changes listed in their header): `run_chain12.sh` sha256 `a7f94b4a81d9bbf68dbe36c7a99ec472b764871d5a36f39f30efb2fbb9acb9bf`; `run_chain12_anygpu.sh` sha256 `6d00124fe84de17824ce86b8129c42829e2a44bd387280b5a710a4dbe12ec0fc`. They refuse to run unless the code commit, the method (`jr1`) and the config hash above match.
- **GPU free-memory guard:** a cell starts only when its GPU has ≥ 46,080 MiB (45 GiB) free. One cell peaks at about 35 GB (Exp 03 `jr1`: 34.7–35.0 GB; Exp 10 `sequential_lr5e-6`: 34.1–35.0 GB). The picker chooses the GPU with the most free memory that passes the guard and reads only `nvidia-smi`. Free memory on `skampere2` at 12-21-2026 15:07 PT: GPU 1 143,157 MiB (idle); GPUs 0, 3, 4, 6, 7: 50,518, 53,184, 52,268, 52,268, 52,268 MiB; GPU 2 35,294 MiB; GPU 5 21,198 MiB.
- **Layout (fixed now, independent of any outcome):** three chains of two cells through `run_chain12_anygpu.sh`: A = seeds 1101, 1104; B = seeds 1102, 1105; C = seeds 1103, 1106. A chain keeps the GPU its picker chose for both cells.
- **SNAP health check 12-21-2026 (`snap_health.sh --node skampere2`):** reachability, platform, shell paths, tools, `/lfs` disk (7.8 TB free), Kerberos, AFS and the renewal loop pass. Two failures are not relevant: the AFS-backed DFS disk is 99% full (999 GiB free) and `~/.claude` on SNAP is a directory rather than a symlink. This job reads and writes only local `/lfs` and runs no agent on SNAP.
- **Same host and SKU, not the same everything:** the Exp 10 cells ran on GPU 4 on 12-13-2026 and 12-14-2026 with other co-tenants; the Exp 12 cells run on whatever GPU the picker chooses on 12-21-2026. GPU-index and co-tenant effects are not separately estimated.

## Contrasts (GSM8K terminal accuracy in %, full evaluation at `ckpt_100`)

Statistics follow the repo convention: paired by seed; mean difference; 95% Student-t interval with df = n − 1 (t = 2.570582 at n = 6); exact two-sided sign-flip p over all 2^6 sign patterns. At n = 6, p ≤ 0.05 requires all six seeds to agree in sign (minimum p = 0.03125).

- **Primary D_i = J200_i − S200_i:** J-R1 on H200 (`jr1h200_s<seed>`, new) minus `sequential_lr5e-6` on H200 (`seq5e6_s<seed>`, Exp 10), seeds 1101–1106.
- **Secondary δ_i = J200_i − J100_i:** same seed and config, H200 stack minus the Exp 03 H100 stack. It is a combined hardware, driver, environment, trainer-commit and run-to-run-nondeterminism drift (J-R1's adaptive controller can also take a different path from the same seed).
- **Identity (exact, asserted by the analysis to 1e-9):** C_i = D_i − δ_i for every seed, so mean(D) − mean(δ) must equal the Exp 10 contrast, +3.71.

## Pre-registered decision rules (fixed before any Exp 12 result exists)

**H12-1 (primary).** Using D (n = 6):
- **SAME-HARDWARE CONFIRMED:** the lower bound of the 95% t interval is > 0 **and** the exact sign-flip p ≤ 0.05 (all six seeds positive).
- **DIRECTION ONLY:** not confirmed, mean D > 0 and at least 4 of 6 seeds positive.
- **NOT SUPPORTED:** otherwise (mean D ≤ 0, or at most 3 of 6 seeds positive). Labelled **REVERSED** if the upper bound of the interval is < 0.

Both confirmation criteria are required: the t interval assumes roughly normal seed differences, the sign-flip test does not, and asking for both keeps one outlying seed from carrying the claim either way.

**H12-2 (secondary, descriptive, never decisive).** Using δ (n = 6): report the mean, its 95% t interval, the exact sign-flip p and the number of negative seeds. Label **DRIFT PRESENT** if |mean δ| > 2.0 pp (the Exp 10 threshold applied to the six-seed mean), otherwise **WITHIN 2.0 PP**; add **EQUIVALENT WITHIN ±2.0 PP** if the 90% t interval (t = 2.015048) lies inside (−2.0, +2.0), a two one-sided test at 5%. δ is not subtracted from D, because D is already same-hardware.

**H12-3 (descriptive, no decision, no multiplicity correction).** The same paired contrast J200 − S200, and the same δ, on MATH-500, MMLU, ARC-Easy and WikiText negative log-likelihood (lower is better), to compare with the Exp 10 cross-hardware secondary contrasts (`experiments/10_*/secondary_output.json`).

## Sensitivity (computed before any data; `power_sim.py`, output in `power_sim_output.txt`)

Monte Carlo, n = 6 paired differences drawn Normal(mean, SD), 20,000 draws per row, rules H12-1 as written. The SD of D is unknown a priori; SD 3.1 is the observed SD of the Exp 10 cross-hardware contrast C, and the Exp 03 `jr1` − `sequential` pairs had SD about 1.5.

| True mean D | SD 2.0: CONFIRMED / DIRECTION ONLY / NOT SUPPORTED | SD 3.1: CONFIRMED / DIRECTION ONLY / NOT SUPPORTED |
|---|---|---|
| 0.0 pp | 0.014 / 0.294 / 0.693 | 0.013 / 0.298 / 0.689 |
| 1.0 pp | 0.099 / 0.619 / 0.282 | 0.056 / 0.530 / 0.414 |
| 2.0 pp | 0.337 / 0.607 / 0.057 | 0.150 / 0.661 / 0.189 |
| 3.0 pp | 0.649 / 0.347 / 0.004 | 0.320 / 0.619 / 0.061 |
| 3.71 pp | 0.819 / 0.180 / 0.001 | 0.466 / 0.510 / 0.025 |

The approximate 80%-power minimum detectable mean difference at n = 6 is 2.85 pp at SD 2.0 and 4.42 pp at SD 3.1. Stated before the data: (i) a true same-hardware advantage of 2 pp would be CONFIRMED only about 15% (SD 3.1) to 34% (SD 2.0) of the time, so DIRECTION ONLY is the modal outcome for a modest effect; (ii) DIRECTION ONLY occurs about 30% of the time when the true effect is zero, so it is reported as inconclusive and never as support for an advantage; (iii) no seeds are added within Exp 12.

## Stopping rule, failures and bounds

- **Fixed design.** Six cells, seeds 1101–1106, no seed added, dropped or replaced. Every planned cell is reported with its status (DONE, FAILED with reason, or UNSTARTED). No cell is rerun after any result is seen. No accuracy is read before all six cells have `CELL_DONE`; progress checks read only logs and process state.
- **Crashes.** A cell that exits non-zero (out of memory, preemption, host event) may be resumed **once** from its own checkpoint with `--resume` (the trainer's resume is atomic), by me after reading its log, and the resume is logged in `RUNS.md`. A second failure of the same cell is final: reported as FAILED with its reason. Code and configs are never edited.
- **Time bound.** The run stops 16 h after the first cell starts (waiting for GPU headroom counts). At the bound the chains receive SIGTERM and the result is reported as INCOMPLETE with no verdict.
- **No model calls in the run.** The cells and the Mac-side watcher are plain bash and Python. The watcher polls over the existing SSH connection every 20 min and exits, waking this session, when all six cells are done, a chain exits or refuses, three consecutive polls fail, or the time bound is reached. There is no automatic restart.
- **Weekly usage gate.** New LLM-driven phases of this task start only below 80% of the weekly all-model meter (73% at 12-21-2026 15:05 PT; the window resets 12-21-2026 23:00 PT). The Fable meter (100%) governs Fable calls; this task uses Sonnet 5.5 and the Codex quality-assurance pass.

## Analysis (written and unit-tested before any result is read)

`analyze_exp12.py` with `test_analyze_exp12.py` is committed before the first result is collected. It reads `collected/runs12/jr1h200_s*/eval/full_100/summary.json`, the six Exp 10 `seq5e6` summaries and the Exp 03 reference file (all sha256-pinned), prints every planned cell including missing ones, asserts the identity above, and writes `analysis_output.json` only when all six cells are complete. Only `summary.json`, `receipt.json`, `env.json`, `CELL_DONE` and `slurm.json` are collected from SNAP; no checkpoint, per-item dump or log is copied or committed.

## What would change the paper (rules fixed now; numbers recomputed from pinned files only)

- **SAME-HARDWARE CONFIRMED:** the Exp 10 paragraph and the abstract sentence report the same-hardware contrast as the primary evidence for "J-R1 beats lr-matched sequential on GSM8K"; the cross-hardware +3.71 becomes secondary; the hardware-drift limitation shrinks to n = 6 seeds, one task and one model scale.
- **DIRECTION ONLY:** the abstract and the Exp 10 paragraph say the same-hardware contrast is positive but not confirmed (mean, interval, seeds positive), and nothing in the paper says J-R1 "beats" the lr-matched baseline without that qualifier.
- **NOT SUPPORTED (or REVERSED):** the paper says plainly that J-R1 does not beat lr-matched sequential on the same hardware, attributes the Exp 03 `jr1` − `sequential` gain (+2.91 pp) to the lr confound, and retitles the affected claims.
- **Always:** the six-seed drift estimate δ replaces the one-seed anchors in the drift discussion; `paper/verify_paper_numbers.py` or `paper/robustness_checks.py` is extended so every new number is recomputed from the pinned files; the version line is bumped; no arXiv submission; the author block (B5) stays open.

## Amendments

Any change after the freeze commit is listed here with its timestamp and reason.

1. **12-21-2026 15:23 PST, operational only (no change to the design, decision rules, pinned hashes, analysis or stopping rule).** After the freeze the user set a model rule for all work on this task: only Sonnet 5.5, Opus 5.5 or Fable 5.2/5.1 may be used, nothing else. The quality-assurance pass that "Weekly usage gate" above attributes to Codex is therefore one pass by `claude-opus-5-5` at max effort (reported as "1 model, 1 stage"); no Codex, Gemini, Grok or Cursor model is used anywhere in Exp 12. The Fable meter is at 100%, so Fable is not used until it resets.
