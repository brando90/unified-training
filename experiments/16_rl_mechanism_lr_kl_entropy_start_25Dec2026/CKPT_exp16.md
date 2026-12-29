# CKPT: Exp 16 — Causal Within-RL LR & KL Anchoring Mechanism Study

**Last updated:** 12-29-2026 (`America/Los_Angeles`).
**Status:** COMPLETE on Sherlock (`H100_SXM5`) — **`9/9` DONE**, `0` failed. Cell `_5` finished by resume-eval job `57375954_5` (COMPLETED, exit `0`, `00:34:37`, ended `12-29 00:58`); `_6..8` COMPLETED in array `57077556` (ended `12-28 22:13`, `23:25`, `23:51`).
**Final harvest:** [`harvest_12-29-2026.json`](harvest_12-29-2026.json) (`sha256: 44e62f7719a30ce6cba4d044a7e2d1df5786ce73b26388817ee9a58b4af1d9e3`), `9/9` cells.
**Earlier interim harvest:** [`interim_harvest_12-28-2026.json`](interim_harvest_12-28-2026.json) (`sha256: c4f707614c29d43a2266437ddc1867d000189dfb0600afa1334dc7723ef9d16c`, `stage_sorted_logged_s1101..1103` `3/3` + `stage_sorted_rl_const_lr_s1101..1102` `2/3`).

## Cluster Job Tracking
- **Cluster:** Stanford Sherlock (`-p gpu`, `H100_SXM5`, `-t 02:30:00`, `--requeue`)
- **Slurm array job ID:** `57077556` (`--array=0-8`, frozen `PREREG.md` + QA-hardened Schulman $k_3$ KL + `M1` NLL at commit `a642f76`; staged `run_mech_exp16.py` `sha256: 3e9784634cbd1631141834b421e4dea5d8d9bd0db1c61e2b2ea14d6876e77720`)
- **Scratch root:** `/scratch/users/brando9/ut_jr1/exp16/`
- **Denominator:** `9/9` cells complete (`_0..8` DONE; `_5` via `57375954_5`).

## 12-29-2026 00:17 PST: cell `_5` hit the time limit, resubmitted as `57375954_5`
- **Array `57077556` final sacct (all 9 tasks, `ReqMem 64G`, `-t 02:30:00`):** `_0..4`, `_6..8` COMPLETED; `_5` (`stage_sorted_rl_const_lr_s1103`, job `57341063`, `sh04-01n07`) **TIMEOUT** at `02:30:21` (Slurm "CANCELLED DUE TO TIME LIMIT", SIGKILL, which is the array mail's `MaxSignal 9`). Not memory (max `MaxRSS` `48.98 GB` of 64 GB, on `_5` itself), not node (same node completed `_4`, `_6..8`), not preemption.
- **What was lost:** only part of `_5`'s evaluation. Training finished (`receipt.json` complete, `ckpt_100` and `state/` written `12-28 19:24`), `lc_000..100` evals done, `exp16_m1_nll.json` not yet written; the full suite on `ckpt_100` was killed at GSM8K `576/1319` (`19:43:47`). No result file is corrupt; `--resume` continues item by item.
- **Shared cause with the `57067819`, `57076513` (e14) and `57076742` (e16) "kills" of 12-25:** none. Those three were `scancel`led by this session while pending (0 s elapsed, `CANCELLED by 412530`); the `_5` timeout is a separate event: `-t 02:30:00` leaves too little room for a collapsed RL cell (train `2h10m`) plus evals. `57077523` (Exp 14, 16 cells) finished 16/16 COMPLETED.
- **Fix:** resubmitted only cell 5 from the committed `cells16.sbatch` (sha256 `899cd4a6...519a`), `sbatch --array=5 -t 02:30:00`: Slurm `57375954_5`, `--resume` reloads the final state (no retraining) and finishes the evals (~40 min expected). Mail to `brando.science@gmail.com`. Results for `_5` (`H16-1` verdict seed 1103) come from this job, and `results.md` is still `5/9` until it lands; `_6..8` (`rl_kl002`) are COMPLETED on Sherlock and not yet harvested.

## 12-29-2026 01:10 PST: `_5` finished, `_5..8` harvested, `9/9`
- **`57375954_5`:** sacct `COMPLETED`, exit `0:0`, `00:34:37`, `-t 02:30:00`, ended `12-29T00:58:00`. `eval/full_100/summary.json` has all benches `complete = true` (GSM8K `n = 1,319`, MATH-500 `500`, MMLU `14,042`, ARC-Easy `2,376`); `eval/exp16_m1_nll.json` written (`n_items = 1,319`, `nll_tok_mean = 2.949964`); `CELL_DONE` present.
- **Pre-registered verdicts** are in [`results.md`](results.md): `H16-1` (seed `1103` GSM8K `60.88%`, `-13.34 pp` vs `logged`) gives `REFUTED_OR_INCONCLUSIVE` by the frozen CI rule (`3/3` negative; CI `[-117.5, +46.0]`); `H16-2` CAUSAL NLL-DRIFT RESCUE is MET, Pareto bonus not met.
