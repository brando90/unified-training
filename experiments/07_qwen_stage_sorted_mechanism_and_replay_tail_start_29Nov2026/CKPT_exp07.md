# CKPT: Exp 07 collection and analysis (11-30-2026)

**Status:** COMPLETE. Continue from [results.md](results.md); do not resubmit the 12-cell array.

- **Jobs:** Sherlock array `54133409_[0-11]` (`jr1-e07`), all `COMPLETED` exit `0:0`, elapsed `1:10:11`–`2:37:45`. Submitted `11-29-2026 18:56:43 PT` from `/scratch/users/brando9/ut_jr1/exp07/`. Last cell `CELL_DONE` at `11-30-2026 6:48:51 AM PT`.
- **Trainer code:** `22e2a426a4bd40fa83e825f0b0d498af9a300ba0` (from `jobs.txt`). Protocol freeze `f32cce8`. Launch commit `078a31c`.
- **Collect:** Official campaign `collect.sh` does not walk `exp07/runs`. Packed with `collect_exp07.sh` into `/scratch/users/brando9/ut_jr1/exp07/collect/jr1_exp07_results_20261130_112322.tgz` (sha256 `394be062965a873791fc7a7e4d27afd7eac53530f5770827f5dbaaf1fe485c25`, 419 files, 21,125,820 bytes) at `11-30-2026 11:23:22 AM PT`. All 12 cells verified: `CELL_DONE`, `receipt.status=complete`, pinned schedule/config SHA-256s, full and lc denominators exact, 0 flags.
- **Analysis:** `analyze_exp07.py` keys arms by directory + hashes; writes `analysis/analysis_final.json` and the three PNG plots. Pre-registered outcomes: H7-1 PASS, H7-2 FAIL, H7-3 FAIL (GSM8K clause holds, ARC 2/3), H7-4 supported.
- **Do not:** relaunch `54133409`, spend new credits, start Mega QA in this checkpoint, or touch ub9sc/Antigravity RL jobs.
