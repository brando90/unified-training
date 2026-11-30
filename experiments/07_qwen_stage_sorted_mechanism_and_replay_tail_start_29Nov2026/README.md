# Exp 07: `stage_sorted` mechanism & RL-tail PT replay (`Qwen2.5-1.5B`)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/README.md>

**Question:** Why did Exp 04 `stage_sorted` (`PT -> SFT -> DPO -> RL`) beat `interleaved` by `+10.34 pp` GSM8K (`73.44%` vs `63.10%`) and `+7.53 pp` MATH-500 (`43.60%` vs `36.07%`) at identical microbatches, and can adding light PT replay during the RL tail cure `stage_sorted`'s `-4.63 pp` ARC-Easy forgetting while keeping `~73%` GSM8K?

**Status:** RUNNING — `12/12` cells submitted and queued on Sherlock `H100_SXM5` (`54133409_[0-11]`, launched `11-29-2026 18:56 PST`).
**Last updated:** 11-29-2026

## Arms (`4` arms × `3` paired seeds `1101–1103` = `12` H100 cells)

1. `joint_prefix_rl_tail` (cosine `5e-6`): 878 joint `(PT+SFT+DPO)` actions first → 401 `RL` actions last.
2. `stage_sorted_rl_pt_replay` (cosine `5e-6`): `264 PT -> 326 SFT -> 200 DPO -> (88 PT + 401 RL uniformly interleaved)`.
3. `rl_first_then_joint_suffix` (cosine `5e-6`): 401 `RL` actions first → 878 `(PT+SFT+DPO)` actions last (recency-overwrite control).
4. `stage_sorted_const_lr` (constant `5e-6`, 2% warmup): exact Exp 04 `stage_sorted` order without cosine LR decay.

## Structure

- [PROTOCOL.md](PROTOCOL.md) — frozen hypotheses, measurement contract, and execution rules
- [build_schedules.py](build_schedules.py) — deterministic schedule generator + multiset/progress invariants
- [test_exp07.py](test_exp07.py) — CPU unit tests (including constant-LR vs cosine-LR replay smoke)
- [configs/](configs/) — `exp07_cosine.json` (`sha256: 25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3`), `exp07_constant.json` (`sha256: e0bae0fcc8ee49c94ec84d9ac6c28bb95046a41311d636186d6713cc19aab752`)
- [cells07.sbatch](cells07.sbatch), [submit_exp07.sh](submit_exp07.sh) — Sherlock submission scripts (`#SBATCH --mail-type=END,FAIL`)
- [results.md](results.md), [CKPT_exp07.md](CKPT_exp07.md) — live tracking and continuation checkpoint

## Pre-collection analysis specification (clarifies `PROTOCOL.md` without modifying frozen runs)

- **Pinned schedule hashes:** `joint_prefix_rl_tail` `94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`, `stage_sorted_rl_pt_replay` `febfbd1334ddc2b882c83ae0e3b8d8e136b9b425f196b562633709120e582957`, `rl_first_then_joint_suffix` `d0319ddb8a506e491ecbb84a54bc1a684eb6b514e57688f521fa6312b28e9fb9`, `stage_sorted_const_lr` `47d5ac67d729aad3ad7a431df8cb042d080bd2c56b16737c82e30172f04f84b3`. Because `cells07.sbatch` passes `--order interleaved` for all four arms (`jr1.train` writes `"method": "replay_interleaved"` into `receipt.json`), the future `analyze_exp07.py` must key arms by directory + `(schedule_sha256, config_sha256)` fail-closed against these exact hashes. Also note `stage_sorted_rl_pt_replay` ends on a `PT` step (`lr = 5e-7`) at action `1,278` (`((488+1)*88)//489 = 88 > (488*88)//489 = 87`).
- **`H7-2` (`stage_sorted_rl_pt_replay`) LR-clock disclosure:** Moving `88 PT` rows into the RL tail starts `SFT` at action `264` (vs `352`), `DPO` at `590` (vs `678`), and `RL` at `790` (`61.8%`) vs `878` (`68.6%`), slightly shifting intermediate stage LRs under the positional cosine clock; `_reclock` retains only `objective, i, ids, progress` (dropping `purpose` since no adaptive sweeps run during replay).
- **`H7-3` (`rl_first_then_joint_suffix`) `ckpt_025` readout:** Because action-indexed `ckpt_025` (`~320 < 401`) falls purely inside the initial RL block before any suffix `PT/SFT/DPO` update, `analyze_exp07.py` will report `lc_gsm8k` at `ckpt_025` alongside terminal `100%` metrics to separate lack of initial SFT/DPO warm-up (plus high initial LR `~5e-6 -> 3.5e-6`) from suffix overwrite.
- **`H7-4` (`stage_sorted_const_lr`) complete interval partition:** Let `d = stage_sorted_const_lr - Exp04_stage_sorted` on GSM8K (`n=3`): `d <= -4.0 pp` implicates cosine LR decay during RL; `-4.0 < d < -2.0 pp` is partial/ambiguous LR sensitivity; `|d| <= 2.0 pp` indicates stage ordering dominates; `d > +2.0 pp` indicates cosine decay *hurt* `stage_sorted` (reinforcing stage ordering). Also disclose that `exp07_constant.json` keeps `5e-6` during `SFT` and `DPO` as well as `RL`.
