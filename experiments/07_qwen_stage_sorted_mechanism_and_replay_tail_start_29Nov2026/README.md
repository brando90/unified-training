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
- [test_exp07.py](test_exp07.py) — CPU unit tests
- [configs/](configs/) — `exp07_cosine.json`, `exp07_constant.json`
- [cells07.sbatch](cells07.sbatch), [submit_exp07.sh](submit_exp07.sh) — Sherlock submission scripts (`#SBATCH --mail-type=END,FAIL`)
- [results.md](results.md), [CKPT_exp07.md](CKPT_exp07.md) — live tracking and continuation checkpoint
