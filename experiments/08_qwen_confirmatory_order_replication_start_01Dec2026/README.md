# Exp 08: Confirmatory Fresh-Seed Replication of Qwen2.5-1.5B Objective Ordering (12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/README.md>
**Created:** 12-01-2026
**As of:** 12-20-2026 (status line updated; the body below is the 12-01-2026 pre-launch record)
**Status:** COMPLETE - `9/9` Sherlock `H100_SXM5` cells run and collected 12-13-2026 (array `54358695`; see [results.md](results.md)). At launch, 0/9 had run and [PROTOCOL.md](PROTOCOL.md) frozen before any measured update.

## Scientific Question

Do the large `n = 3` (`1101-1103`) matched-microbatch ordering effects observed on `Qwen/Qwen2.5-1.5B` in [Exp 04](../04_qwen_matched_exposure_schedules/results.md) (`stage_sorted minus interleaved = +10.34 pp [+6.34, +14.33]` on GSM8K test `n = 1,319`, `+7.53 pp [+3.05, +12.01]` on MATH-500 test `n = 500`, `-2.23 pp [-2.92, -1.55]` on ARC-Easy test `n = 2,376`) and [Exp 07](../07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/results.md) (`joint_prefix_rl_tail` GSM8K `72.48%`, ARC-Easy `61.83%`) replicate out-of-sample on **three fresh seeds (`1104, 1105, 1106`)** and achieve confirmatory paired significance (`p = 0.03125`, `n = 6` paired seeds `1101-1106`, `df = 5`)?

## Prospective Matrix (`3` schedule conditions x `3` fresh seeds `1104-1106` = `9` `H100_SXM5` cells)

1. `interleaved` (array tasks `0, 3, 6`): exact Exp 04 interleaved replay of `schedule_jr1_9001.jsonl` (`1,279` actions: `352 PT, 326 SFT, 200 DPO, 401 RL`, cosine `lr = 5e-6`, `configs/jr1.json`).
2. `stage_sorted` (array tasks `1, 4, 7`): exact Exp 04 `PT -> SFT -> DPO -> RL` stage-sorted replay of `schedule_jr1_9001.jsonl` (`--order stage_sorted`, cosine `lr = 5e-6`, `configs/jr1.json`).
3. `joint_prefix_rl_tail` (array tasks `2, 5, 8`): exact Exp 07 replay (`878` interleaved `PT + SFT + DPO` actions followed by `401` final `RL` actions, `schedule_joint_prefix_rl_tail.jsonl`, `--order interleaved`, cosine `lr = 5e-6`, `configs/exp07_cosine.json`).

Seeds `1101-1103` are sealed in Exp 04 and Exp 07 and are never rerun. Expected compute is `1.2-1.4` H100 GPU-hours per cell (`~10.8-12.6` H100 GPU-hours total).

## Directory Layout

- [PROTOCOL.md](PROTOCOL.md): frozen hypotheses, measurement contract, primary and secondary decision rules, and complete-denominator policy (`sha256: 27730bd92ad086fc7bd6473af89ab0157829025330e2094654e812a0c6249ed3`).
- [configs/](configs/): byte-exact frozen configs `jr1.json` (`sha256: 00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05`) and `exp07_cosine.json` (`sha256: 25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3`).
- [build_schedules.py](build_schedules.py): fail-closed schedule staging script verifying `schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`) and generating/verifying `schedule_joint_prefix_rl_tail.jsonl` (`sha256: 94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`).
- [cells08.sbatch](cells08.sbatch), [submit_exp08.sh](submit_exp08.sh): Sherlock `H100_SXM5` array `0-8` runner and submitter (`#SBATCH --mail-type=END,FAIL`, `#SBATCH --mail-user=brando.science@gmail.com`).
- [collect_exp08.sh](collect_exp08.sh): Sherlock collection script producing `collect/cell_metrics.json` and `collect/jr1_exp08_results_<stamp>.tgz` + `.sha256` without model weights or optimizer states.
- [analyze_exp08.py](analyze_exp08.py): fail-closed pooled analysis (`n = 3` fresh `df = 2`, `n = 3` historical `df = 2`, `n = 6` pooled `df = 5` + exact sign-flip `p`, plus `n = 6` paired contrasts vs Exp 03 methods), Markdown tables, and grid-enabled Matplotlib plots.
- [test_exp08.py](test_exp08.py): deterministic CPU unit checks (`CUDA_VISIBLE_DEVICES=""`).
- [results.md](results.md), [CKPT_exp08.md](CKPT_exp08.md): live denominator tracking and execution checkpoint.
- [plan/plan.md](plan/plan.md), [plan/helpers/qa.md](plan/helpers/qa.md), [plan/STAGE1_DONE.md](plan/STAGE1_DONE.md), [plan/FIX_DONE.md](plan/FIX_DONE.md): Sherlock runbook, post-Exp 08 roadmap, mid-QA prompt, Stage 1 handoff receipt, and Stage 1 QA fix summary.
