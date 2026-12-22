# Exp 13 run log (Sherlock)

## Array 56695172 (first submission, 2026-12-21 evening, `cells13.sbatch` as committed, 53 cells, 2:30:00, no GPU constraint)
- 11 COMPLETED (metrics.json present): exp08_stage_sorted_s1105, exp08_joint_prefix_rl_tail_s1106, exp04_interleaved_s1101, base_8shot, exp03_jr1_s1101..s1104, exp03_replay_s1102, exp03_sequential_s1105, exp03_sequential_s1106 (tasks 4, 8, 9, 15, 16-19, 23, 32, 33).
- 40 FAILED, exit 1:0: CUDA out of memory in `nll_pass` (`eval_exp13.py` line 74, batch 16, logits cast to float) on RTX 2080 Ti (10.75 GB, tried 2.92 GiB with 2.65 GiB free) and TITAN Xp (12 GB, tried 3.51 GiB). Deterministic on those cards. Every task on an RTX 3090 or V100 finished. The generation phase had finished before the OOM in several cells (task 52: 57 min lost).
- 2 TIMEOUT at 2:30:00: tasks 0 and 3 on a Tesla P100 (sh02-12n04), at about generation 440/1319. The slowest finished task (4, V100) took 2:24:46.

## Resubmission, array 56709476 (2026-12-22 04:03 PST)
- Cells: the 42 without metrics.json, task ids `0-3,5-7,10-14,20-22,24-31,34-52` (same ids as the cells13.tsv line number minus one), throttle `%10`.
- Command (the committed `cells13.sbatch`, byte-identical, only Slurm options overridden; no code, evaluator or manifest change):
  `sbatch -J e13r -t 04:00:00 -C 'GPU_MEM:24GB|GPU_MEM:32GB' -A sanmi --array=0-3,5-7,10-14,20-22,24-31,34-52%10 cells13.sbatch`
- Constraint `GPU_MEM:24GB|GPU_MEM:32GB` (feature names from `sinfo -o %f`): RTX 3090 (24 GB) and the 32 GB V100 nodes (V100_PCIE, V100_SXM2, V100S_PCIE). It excludes the 2080 Ti (11 GB), TITAN Xp (12 GB), P100 (16 GB) and the 16 GB V100_SXM2 nodes. Time limit 4:00:00 (above the 2:24 that a V100 task nearly hit at 2:30).
- Same partition `gpu`, account `sanmi`, 1 GPU, 8 CPUs, 64 GB, mail to brando.science@gmail.com. Nothing deleted; the cells resume from their cached `samples_r*.jsonl.gz` where the first run wrote them.
- Done when `out/<tag>/metrics.json` exists for all 53 cells (check: `for t in $(cut -f1 cells13.tsv); do [ -f out/$t/metrics.json ] || echo $t; done`).
