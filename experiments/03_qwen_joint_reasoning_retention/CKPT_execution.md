# Pretrained joint reasoning and retention: execution checkpoint

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/03_qwen_joint_reasoning_retention/CKPT_execution.md>
Created: 10-05-2026 10:25 PDT
Last updated: 11-29-2026
Status: COMPLETE — 37/37 CELLS VERIFIED ON SHERLOCK H100_SXM5

- Canonical home: `experiments/03_qwen_joint_reasoning_retention`.
- Protocol v1 frozen (`7b391ce`); code commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`, `H100_SXM5`, `W = 3.2e7` forward-equivalent tokens per cell.
- All 36 training cells + 1 untouched base evaluation (`50782976_[0-36]`) completed Nov 4–28, 2026 (`0` failed, `0` interrupted, `0` unstarted; `42.09` total H100 GPU-h).
- Final collection archive on Sherlock: `/scratch/users/brando9/ut_jr1/collect/jr1_results_20261129_184459.tgz` (sha256 `9c09d4ca4e15a005570e27e7ac4f8a7b42528c37e336828bfb8c965ce085b60b`), compact verified bundle `collect/cell_summaries_final.json` (sha256 `9db0a1fdebddd280f68aa105f660462ff2ce45b8e8929a7fa6fa7d024be2fd86`), and `analysis/analysis_final.json`.
- Next: follow-up mechanistic dissection in `experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/`.
