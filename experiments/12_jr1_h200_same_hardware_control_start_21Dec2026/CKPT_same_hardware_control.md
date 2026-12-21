# J-R1 same-hardware control: execution checkpoint

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/CKPT_same_hardware_control.md>
Created: 12-21-2026 15:12 PST
Last updated: 12-21-2026 15:12 PST
Status: PREREG frozen, launch pending

## Goal
Does J-R1 beat the lr-matched `sequential` baseline on GSM8K when both arms run on the same SNAP `skampere2` H200 stack (Exp 10's +3.71 pp contrast mixed H100 and H200)?

## What ran
- 12-21-2026 15:12 PST: read the shared rules, Exp 10 harness and paper scripts; checked the SNAP gateway and host (stack at `7556ea4`, venv, data and hashes intact, GPU 1 idle); wrote the PREREG, the two chain wrappers and `power_sim.py`. No cell has started.

## Results
none yet

## Stuck / blocked
nothing

## Next steps
1. Commit and push the PREREG to `main`, then copy `snap/run_chain12*.sh` to `/lfs/skampere2/0/brando9/ut_exp10/bin/` and launch chains A, B, C (see `RUNS.md` once written).
2. While the cells run: write `analyze_exp12.py` and `test_analyze_exp12.py`, commit them before collecting any result.
3. After six `CELL_DONE`: collect summaries, run the analysis, write `results.md`, the technical-report fragment and the paper update, then run the light quality-assurance pass.

## Brando to-do
none
