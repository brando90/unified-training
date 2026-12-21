# J-R1 same-hardware control: execution checkpoint

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/CKPT_same_hardware_control.md>
Created: 12-21-2026 15:12 PST
Last updated: 12-21-2026 15:21 PST
Status: RUNNING (launched 12-21-2026 15:15 PST; 0/6 cells done)

## Goal
Does J-R1 beat the lr-matched `sequential` baseline on GSM8K when both arms run on the same SNAP `skampere2` H200 stack (Exp 10's +3.71 pp contrast mixed H100 and H200)?

## What ran
- 12-21-2026 15:12 PST: read the shared rules, Exp 10 harness and paper scripts; checked the SNAP gateway and host (stack at `7556ea4`, venv, data and hashes intact, GPU 1 idle); wrote the PREREG, the two chain wrappers and `power_sim.py`. No cell had started at that point.
- 12-21-2026 15:12 PST: PREREG pushed (`206853f`). 15:15 PST: manifest row (agents-config `befc55f`), wrappers copied to the host and guard-tested, three chains launched (PIDs 2803296, 2803297, 2803298), Mac watcher armed (log `~/Documents/agent-reports/12-21-2026-unified-training-exp12/watch.log`). Chain A started `jr1h200_s1101` on GPU 1 at 15:15:01 PST.
- 12-21-2026 15:21 PST: `analyze_exp12.py` and `test_analyze_exp12.py` written and committed before any result was collected (`python3 -m pytest -q test_analyze_exp12.py`: 32 passed, 1 skipped until results exist).

## Results
none yet

## Stuck / blocked
nothing

## Next steps
1. After six `CELL_DONE` (the watcher wakes the session): collect summaries, run the analysis, write `results.md`, the technical-report fragment and the paper update, then run the light quality-assurance pass.

## Brando to-do
none
