# J-R1 same-hardware control: execution checkpoint

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/CKPT_same_hardware_control.md>
Created: 12-21-2026 15:12 PST
Last updated: 12-22-2026 23:02 PST
Status: DONE (6/6 cells complete and collected; results pushed in `2034b56`; light QA by `claude-opus-5-5` returned MERGE with two Major findings, fixed in the follow-up commit)

## Goal
Does J-R1 beat the lr-matched `sequential` baseline on GSM8K when both arms run on the same SNAP `skampere2` H200 stack (Exp 10's +3.71 pp contrast mixed H100 and H200)?

## What ran
- 12-21-2026 15:12 PST: read the shared rules, Exp 10 harness and paper scripts; checked the SNAP gateway and host (stack at `7556ea4`, venv, data and hashes intact, GPU 1 idle); wrote the PREREG, the two chain wrappers and `power_sim.py`. No cell had started at that point.
- 12-21-2026 15:12 PST: PREREG pushed (`206853f`). 15:15 PST: manifest row (agents-config `befc55f`), wrappers copied to the host and guard-tested, three chains launched (PIDs 2803296, 2803297, 2803298), Mac watcher armed (log `~/Documents/agent-reports/12-21-2026-unified-training-exp12/watch.log`). Chain A started `jr1h200_s1101` on GPU 1 at 15:15 PST.
- 12-21-2026 15:21 PST: `analyze_exp12.py` and `test_analyze_exp12.py` written and committed before any result was collected.
- 12-21-2026 17:31 to 21:09 PST: all six cells reached `CELL_DONE` (s1101 17:31:27, s1102 17:57:36, s1103 18:09:36, s1104 20:24:46, s1105 20:37:23, s1106 21:09:56), inside the 16 h bound, with no failure, refusal or resume.
- 12-21-2026 18:37 PST (first failed poll; last good poll 18:16) to 12-22-2026 22:28 PST: the Mac's route to SNAP was down (gateway silent; the watcher exited 4 at 19:18, 22:37 and 07:15 PST on 12-22 and was re-armed each time; two stop notices mailed); the cells were unaffected. After the route returned the six result files were collected (12-22-2026 22:29 PST), checked against the PREREG pins and the analysis was run.
- 12-22-2026 22:30 to 22:55 PST: `analyze_exp12.py` (33 tests pass), `paper/verify_paper_numbers.py` and `paper/robustness_checks.py` extended and re-run; paper updated to v3.5; `results.md`, the technical-report fragment and the READMEs written.

## Results
H12-1 SAME-HARDWARE CONFIRMED: J-R1 minus lr-matched sequential, both on H200: +4.51 pp [+1.66, +7.36] GSM8K, 6/6 seeds, exact sign-flip p = 0.03125 (closest seed +0.53 pp). H12-2: six-seed J-R1 drift H200 minus H100 +0.80 pp [-0.32, +1.91], WITHIN 2.0 PP, EQUIVALENT WITHIN ±2.0 PP. Details, secondary metrics and caveats: `results.md`.

## Stuck / blocked
nothing

## Next steps
1. Done: light QA (`claude-opus-5-5`, max effort, 1 model, 1 stage) and its fixes; see `light_qa/TRIAGE.md`.
2. Append the completion line to `~/agent-sync/coding/log.md` and send the `[RUN DONE]` mail once [p 9/10].
3. Checkpoints (`ckpt_*`, `state*`, about 34 GB per cell, 204 GB in all) under `/lfs/skampere2/0/brando9/ut_exp10/runs/12/` are still on the host: the reviewer advised keeping them until the seed-spread question is settled; delete them when Brando agrees [p 5/10].

## Brando to-do
- Decide whether to spend more compute: six more J-R1 and sequential seeds on one GPU type would tighten D (the all-seeds sign-flip gate is at its minimum p and the closest seed has a +0.53 pp margin) [p 4/10]. Nothing was launched.
