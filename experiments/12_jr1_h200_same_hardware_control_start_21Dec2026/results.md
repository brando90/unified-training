# Exp 12 results — J-R1 same-hardware control (SNAP skampere2, H200)

**Status:** RUNNING (started 12-21-2026 15:15 PST)
**Last updated:** 12-21-2026 15:16 PST

Pre-registered question (`PREREG.md`, commit `206853f`, frozen 12-21-2026 15:12 PST): does J-R1 beat the lr-matched `sequential` baseline on GSM8K when both arms run on the same SNAP `skampere2` H200 stack? Primary contrast D = `jr1h200` − `seq5e6` (six paired seeds, 95% t interval, exact sign-flip p); secondary drift δ = `jr1h200` − Exp 03 `jr1` (H100).

| Phase | Status |
|---|---|
| PREREG frozen and pushed (`206853f`) | DONE 12-21-2026 15:12 PST |
| Manifest row registered (agents-config `befc55f`) | DONE 12-21-2026 |
| Three chains launched on `skampere2` | DONE 12-21-2026 15:15 PST (chain A started `jr1h200_s1101` on GPU 1) |
| Six `jr1h200` cells trained and evaluated | RUNNING, 0/6 `CELL_DONE`; two waves of three cells, expected to finish about 12-21-2026 21:00 to 23:00 PST (Exp 10 cells took 1.5 to 3 h each on shared GPUs) |
| Collect summaries, run `analyze_exp12.py` | PENDING (script and tests are written while the cells run, before any result is read) |
| `results.md` final, technical-report fragment, paper update, light quality-assurance pass | PENDING |

No Exp 12 result exists yet. Nothing in this file is a finding.

**TLDR-end:** [unified-training: Exp 12 J-R1 same-hardware control] RUNNING since 12-21-2026 15:15 PST: 0/6 cells done, PREREG pushed first; next is the analysis script and tests while the cells run.
