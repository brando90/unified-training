# Branch audit — 11-30-2026

Audit of every remote branch other than `main` on https://github.com/brando90/unified-training. Compared with `origin/main` at `dd4f7a8` (Exp 03/04 third batch, `results.md` updated 11-25-2026).

No file from these branches was copied onto this change. Each branch is safe to delete after this documentation change is on `main`.

## Already ancestors of `main`

`git merge-base --is-ancestor` is true, and `git rev-list --count origin/main..<branch>` is 0. The branch tip is already in `main`'s history.

| Branch | Tip date | Tip |
|---|---|---|
| `codex/jr1-coordinator` | 2026-10-05 | `22f570aa` |
| `codex/jr1-followup-execution` | 2026-10-05 | `fdf4415f` |
| `codex/jr1-followup-plan` | 2026-10-05 | `aa00d3c8` |
| `ub9/g4utb-jr1-sherlock` | 2026-10-26 | `da4770bc` |
| `ub9/g4utc-record-codex-branches` | 2026-10-26 | `a5dbce93` |
| `ut/exp05-scratch` | 2026-10-26 | `62e12adc` |
| `ut/exp06-vision` | 2026-10-26 | `2ce624cb` |
| `ut/jr1-data` | 2026-10-20 | `c8111485` |
| `ut/jr1-eval` | 2026-10-20 | `41060822` |
| `ut/jr1-trainer` | 2026-10-20 | `85a82673` |

## Superseded by `main` (not ancestors, content already present)

| Branch | Unique commits | Why nothing was merged |
|---|---|---|
| `ut/jr1-sherlock` | 2 (`22e2a426`, `6d0e7992`, both 2026-10-27) | Same patches are already on `main` as `e7c48b9` and `dde4702` (`git patch-id --stable` matches). `CALIBRATION.md`, both `calibration.json` files, and `dev_grid.json` have the same blobs as `main`. Other differing files are older status text (10-05-2026 "0 cells" / "not launched") that `main` replaced, including `results.md` updated 11-25-2026. |
| `wip/mac-snapshot-10-22-2026/unified-training-main` | 1 (`4c1da640`, 2026-10-22) | The snapshot's `jr1_campaign.py` blob is identical to `main` (`1fbf69da`). The other differing files are the same older October status text. |

Lines that appear only on those two branches are stale denominators ("Completed: 0", "PREPARATION", "9 prospective cells") and an older `jr1_campaign.py`. Copying them would overwrite the 11-25-2026 Exp 03 (3/36) and Exp 04 (2/6) results and the current trainer.
