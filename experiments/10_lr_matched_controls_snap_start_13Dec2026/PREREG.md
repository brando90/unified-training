# Exp 10 PREREG — learning-rate-matched controls for the two biggest reviewer objections (SNAP, start 13Dec2026)

**Date:** 12-13-2026 (Sunday). **Frozen:** 12-13-2026 23:00 PT, before any Exp 10 cell started.
**Owner:** Grok Bot (unified-training executor), for Brando. Claimed in `brando90/agent-sync` `assistants/experiment-claims.md`.
**Why:** Exp 09 (`experiments/09_*/results.md` §4–§5) names two confounds a reviewer will raise first. (a) Exp 03's `sequential` was dev-selected at lr 1e-6, while staged `replay`, `smooth_joint` and `jr1` ran at 5e-6, so "joint beats sequential" may be an LR artifact. (b) Exp 04's `interleaved` was only run at 5e-6, so "staging beats joint" may be an LR artifact too. This experiment removes both.

## Arms (only `optimizer.lr` changes; configs derived by `snap/make_configs.py`, hashes in `configs/SHA256SUMS`)

| Part | Arm | Config | Seeds | Cells | Compared against |
|---|---|---|---|---|---|
| A | `sequential_lr5e-6` | `configs/sequential_lr5e-6.json` (= protocol_v1 `sequential.json`, lr 1e-6 → 5e-6) | 1101–1106 | 6 | Exp 03 arms, same seeds (W = 3.2e7) |
| A | H200 anchor: frozen `sequential` (lr 1e-6) | protocol_v1 `sequential.json` | 1101 | 1 | Exp 03 `sequential_s1101` (H100) |
| A | H200 anchor: frozen `replay` (lr 5e-6) | protocol_v1 `replay.json` | 1101 | 1 | Exp 03 `replay_s1101` (H100) |
| B | `interleaved_lr1e-6` | `configs/jr1_lr1e-6.json` + Exp 04 schedule `schedule_jr1_9001.jsonl` (sha256 db3c4c6e…7192), order interleaved | 1101–1103 | 3 | Exp 04 `interleaved` / `stage_sorted` (lr 5e-6), same seeds |

Part B needs the Exp 04 schedule file, which exists only on Sherlock scratch. It runs once the schedule is copied hash-verified (the Sherlock runner was offline at 23:00 PT). If it cannot be copied, Part B stays BLOCKED; it is never regenerated, because a regenerated schedule would be a different treatment.

## Compute and hardware (deviation from Exp 03/04, disclosed up front)
- SNAP `skampere2` NVIDIA H200 (Hopper sm_90, same architecture as the Sherlock H100_SXM5 used for Exp 03/04). Exp 03/04 used H100. The two anchors measure the combined hardware + environment drift.
- Trainer: `jr1` package at main (the public tree; the `*.py` trainer files are unchanged since 10-21-2026). The Exp 03/04 receipts cite trainer commit `22e2a426…`, which is not in the public history. This is disclosed and covered by the anchors.
- The GPUs are shared with other users' running jobs (no idle GPU on skampere1/2/3 at 22:30 PT). `snap/run_chain.sh` starts a cell only when the GPU has ≥45 GiB free (~34 GB peak + margin). No other user's process is touched. Wall time is therefore longer than on Sherlock; GPU-h are reported as wall time × 1 GPU.
- Expected: 8 Part A cells at ~1.1–1.3 dedicated-H100 GPU-h each, roughly 2–3× longer when sharing. $0; no paid compute; no Cursor cloud.

## Hypotheses and pre-registered decision rules
Statistics: paired by seed. Mean difference with a 95% Student-t CI (df = n−1) and an exact two-sided sign-flip p. Primary metric: GSM8K terminal accuracy (full eval at ckpt_100). Secondary: MATH-500, MMLU, ARC-Easy, WikiText NLL.

**H10-A1 (primary, LR confound of "joint beats sequential").** Contrast: `jr1(Exp 03) − sequential_lr5e-6`, GSM8K, n = 6.
- If the CI excludes 0 and is positive: the J-R1 advantage over sequential **survives** LR matching.
- If the CI includes 0 or is negative: the Exp 03 `jr1 − sequential` result (+2.91 pp) is **attributed to the LR confound**.
- Same rule, reported descriptively, for `aioli`, `smooth_joint`, `fixed_joint` and `replay` minus `sequential_lr5e-6`.

**H10-A2 (hardware/code drift).** For each anchor, the GSM8K difference H200 − H100 at seed 1101.
- If either |Δ| > 2.0 pp, cross-hardware contrasts are flagged UNRELIABLE. The verdict then uses only the direction of H10-A1, with the caveat stated.
- If both |Δ| ≤ 2.0 pp, cross-hardware contrasts are used as is.
- Drift is not subtracted (n = 1 anchor per arm is too noisy to correct with).

**H10-B1 (LR confound of "staging beats joint").** Contrast: `stage_sorted(Exp 04) − interleaved_lr1e-6`, GSM8K, n = 3 (descriptive; minimum p = 0.25).
- If the lower CI bound is > +4 pp: "staging beats interleaving" **survives** LR matching.
- If the CI includes 0: the claim becomes **LR-dependent**, and Exp 09's verdict row is downgraded.
- Otherwise: **weakened** (report as is).

**Retention side conditions** (reported, not decisive): ARC-Easy and MMLU versus base 71.59 / 60.77, using the Exp 03 criteria.

## Complete denominators
All 8 (Part A) + 3 (Part B) cells are reported, including failures, OOMs and unstarted cells, with their reason. No cell is rerun after its result is seen. A crashed cell may be resumed once from its own checkpoint (`--resume`); this is logged.

## Analysis
`analyze_exp10.py` (written before results; committed with them) reads `runs/10/*/eval/full_100` and the Exp 03/04 cells from `experiments/03_*/collect/cell_summaries_final.json` (sha256 pinned in Exp 09's verifier).

## What would change the paper
- If H10-A1 is attributed to LR: the abstract says the Exp 03 "joint beats sequential" result is an LR artifact. Only retention differences remain.
- If H10-B1 is LR-dependent: the headline "staging beats joint" weakens to "at lr 5e-6".
