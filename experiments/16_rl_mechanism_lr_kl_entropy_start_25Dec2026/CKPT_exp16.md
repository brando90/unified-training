# CKPT: Exp 16 — Causal Within-RL LR & KL Anchoring Mechanism Study

**Last updated:** 12-28-2026 (`America/Los_Angeles`).
**Status:** RUNNING on Sherlock (`H100_SXM5`) — **`5/9` DONE**, `4/9` PENDING (`_5..8`), `0` failed.
**Interim harvest:** [`interim_harvest_12-28-2026.json`](interim_harvest_12-28-2026.json) (`sha256: c4f707614c29d43a2266437ddc1867d000189dfb0600afa1334dc7723ef9d16c`, `stage_sorted_logged_s1101..1103` `3/3` + `stage_sorted_rl_const_lr_s1101..1102` `2/3`).

## Cluster Job Tracking
- **Cluster:** Stanford Sherlock (`-p gpu`, `H100_SXM5`, `-t 02:30:00`, `--requeue`)
- **Slurm array job ID:** `57077556` (`--array=0-8`, frozen `PREREG.md` + QA-hardened Schulman $k_3$ KL + `M1` NLL at commit `a642f76`; staged `run_mech_exp16.py` `sha256: 3e9784634cbd1631141834b421e4dea5d8d9bd0db1c61e2b2ea14d6876e77720`)
- **Scratch root:** `/scratch/users/brando9/ut_jr1/exp16/`
- **Denominator:** `5/9` cells complete (`_0..4` DONE, `_5..8` PENDING).
