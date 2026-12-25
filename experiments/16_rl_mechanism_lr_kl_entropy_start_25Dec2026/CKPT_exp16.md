# CKPT: Exp 16 — Causal Within-RL LR & KL Anchoring Mechanism Study

**Last updated:** 12-25-2026 (`America/Los_Angeles`).
**Status:** `PREREG.md` frozen pre-execution; `run_mech_exp16.py` + `analyze_exp16.py` + `test_exp16.py` (`4/4` unit tests passing) committed on `main` before Sherlock launch.

## Cluster Job Tracking
- **Cluster:** Stanford Sherlock (`-p gpu`, `H100_SXM5`, `-t 06:00:00`)
- **Slurm array job ID:** `57077556` (`--array=0-8`, frozen `PREREG.md` + QA-hardened Schulman $k_3$ KL + `M1` NLL at commit `a642f76`; staged `run_mech_exp16.py` `sha256: 3e9784634cbd1631141834b421e4dea5d8d9bd0db1c61e2b2ea14d6876e77720`)
- **Scratch root:** `/scratch/users/brando9/ut_jr1/exp16/`
- **Denominator:** `0/9` cells complete.
