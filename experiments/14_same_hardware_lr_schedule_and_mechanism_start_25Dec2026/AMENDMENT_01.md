# Exp 14 AMENDMENT 01 — Pre-Execution Upgrade to Confirmatory `n = 6` `H14-A2` & Temporal Anchor (12-25-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/AMENDMENT_01.md>
**Status:** FROZEN pre-execution amendment (`0/12` cells of prior Slurm array `57067819` had started; `57067819` cancelled while `PENDING` before submitting the amended 16-cell array).
**Trigger:** Stage 2 `agy` Mid QA (`gemini-pro-orchestrator`, `paper/qa/agy_mid_qa_icml2027_12-25-2026_stage2.md`) identified three pre-execution improvements to `PREREG.md` and `cells14.sbatch`.

## 1. Pre-Execution Changes (`12 -> 16` Prospective `H100_SXM5` Cells)

1. **Upgrade `H14-A2` from descriptive `n = 3` (`p_min = 0.25`) to CONFIRMATORY `n = 6` (`p_min = 0.03125`):**
   - Add 3 fresh `interleaved_lr1e-6` cells (`seeds 1104, 1105, 1106`, `schedule_jr1_9001.jsonl`, `lr = 1e-6`) on Sherlock `H100_SXM5`.
   - Pair `interleaved_lr1e-6_s{1101..1106}` (`n = 6`, all on Sherlock `H100_SXM5`) against already-computed Sherlock `H100_SXM5` `stage_sorted_lr5e-6` (`Exp 04` seeds `1101..1103` + `Exp 08` seeds `1104..1106`).
   - **Confirmatory gate for `H14-A2` (`n = 6`):** `CONFIRMED` if `6/6` seeds positive (`exact sign-flip p = 0.03125 <= 0.05`) AND 95% paired Student-$t$ CI lower bound `>= +4.0 pp`; `WEAKENED` if `6/6` positive and `0 < CI_lo < +4.0 pp`; `REFUTED_OR_INCONCLUSIVE` if `< 6/6` positive or `CI_lo <= 0`.
2. **Add 1-cell temporal-stack drift anchor (`anchor_stage_sorted_s1101`):**
   - Re-run `stage_sorted_s1101` (`schedule_jr1_9001.jsonl`, `order = stage_sorted`, `lr = 5e-6`, `seed = 1101`) on today's Sherlock `H100_SXM5` stack and compare against historical Exp 04 `stage_sorted_s1101` (`72.55%` GSM8K) under a `|Delta| <= 2.0 pp` temporal-drift gate.
   - **Anchor failure rule:** If `|Delta| > 2.0 pp`, flag `H14-A2` (which pairs new `interleaved_lr1e-6` against historical `stage_sorted_lr5e-6`) as `UNRELIABLE_CROSS_TIME_DIRECTION_ONLY` (reporting direction only, mirroring Exp 10's pre-registered rule; `H14-A1` and `H14-B1` are fully concurrent and unaffected).
3. **Harden `cells14.sbatch` hardware & code-commit guards + backfill time limit:**
   - Verify actual GPU hardware via `nvidia-smi --query-gpu=name --format=csv,noheader | grep -q H100` (replacing the tautological env-var check).
   - Verify `$JR1_CODE_COMMIT = 22e2a426a4bd40fa83e825f0b0d498af9a300ba0`.
   - Lower Slurm wall limit from `1-00:00:00` to `06:00:00` (each cell takes ~`1.3` h; 6h improves Slurm backfill priority with `--requeue` enabled).

## 2. Amended Complete Denominator (`16` Prospective Cells)

| Array Indices | Arm | Schedule | Order | LR | Seeds | Cells |
|---|---|---|---|---|---|---:|
| `0..5` | `interleaved_lr1e-6` | `schedule_jr1_9001.jsonl` (`db3c4c6e...`) | `interleaved` | `1e-6` | `1101..1106` | 6 |
| `6..8` | `stage_sorted_lr1e-6` | `schedule_jr1_9001.jsonl` (`db3c4c6e...`) | `stage_sorted` | `1e-6` | `1101..1103` | 3 |
| `9..11` | `interleaved_sched2` | `schedule_smooth_joint_9002.jsonl` (`4c7e5c18...`) | `interleaved` | `5e-6` | `1101..1103` | 3 |
| `12..14` | `stage_sorted_sched2` | `schedule_smooth_joint_9002.jsonl` (`4c7e5c18...`) | `stage_sorted` | `5e-6` | `1101..1103` | 3 |
| `15` | `anchor_stage_sorted` | `schedule_jr1_9001.jsonl` (`db3c4c6e...`) | `stage_sorted` | `5e-6` | `1101` | 1 |
