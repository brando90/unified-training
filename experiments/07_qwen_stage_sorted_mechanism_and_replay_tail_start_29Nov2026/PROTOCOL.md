# Exp 07: Dissecting `stage_sorted` vs `interleaved` and curing ARC-Easy forgetting (frozen protocol v1)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/PROTOCOL.md>
**Status:** FROZEN (committed before any measured Exp 07 update).
**Created:** 11-29-2026

## 1. Scientific question & motivation

In Exp 04 (`experiments/04_qwen_matched_exposure_schedules/results.md`), replaying the exact same `1,279` microbatches (`352 PT, 326 SFT, 200 DPO, 401 RL`) from `schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`) at `lr = 5e-6` on `Qwen/Qwen2.5-1.5B` (`H100_SXM5`) showed that **`stage_sorted` (`PT -> SFT -> DPO -> RL`) beat `interleaved` by `+10.34 pp [+6.34, +14.33]` on GSM8K (`73.44%` vs `63.10%`) and `+7.53 pp [+3.05, +12.01]` on MATH-500 (`43.60%` vs `36.07%`) in `3/3` seeds**, while dropping ARC-Easy by `-2.23 pp [-2.92, -1.55]` (`66.96%` vs `69.19%`; `-4.63 pp` below untouched base `71.59%`).

Exp 07 isolates **three mechanisms** behind that `+10.34 pp` gap and tests **one hybrid remedy**, keeping the **exact same `1,279` `(objective, ids)` microbatch multiset** and **exact same positional `progress` clock** `[r["progress"] for r in schedule_jr1_9001.jsonl]`:

1. **`joint_prefix_rl_tail`** (`configs/exp07_cosine.json`, `lr=5e-6`, cosine): All `878` non-RL actions (`352 PT + 326 SFT + 200 DPO`) in their exact original interleaved relative order FIRST, followed by all `401 RL` actions LAST. Tests whether PT/SFT/DPO can remain joint as long as RL gets a clean final stage.
2. **`stage_sorted_rl_pt_replay`** (`configs/exp07_cosine.json`, `lr=5e-6`, cosine): `264 PT` (first 75% of PT) → `326 SFT` → `200 DPO` → `489` tail actions interleaving the remaining `88 PT` (~18.0% PT share) uniformly across the `401 RL` actions via deterministic Bresenham spacing (`((k+1)*88)//489 > (k*88)//489`). Tests whether light PT replay during the RL tail cures the `-4.63 pp` ARC-Easy drop while keeping `~73%` GSM8K and `~43%` MATH-500.
3. **`rl_first_then_joint_suffix`** (`configs/exp07_cosine.json`, `lr=5e-6`, cosine): All `401 RL` actions FIRST, followed by all `878` non-RL actions (`PT + SFT + DPO`) in their original interleaved relative order LAST. Negative/mechanism control testing recency overwrite (whether late PT/SFT/DPO erases RL reasoning gains while restoring ARC-Easy).
4. **`stage_sorted_const_lr`** (`configs/exp07_constant.json`, `lr=5e-6`, constant after 2% warmup): Exact Exp 04 `stage_sorted` order (`352 PT -> 326 SFT -> 200 DPO -> 401 RL`) without cosine LR decay. Separates cosine-LR-decay effects (low LR during late RL) from stage-ordering effects.

## 2. Measurement contract (Rule 76, pre-registered before launch)

| Metric | Code path | Range | Oracle | Intended | Literal compliance | Degenerate (base / random / empty) | Exp 04 baselines (`interleaved` / `stage_sorted`) |
|---|---|---|---|---|---|---|---|
| GSM8K test acc (`n=1,319`) | `jr1.evaluate` (`gsm8k`) | `[0, 1]` | `1.00` | `0.68–0.76` | `0.60–0.76` | Base `0.6058`, empty `0.00` | `0.6310` / `0.7344` |
| MATH-500 test acc (`n=500`) | `jr1.evaluate` (`math500`) | `[0, 1]` | `1.00` | `0.40–0.46` | `0.35–0.46` | Base `0.4520`, empty `0.00` | `0.3607` / `0.4360` |
| MMLU test acc (`n=14,042`) | `jr1.evaluate` (`mmlu`) | `[0, 1]` | `1.00` | `0.605–0.612` | `0.605–0.612` | Base `0.6077`, random `0.25` | `0.6097` / `0.6087` |
| ARC-Easy test acc (`n=2,376`) | `jr1.evaluate` (`arc_easy`) | `[0, 1]` | `1.00` | `0.69–0.73` | `0.66–0.73` | Base `0.7159`, random `0.25` | `0.6919` / `0.6696` |
| WikiText NLL/tok (`n=62`) | `jr1.evaluate` (`wikitext`) | `(0, inf)` | `< 2.1` | `2.10–2.12` | `2.10–2.12` | Base `2.2167`, collapse `> 10` | `2.1036` / `2.1080` |
| Pref acc (`n=1,985`) | `jr1.evaluate` (`pref`) | `[0, 1]` | `1.00` | `~0.48` | `~0.48` | Base `0.4756` | `0.4831` / `0.4789` |

## 3. Pre-registered hypotheses & decision criteria

All comparisons use `n = 3` paired seeds (`1101, 1102, 1103`), matching Exp 04 (`95%` Student's t intervals with `df = 2`, descriptive `p-val = n/a`; minimum two-sided sign-flip `p` at `n=3` is `0.25`). All subtraction orders are stated explicitly:

- **`H7-1` (Joint prefix + RL tail):** `joint_prefix_rl_tail - Exp04_interleaved` GSM8K `> +5.0 pp` (`3/3` seeds) and within `2.0 pp` of `Exp04_stage_sorted` (`73.44%`) → indicates PT/SFT/DPO can be trained jointly as long as RL runs as a dedicated final stage.
- **`H7-2` (PT replay in RL tail cures forgetting):** `stage_sorted_rl_pt_replay - Exp04_stage_sorted` ARC-Easy `>= +2.0 pp` (`3/3` seeds, moving back toward base `71.59%`) while `stage_sorted_rl_pt_replay` stays within `2.0 pp` of `Exp04_stage_sorted` on GSM8K (`73.44%`).
- **`H7-3` (Recency overwrite control):** `rl_first_then_joint_suffix - Exp04_stage_sorted` drops GSM8K by `>= 5.0 pp` (`3/3` seeds) while recovering ARC-Easy above `Exp04_stage_sorted` (`3/3` seeds).
- **`H7-4` (LR-decay vs ordering):** `stage_sorted_const_lr - Exp04_stage_sorted` separates LR decay from ordering (`<= -4.0 pp` drop implicates cosine LR decay during RL; within `2.0 pp` indicates stage ordering dominates).

## 4. Matrix, inputs, hardware, and failed-cell policy

- **Cells (`12` total):** `4 arms × 3 paired seeds (1101, 1102, 1103)`; array index `i in 0..11` maps `seed = 1101 + i // 4`, `arm = ARM_NAMES[i % 4]`.
- **Source schedule:** `schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`).
- **Trainer & evaluator:** Unmodified Exp 03/04 `jr1.train --replay-schedule <arm_schedule> --order interleaved --seed <seed> --config <cfg> --resume` and `jr1_eval_cell` (`lc` at 0/25/50/75/100%, `full` at 100%).
- **Hardware:** Sherlock `H100_SXM5` (`bf16` compute / `fp32` master, same SKU and precision as Exp 03 & Exp 04 so cross-experiment comparisons are same-SKU). Expected wall time: `~1.3 h/cell`, `~16 H100 GPU-hours` total.
- **Failed-cell policy:** Requeue near 48 h limit (`USR1`, max 3); rerun any failed cell once via `EXP07_ARRAY=<i>` resuming from atomic state; retain all failed/interrupted/unstarted cells in the `12`-cell denominator.
