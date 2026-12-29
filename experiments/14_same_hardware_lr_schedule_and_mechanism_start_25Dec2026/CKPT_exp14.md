# Exp 14 Checkpoint (`CKPT_exp14.md`)

**Status:** COMPLETE on Sherlock (`H100_SXM5`) — **`16/16` DONE**, `0` failed, `0` dropped.
**Last updated:** 12-29-2026 (`America/Los_Angeles`)
**Frozen PREREG / Amendment 01 commits:** `7b7b2d7` (`PREREG.md`), `a642f76` (`AMENDMENT_01.md` + QA-hardened `cells14.sbatch`, frozen pre-execution while prior `PD` arrays had `0` started cells)
**Sherlock Slurm Array ID:** `57077523` (`--array=0-15`, `-p gpu -C GPU_SKU:H100_SXM5`, `-t 02:30:00`, `16/16` `COMPLETED`, exit `0:0`, runtimes `01:09:28`–`01:31:26`)
**Sherlock state directory:** `/scratch/users/brando9/ut_jr1/exp14/`
**Final harvest:** [`harvest_12-29-2026.json`](harvest_12-29-2026.json) (`sha256: a6568c8821f366b41c2bc18d0098291527ee2cac8534e15be61a62c60f3ab307`, `16/16` `CELL_DONE`, `all_complete=true`, `code_commit=22e2a426a4bd40fa83e825f0b0d498af9a300ba0`, Sherlock bridge run `52582053653`).
**Earlier interim harvest:** [`interim_harvest_12-28-2026.json`](interim_harvest_12-28-2026.json) (`sha256: 86b6fb53...`, `8/16` cells; numerically identical on all `8` overlapping cells).
**Notifier:** Antigravity (plus Slurm `--mail-type=END,FAIL` to `brando.science@gmail.com`)

## Final Pre-Registered Verdicts (`16/16` Complete)
- **Temporal anchor (`anchor_stage_sorted_s1101`):** `73.84%` vs Exp 04 `72.55%` -> drift **`+1.29 pp`** (`<= 2.0 pp` gate **PASS**).
- **`H14-A2` (confirmatory $n=6$, `stage_sorted@5e-6 - interleaved@1e-6`):** **`+8.40 pp [+7.93, +8.88]`**, `6/6`, $p=0.03125$ -> **`CONFIRMED`** (`n=3` vs Exp 04: `+8.14 pp [+7.35, +8.92]`, **`CONFIRMED`**).
- **`H14-B` (2nd schedule `schedule_smooth_joint_9002.jsonl`, $n=3$):** **`+9.60 pp [+5.31, +13.90]`** GSM8K (`3/3`), `+8.07 pp [+7.31, +8.83]` MATH-500 (`3/3`), `+1.71 pp [-0.70, +4.12]` ARC-Easy (`3/3`, `72.26%` vs `71.59%` base) -> **`CONFIRMED`**.
- **`H14-A1` (equal-LR `1e-6`, $n=3$):** **`+1.09 pp [-5.65, +7.83]`** (`+2.65, -2.05, +2.65`, `2/3`, $p=0.500$) -> **`WEAKENED_OR_NULL`**.

## Staged Inputs (Verified SHA-256)
- `schedule_jr1_9001.jsonl`: `db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192` (`352 PT, 326 SFT, 200 DPO, 401 RL`)
- `schedule_smooth_joint_9002.jsonl`: `4c7e5c18bf70a2c63cfc93428eff96d3dd32555ea5d2dd82b18beb786bc358f6` (`576 PT, 256 SFT, 128 DPO, 319 RL`, total `1,279` actions)
- `configs/exp14_lr1e-6.json`: `f1b5b43b2c041dac99265a97844783eef8036ab433f2d952af54c660226e03e9`
- `configs/exp14_lr5e-6.json`: `ad04f3e08642697939c497a424dfb11ee2d7e787156c871d52aa57d0c6b7ff6d`
