# Exp 14 Checkpoint (`CKPT_exp14.md`)

**Status:** RUNNING on Sherlock (`H100_SXM5`) — **`8/16` DONE**, `1/16` RUNNING (`57077523_8`), `7/16` PENDING (`_9..15`), `0` failed.
**Last updated:** 12-28-2026 (`America/Los_Angeles`)
**Frozen PREREG / Amendment 01 commits:** `7b7b2d7` (`PREREG.md`), `a642f76` (`AMENDMENT_01.md` + QA-hardened `cells14.sbatch`, frozen pre-execution while prior `PD` arrays had `0` started cells)
**Sherlock Slurm Array ID:** `57077523` (`--array=0-15`, `-p gpu -C GPU_SKU:H100_SXM5`, `-t 02:30:00`, 16 cells; replaces cancelled `PD` `57067819` / `57076513`)
**Sherlock state directory:** `/scratch/users/brando9/ut_jr1/exp14/`
**Interim harvest:** [`interim_harvest_12-28-2026.json`](interim_harvest_12-28-2026.json) (`sha256: 86b6fb539b6ae40c7dce4457138b2cc9eed403d6828c3fb2347120afb736535f`, `8/16` cells: `interleaved_lr1e-6_s1101..1106` `6/6`, `stage_sorted_lr1e-6_s1101..1102` `2/3`).
**Notifier:** Antigravity (plus Slurm `--mail-type=END,FAIL` to `brando.science@gmail.com`)

## Staged Inputs (Verified SHA-256)
- `schedule_jr1_9001.jsonl`: `db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192` (`352 PT, 326 SFT, 200 DPO, 401 RL`)
- `schedule_smooth_joint_9002.jsonl`: `4c7e5c18bf70a2c63cfc93428eff96d3dd32555ea5d2dd82b18beb786bc358f6` (`576 PT, 256 SFT, 128 DPO, 319 RL`, total `1,279` actions)
- `configs/exp14_lr1e-6.json`: `f1b5b43b2c041dac99265a97844783eef8036ab433f2d952af54c660226e03e9`
- `configs/exp14_lr5e-6.json`: `ad04f3e08642697939c497a424dfb11ee2d7e787156c871d52aa57d0c6b7ff6d`

## Collection Command (once `16/16` `CELL_DONE`)
```bash
/scratch/users/brando9/ut_jr1/venv/bin/python experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/analyze_exp14.py \
  --runs-dir /scratch/users/brando9/ut_jr1/exp14/runs \
  --exp04-summaries experiments/03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json \
  --exp08-metrics experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/collect/cell_metrics.json \
  --out /scratch/users/brando9/ut_jr1/exp14/analysis_exp14.json
```
