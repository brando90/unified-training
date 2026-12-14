# Exp 10 RUNS — where everything is (as of 12-13-2026 23:05 PT)

**Host:** SNAP `skampere2` (NVIDIA H200 ×8, shared). **Root:** `/lfs/skampere2/0/brando9/ut_exp10` (local disk; nothing depends on AFS/Kerberos after launch).
**Code on host:** `$ROOT/code` at unified-training `7556ea4` (PREREG commit). venv `$ROOT/venv` from the hashed lock (torch 2.6.0+cu124, transformers 4.57.6).
**Prep:** `logs/setup.log`. Data check `receipts/data_check.json`: `ok: true`, 26/26 files match the committed `data_manifest.json`, no mismatches. Qwen2.5-1.5B rev 8faed761 hub_check ok. PREP_OK 22:46:54 PT.

| Chain | GPU | PID (bash) | Cells, in order | Log |
|---|---|---|---|---|
| chain_gpu4 | 4 | 1632605 | seq5e6 s1101, s1102, s1103; anchor_seq1e6 s1101 | `logs/chain_gpu4.log` |
| chain_gpu4b | 4 | 2045269 | seq5e6 s1104, s1105, s1106; anchor_replay s1101 | `logs/chain_gpu4b.log` |
| ~~chain_gpu3~~ | 3 | 1632607 (stopped by me 22:50) | never started a cell: GPU 3 had 43.4 GiB free, below the 45 GiB guard (rschaef's job). Its cells moved to chain_gpu4b | `logs/chain_gpu3.log` |

GPU 4 had been released by its previous user at 22:40 PT. Both of my chains share it (~33.5 GB each, about 67 GB total of 143 GB).
**Progress:** both first cells reached ckpt_025 about 6 min after start, so roughly 25–30 min of training per cell plus evaluation (lc at 5 checkpoints + full).
**ETA (estimate):** 4 cells per chain at ~1–1.5 h each, so Part A completes around **12-14 03:00–05:00 PT**. Each cell writes `runs/10/<name>_s<seed>/CELL_DONE` when finished.
**Part B** (interleaved lr 1e-6): NOT launched. The Exp 04 schedule `schedule_jr1_9001.jsonl` is only on Sherlock scratch, and the Sherlock runner (`sherlockctl`) was offline at 22:40 PT.

## Collect (when done)
```
rsync -a skampere2:/lfs/skampere2/0/brando9/ut_exp10/runs/10/ experiments/10_lr_matched_controls_snap_start_13Dec2026/collected/runs10/ \
  --include='*/' --include='summary.json' --include='receipt.json' --include='env.json' --include='CELL_DONE' --include='slurm.json' --exclude='*'
python3 experiments/10_lr_matched_controls_snap_start_13Dec2026/analyze_exp10.py
```
Do not copy checkpoints (`ckpt_*`, `state*`, about 10+ GB per cell). Delete them from `/lfs` only after results are committed.
