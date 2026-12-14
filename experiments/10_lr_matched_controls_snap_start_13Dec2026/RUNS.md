# Exp 10 RUNS — where everything is

**STATUS 12-14-2026 (PT): ALL 11/11 cells CELL_DONE** (first 01:18 seq5e6_s1104; last 07:12 anchor_replay). No chains running. Results collected into `collected/runs10/` (no checkpoints) and analyzed in `results.md`. Checkpoints on /lfs deleted after the results commit (see end of this file).

(Original launch notes below, as of 12-13-2026 23:55 PT.)

**Host:** SNAP `skampere2` (NVIDIA H200 ×8, shared). **Root:** `/lfs/skampere2/0/brando9/ut_exp10` (local disk; nothing depends on AFS/Kerberos after launch).
**Code on host:** `$ROOT/code` at unified-training `7556ea4` (PREREG commit). venv `$ROOT/venv` from the hashed lock (torch 2.6.0+cu124, transformers 4.57.6).
**Prep:** `logs/setup.log`. Data check `receipts/data_check.json`: `ok: true`, 26/26 files match the committed `data_manifest.json`, no mismatches. Qwen2.5-1.5B rev 8faed761 hub_check ok. PREP_OK 22:46:54 PT.

| Chain | GPU | PID (bash) | Cells, in order | Log |
|---|---|---|---|---|
| chain_gpu4 | 4 | 1632605 | seq5e6 s1101, s1102, s1103; anchor_seq1e6 s1101 | `logs/chain_gpu4.log` |
| chain_gpu4b | 4 | 2045269 | seq5e6 s1104, s1105, s1106; anchor_replay s1101 | `logs/chain_gpu4b.log` |
| ~~chain_gpu3~~ | 3 | 1632607 (stopped by me 22:50) | never started a cell: GPU 3 had 43.4 GiB free, below the 45 GiB guard (rschaef's job). Its cells moved to chain_gpu4b | `logs/chain_gpu3.log` |

GPU 4 had been released by its previous user at 22:40 PT. Both of my chains share it (~33.5 GB each, about 67 GB total of 143 GB).
**Progress (23:52 PT):** both first cells are at 29.8M / 32M charged work (ckpt_075 at 23:26; about 93 of ~138 RL updates done). The RL stage plus evaluation is slower than the early estimate.
**ETA (revised):** about 1.5–2 h per cell, so each 4-cell chain (and Part A as a whole) completes around **12-14 05:00–07:00 PT**. Each cell writes `runs/10/<name>_s<seed>/CELL_DONE` when finished.

**Part B (interleaved lr 1e-6): LAUNCHED 23:51 PT, waiting for a GPU.**
- The schedule was fetched read-only from Sherlock via `sherlockctl exec` in 6 gzip+base64 chunks; `get` and single-shot output failed with "No complete output receipt". It was reassembled and verified: sha256 `db3c4c6e…7192`, 1,279 lines. It is at `$ROOT/schedules/schedule_jr1_9001.jsonl`, and run_chain.sh re-checks the hash before training.
- Launcher `bin/run_chain_anygpu.sh` is a copy of `snap/run_chain_anygpu.sh`. It waits until any GPU has ≥45 GiB free (the same guard), then calls the unchanged `run_chain.sh` on it. A host flock prevents two pickers from grabbing the same headroom at once.

| Chain | PID (bash) | Cells | Log |
|---|---|---|---|
| partB1 | 265342 | int1e6 s1101, s1102 | `logs/chain_partB1.log` |
| partB2 | 268216 | int1e6 s1103 | `logs/chain_partB2.log` |

At 23:51 no GPU met the guard. The free-memory maxima were about 37 GiB on GPUs 1 and 7, with other users' jobs on all 8 GPUs. If nothing frees up, Part B starts when my own Part A chains release GPU 4 (around 05:00–07:00 PT) and then needs about 1.5–2 h per cell.

## Collect (when done)
```
rsync -a skampere2:/lfs/skampere2/0/brando9/ut_exp10/runs/10/ experiments/10_lr_matched_controls_snap_start_13Dec2026/collected/runs10/ \
  --include='*/' --include='summary.json' --include='receipt.json' --include='env.json' --include='CELL_DONE' --include='slurm.json' --exclude='*'
python3 experiments/10_lr_matched_controls_snap_start_13Dec2026/analyze_exp10.py
```
Do not copy checkpoints (`ckpt_*`, `state*`, about 10+ GB per cell). Delete them from `/lfs` only after results are committed.

## Status check 12-14-2026 00:10 PT (Grok Bot executor, read-only check)
- Part A: seq5e6_s1101 (chain_gpu4, PID 1632605) and seq5e6_s1104 (chain_gpu4b, PID 2045269) finished training (ckpt_100 present); final evals started 00:06 PT (lc suite on ckpt_000 first). No CELL_DONE yet.
- Part B: started early. The any-GPU picker took GPU 4 at 23:56 PT for int1e6 s1101 (run_chain PID 993832, train PID 1021877) and at 00:06 PT for int1e6 s1103 (run_chain PID 2331260, train PID 2359091). s1102 follows s1101 in chain partB1 (PID 265342).
- GPU 4 now carries 4 of my processes (about 56 GB of 143 GB used). Other users' jobs on GPUs 0-3, 5-7 untouched.
- Revised ETA: Part B s1101/s1103 around 02:00-04:00 PT, s1102 around 04:00-06:00 PT; Part A (4 cells per chain) around 05:00-08:00 PT, since four processes now share GPU 4.
- Nothing relaunched; no double launch.

## Checkpoint cleanup 12-14-2026 (PT)
After results.md and the paper were committed and pushed (92199fb, b0d4853, bc8c005, 797a4b0), `ckpt_*` and `state*` were removed from the 11 CELL_DONE cells under `/lfs/skampere2/0/brando9/ut_exp10/runs/10/` (only those paths; eval/, logs, receipts untouched). Freed about 373 GiB: `runs/10` went from 373 GB to 109 MB (each cell about 33.9 GiB of ckpt+state); filesystem free space 9.1 T to 9.4 T.
