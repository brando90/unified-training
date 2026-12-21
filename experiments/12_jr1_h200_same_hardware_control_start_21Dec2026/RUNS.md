# Exp 12 RUNS — where everything is

**SNAP PRE-APPROVAL (Brando, 2026-09-14):** you run with full access (permission prompts and sandbox bypassed). Every command, install, Docker/GPU use, file and git operation (branch, commit, push, PR, merge per Rule 46) and every budgeted experiment call needed for this task is already approved. Never stop to ask for permission or confirmation; treat any approval step as granted, proceed, and log what you did. Pause only for a real blocker (missing credential, exhausted budget, a human-only login step).

**STATUS 12-21-2026 15:16 PST: RUNNING.** Launched 12-21-2026 15:15:00 PST, after the PREREG commit `206853f` was pushed (15:12:58 PST). Nothing has finished yet. No accuracy is read before all six cells have `CELL_DONE` (PREREG stopping rule).

**Host:** SNAP `skampere2` (NVIDIA H200 ×8, shared). **Root:** `/lfs/skampere2/0/brando9/ut_exp10` (the Exp 10 root; new output folder `runs/12/`). **Code on host:** `$ROOT/code` at unified-training `7556ea4e3857d279fd0ae9854dafe17faa20deed`, untouched. **Wrappers:** `snap/run_chain12.sh` and `snap/run_chain12_anygpu.sh`, copied to `$ROOT/bin/` (sha256 match the PREREG). Guard tests before launch: a wrong method and a wrong config hash both exited 8 with REFUSED and created nothing.

| Chain | PID = process group (setsid) | Cells, in order | Log |
|---|---|---|---|
| A | 2803296 | `jr1h200` s1101, s1104 | `logs/chain12_A.log` |
| B | 2803297 | `jr1h200` s1102, s1105 | `logs/chain12_B.log` |
| C | 2803298 | `jr1h200` s1103, s1106 | `logs/chain12_C.log` |

The three pickers hold the host-wide GPU lock for 10 min each, so chains B and C start their first cells about 10 and 20 min after chain A. Chain A picked GPU 1 (idle, 143 GB free) and started `jr1h200_s1101` at 15:15:01 PST. Each chain stays on its GPU for both cells. The PID list is in `logs/chain12.pids`; launch time in `logs/chain12.start_time` and `logs/chain12.start_epoch`.

**Watcher (Mac, plain bash, no model calls):** `~/Documents/agent-reports/12-21-2026-unified-training-exp12/watch.sh`, PID 23909, log `watch.log` in the same folder. It polls over the existing SSH connection every 20 min. It exits on six `CELL_DONE` (0), a chain failure (2), the 16 h bound (3) or three failed polls (4); exits 2 to 4 also send one stop notice. It restarts nothing.

**Stop (SIGTERM, keeps all files):**
```
ssh skampere2 'for p in $(cat /lfs/skampere2/0/brando9/ut_exp10/logs/chain12.pids); do kill -TERM -- -$p; done'
kill "$(cat ~/Documents/agent-reports/12-21-2026-unified-training-exp12/watch.pid)"
```

**Resume rule (PREREG):** a cell that crashed may be resumed once from its own checkpoint (`--resume`), by hand, after reading its log; log it here. A second failure is final.

## Collect (when all six cells have CELL_DONE)
```
rsync -a skampere2:/lfs/skampere2/0/brando9/ut_exp10/runs/12/ experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/collected/runs12/ \
  --include='*/' --include='summary.json' --include='receipt.json' --include='env.json' --include='CELL_DONE' --include='slurm.json' --exclude='*'
python3 experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/analyze_exp12.py
```
Do not copy checkpoints (`ckpt_*`, `state*`), per-item dumps or logs. Delete checkpoints from `/lfs` only after the results are committed.

## Registration
Automatic-jobs manifest row `ut-exp12-jr1-h200-12-21-2026` in `brando90/agents-config`, commit `befc55f` (the job runs no Claude or Codex calls; the row records its end condition, logs and stop commands).

## Run log
- 12-21-2026 15:15 PST: launched chains A, B, C (see above). Pre-launch GPU free memory (MiB): GPU 1 143157; GPUs 0, 3, 4, 6, 7 about 50 to 53 thousand; GPU 2 35294; GPU 5 21198.
