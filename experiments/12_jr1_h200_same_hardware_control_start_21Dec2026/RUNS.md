# Exp 12 RUNS — where everything is

**SNAP PRE-APPROVAL (Brando, 2026-09-14):** you run with full access (permission prompts and sandbox bypassed). Every command, install, Docker/GPU use, file and git operation (branch, commit, push, PR, merge per Rule 46) and every budgeted experiment call needed for this task is already approved. Never stop to ask for permission or confirmation; treat any approval step as granted, proceed, and log what you did. Pause only for a real blocker (missing credential, exhausted budget, a human-only login step).

**STATUS 12-22-2026 22:45 PST: DONE.** Launched 12-21-2026 15:15:00 PST, after the PREREG commit `206853f` was pushed (15:12:58 PST). All six cells reached `CELL_DONE` by 12-21-2026 21:09:56 PST (inside the 16 h bound, no failure or resume) and were collected 12-22-2026 22:29 PST. No accuracy was read before all six had `CELL_DONE` (PREREG stopping rule). Results: `results.md`. No process of this experiment is running on the host.

**Host:** SNAP `skampere2` (NVIDIA H200 ×8, shared). **Root:** `/lfs/skampere2/0/brando9/ut_exp10` (the Exp 10 root; new output folder `runs/12/`). **Code on host:** `$ROOT/code` at unified-training `7556ea4e3857d279fd0ae9854dafe17faa20deed`, untouched. **Wrappers:** `snap/run_chain12.sh` and `snap/run_chain12_anygpu.sh`, copied to `$ROOT/bin/` (sha256 match the PREREG). Guard tests before launch: a wrong method and a wrong config hash both exited 8 with REFUSED and created nothing.

| Chain | PID = process group (setsid) | Cells, in order | Log |
|---|---|---|---|
| A | 2803296 | `jr1h200` s1101, s1104 | `logs/chain12_A.log` |
| B | 2803297 | `jr1h200` s1102, s1105 | `logs/chain12_B.log` |
| C | 2803298 | `jr1h200` s1103, s1106 | `logs/chain12_C.log` |

The three pickers hold the host-wide GPU lock for 10 min each, so chains B and C start their first cells about 10 and 20 min after chain A. Chain A picked GPU 1 (idle, 143 GB free) and started `jr1h200_s1101` at 15:15:01 PST. Each chain stays on its GPU for both cells. The PID list is in `logs/chain12.pids`; launch time in `logs/chain12.start_time` and `logs/chain12.start_epoch`.

**Watcher (Mac, plain bash, no model calls):** `~/Documents/agent-reports/12-21-2026-unified-training-exp12/watch.sh`, PID 23909, log `watch.log` in the same folder. It polls over the existing SSH connection every 20 min. It exits on six `CELL_DONE` (0), a chain failure (2), the 16 h bound (3) or three failed polls (4); exits 2 to 4 also send one stop notice. It restarts nothing. (This is watcher v1. The link-aware v2, `watch2.sh`, exits 3 only when the bound passes with the link up, and 4 when the bound passes with the link down or the link stays down past its allowance.)

**Stop (SIGTERM, keeps all files):**
```
ssh skampere2 'for p in $(cat /lfs/skampere2/0/brando9/ut_exp10/logs/chain12.pids); do kill -TERM -- -$p; done'
kill "$(cat ~/Documents/agent-reports/12-21-2026-unified-training-exp12/watch.pid)"
```

**Resume rule (PREREG):** a cell that crashed may be resumed once from its own checkpoint (`--resume`), by hand, after reading its log; log it here. A second failure is final.

## Collect (when all six cells have CELL_DONE)
```
rsync -a -m skampere2:/lfs/skampere2/0/brando9/ut_exp10/runs/12/ experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/collected/runs12/ \
  --include='*/' --include='summary.json' --include='receipt.json' --include='env.json' --include='CELL_DONE' --include='slurm.json' --include='protocol_config.json' --exclude='*'
python3 experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/analyze_exp12.py
```
Do not copy checkpoints (`ckpt_*`, `state*`), per-item dumps or logs. Delete checkpoints from `/lfs` only after the results are committed (each of the six cell folders holds about 34 GB; `-m` skips the empty folders the filters leave; `-a` keeps the host file times, so the local `CELL_DONE` times equal the host's).

## Registration
Automatic-jobs manifest row `ut-exp12-jr1-h200-12-21-2026` in `brando90/agents-config`, commit `befc55f` (the job runs no Claude or Codex calls; the row records its end condition, logs and stop commands).

## Run log
- 12-21-2026 15:15 PST: launched chains A, B, C (see above). Pre-launch GPU free memory (MiB): GPU 1 143157; GPUs 0, 3, 4, 6, 7 about 50 to 53 thousand; GPU 2 35294; GPU 5 21198.
- 12-21-2026 15:15:03 to 18:09:38 PST: cells s1101, s1102, s1103 started on GPU 1 (`env.json` stamps 15:15:03, 15:25:03, 15:35:03); s1104, s1105, s1106 started when the first three finished (17:31:29, 17:57:39, 18:09:38). `CELL_DONE`: s1101 17:31:27, s1102 17:57:36, s1103 18:09:36, s1104 20:24:46, s1105 20:37:23, s1106 21:09:56. All three chains reached `CHAIN_DONE`; no `REFUSED`, no "train did not complete", no resume, no traceback in `logs/chain12_{A,B,C}.log`.
- 12-21-2026 18:16 PST (last good poll) to 18:37 PST (first failed poll): the Mac lost its route to SNAP (the gateway accepted connections but sent no SSH greeting). Watcher v1 exited 4 at 19:18 PST (three failed polls) and mailed one `[RUN WATCH]` stop notice. The link-aware watcher v2 (`watch2.sh`, same stop rules, no model calls) replaced it at 19:32 PST and exited 4 at 22:37 PST (its 3 h link-down allowance) and again at 07:15 PST on 12-22 (the 16 h bound passed with the link down, so it reported `cell status unverified` and mailed a second `[RUN WATCH]` notice); each time it was re-armed with a longer allowance (12 h, then 24 h). The cells ran detached on the host and were unaffected: they had all finished by 21:09:56 PST on 12-21, which the host showed once the route returned.
- 12-22-2026 22:28 PST: the route returned (a VPN route is up). `watch2.sh` exited 0 (six `CELL_DONE`, none past the bound) and staged the files; a direct `rsync` gave the same 66 files (`diff -r` identical). Host checks over the existing SSH connection (read-only): code commit `7556ea4`, config hash `00a61b20…`, wrapper hashes and no running process all match.
- 12-22-2026 22:30 PST: `analyze_exp12.py` ran (verdict SAME-HARDWARE CONFIRMED); 33 tests pass; `paper/verify_paper_numbers.py` and `paper/robustness_checks.py` reproduce it independently.
