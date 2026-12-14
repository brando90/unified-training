#!/usr/bin/env bash
# Usage: bash run_chain_anygpu.sh <cell> [<cell> ...]   (cells as in run_chain.sh)
# Waits until ANY GPU on this host has >= EXP10_MIN_FREE_MIB free (same 45 GiB guard as run_chain.sh), then runs
# run_chain.sh unchanged on that GPU. A host-wide flock serializes picking, and the lock is held for 10 min after
# launch so a second picker sees this chain's memory before choosing. It only reads nvidia-smi; it never touches
# other users' processes.
set -euo pipefail
H=$(hostname -s); ROOT=/lfs/$H/0/brando9/ut_exp10
RC=$ROOT/code/experiments/10_lr_matched_controls_snap_start_13Dec2026/snap/run_chain.sh
MIN=${EXP10_MIN_FREE_MIB:-46080}
exec 9>"$ROOT/.gpu_pick.lock"
while :; do
  flock 9
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' \
        | awk -F, -v m="$MIN" '$2>=m {print $2","$1}' | sort -t, -k1,1nr | head -1 | cut -d, -f2)
  if [ -n "$GPU" ]; then
    echo "[$(date '+%F %T')] picked GPU $GPU for: $*"
    bash "$RC" "$GPU" "$@" &
    CH=$!; echo "[$(date '+%F %T')] run_chain pid=$CH"
    sleep 600; flock -u 9; wait "$CH"; exit $?
  fi
  flock -u 9; echo "[$(date '+%F %T')] no GPU with >= $MIN MiB free; waiting 300 s"; sleep 300
done
