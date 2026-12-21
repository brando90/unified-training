#!/usr/bin/env bash
# Usage: bash run_chain12_anygpu.sh <cell> [<cell> ...]   (cells as in run_chain12.sh)
# Copy of Exp 10 snap/run_chain_anygpu.sh; only changes: it calls $ROOT/bin/run_chain12.sh and reads EXP12_MIN_FREE_MIB.
# Waits until ANY GPU on this host has >= EXP12_MIN_FREE_MIB free (same 45 GiB guard), then runs run_chain12.sh on it. A
# host-wide flock serializes picking, and the lock is held for 10 min after launch so a second picker sees this chain's
# memory before choosing. It only reads nvidia-smi; it never touches other users' processes. The chain stays on the GPU
# it picked for all of its cells.
set -euo pipefail
H=$(hostname -s); ROOT=/lfs/$H/0/brando9/ut_exp10
RC=$ROOT/bin/run_chain12.sh
MIN=${EXP12_MIN_FREE_MIB:-46080}
exec 9>"$ROOT/.gpu_pick.lock"
while :; do
  flock 9
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' \
        | awk -F, -v m="$MIN" '$2>=m {print $2","$1}' | sort -t, -k1,1nr | head -1 | cut -d, -f2)
  if [ -n "$GPU" ]; then
    echo "[$(date '+%F %T')] picked GPU $GPU for: $*"
    bash "$RC" "$GPU" "$@" &
    CH=$!; echo "[$(date '+%F %T')] run_chain12 pid=$CH"
    sleep 600; flock -u 9; wait "$CH"; exit $?
  fi
  flock -u 9; echo "[$(date '+%F %T')] no GPU with >= $MIN MiB free; waiting 300 s"; sleep 300
done
