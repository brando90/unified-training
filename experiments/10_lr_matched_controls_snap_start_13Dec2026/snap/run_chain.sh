#!/usr/bin/env bash
# Usage: bash run_chain.sh <gpu_index> <cell> [<cell> ...]   cell = name:method:seed:config_path
# Sequentially trains + evaluates each cell on one GPU (Exp 03 cells03.sbatch body, no Slurm). Before each cell it
# waits until the GPU has >= EXP10_MIN_FREE_MIB free (default 46080 = 45 GiB, i.e. our ~34 GB peak + margin) so a
# shared GPU is never pushed toward OOM; it never signals or inspects other users' processes beyond nvidia-smi.
set -euo pipefail
GPU=${1:?gpu}; shift
source "/lfs/$(hostname -s)/0/brando9/ut_exp10/code/experiments/10_lr_matched_controls_snap_start_13Dec2026/snap/env_snap.sh"
cd "$JR1_STATE_ROOT"; jr1_require PREP_OK "run setup_snap.sh first"
export CUDA_VISIBLE_DEVICES=$GPU
MIN=${EXP10_MIN_FREE_MIB:-46080}
for spec in "$@"; do
  IFS=: read -r name method seed cfg <<<"$spec"
  D=runs/10/${name}_s$seed; mkdir -p "$D"
  [ -f "$D/CELL_DONE" ] && { jr1_log "skip $D (done)"; continue; }
  while :; do
    free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    [ "$free" -ge "$MIN" ] && break
    jr1_log "GPU $GPU free ${free} MiB < $MIN; waiting 300 s"; sleep 300
  done
  jr1_log "START $D method=$method seed=$seed cfg=$cfg gpu=$GPU free=${free}MiB"
  jr1_slurm_note "$D"; jr1_env_receipt "$D/env.json"
  jr1_py -m jr1.sherlock.tools check-frozen --config "$cfg"
  cp -n "$cfg" "$D/protocol_config.json" 2>/dev/null || true
  if [ "$method" = replay_schedule ]; then
    S=$JR1_STATE_ROOT/schedules/schedule_jr1_9001.jsonl
    [ "$(sha256sum "$S" | cut -d' ' -f1)" = db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192 ] || {
      jr1_log "REFUSED: schedule hash"; exit 8; }
    jr1_py -m jr1.train --replay-schedule "$S" --order interleaved --seed "$seed" --config "$cfg" --out "$D" --resume
  else
    jr1_py -m jr1.train --method "$method" --seed "$seed" --config "$cfg" --out "$D" --resume
  fi
  jr1_status_is "$D/receipt.json" complete || { jr1_log "train did not complete: $D"; continue; }
  jr1_eval_cell "$D"
  date -Iseconds > "$D/CELL_DONE"; jr1_log "DONE $D"
done
jr1_log "CHAIN_DONE gpu=$GPU"
