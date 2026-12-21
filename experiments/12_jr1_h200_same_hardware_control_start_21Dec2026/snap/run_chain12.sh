#!/usr/bin/env bash
# Exp 12 chain. Usage: bash run_chain12.sh <gpu_index> <cell> [<cell> ...]   cell = name:jr1:seed:config_path
# Copy of Exp 10 snap/run_chain.sh. Differences (and only these): output dir runs/12 instead of runs/10; guard variable
# EXP12_MIN_FREE_MIB; the replay_schedule branch is removed (Exp 12 runs method jr1 only); three REFUSED guards pin the
# code commit, the method and the Exp 03 jr1.json config hash before any cell starts. It trains + evaluates each cell on
# one GPU (Exp 03 cells03.sbatch body, no Slurm). Before each cell it waits until the GPU has >= EXP12_MIN_FREE_MIB free
# (default 46080 = 45 GiB; one cell peaks at about 35 GB) so a shared GPU is never pushed toward OOM; it never signals
# or inspects other users' processes beyond nvidia-smi. It lives in $ROOT/bin on the host; $ROOT/code stays untouched.
set -euo pipefail
GPU=${1:?gpu}; shift
ROOT=/lfs/$(hostname -s)/0/brando9/ut_exp10
source "$ROOT/code/experiments/10_lr_matched_controls_snap_start_13Dec2026/snap/env_snap.sh"
cd "$JR1_STATE_ROOT"; jr1_require PREP_OK "run setup_snap.sh first"
export CUDA_VISIBLE_DEVICES=$GPU
MIN=${EXP12_MIN_FREE_MIB:-46080}
CODE_PIN=7556ea4e3857d279fd0ae9854dafe17faa20deed
CFG_PIN=00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05
[ "$(git -C "$JR1_CODE" rev-parse HEAD)" = "$CODE_PIN" ] || { jr1_log "REFUSED: code commit is not $CODE_PIN"; exit 8; }
for spec in "$@"; do
  IFS=: read -r name method seed cfg <<<"$spec"
  [ "$method" = jr1 ] || { jr1_log "REFUSED: Exp 12 runs method jr1 only (got $method)"; exit 8; }
  [ "$(sha256sum "$cfg" | cut -d' ' -f1)" = "$CFG_PIN" ] || { jr1_log "REFUSED: config hash of $cfg"; exit 8; }
  D=runs/12/${name}_s$seed; mkdir -p "$D"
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
  jr1_py -m jr1.train --method "$method" --seed "$seed" --config "$cfg" --out "$D" --resume
  jr1_status_is "$D/receipt.json" complete || { jr1_log "train did not complete: $D"; continue; }
  jr1_eval_cell "$D"
  date -Iseconds > "$D/CELL_DONE"; jr1_log "DONE $D"
done
jr1_log "CHAIN_DONE gpu=$GPU"
