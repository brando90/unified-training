#!/usr/bin/env bash
#SBATCH -J jr1-e15b
#SBATCH -p gpu
#SBATCH -C GPU_SKU:H100_SXM5
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --array=0-12
#SBATCH -o /scratch/users/brando9/ut_jr1/exp15/logs/%x_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=brando.science@gmail.com
set -euo pipefail

: "${JR1_STATE_ROOT:=/scratch/users/brando9/ut_jr1}"
: "${EXP15_ROOT:=$JR1_STATE_ROOT/exp15}"
export GPU_SKU=H100_SXM5
JR1_SH="${JR1_SH:-$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock}"
source "$JR1_SH/env.sh"
source "$JR1_SH/common.sh"
export GPU_SKU=H100_SXM5
cd "$JR1_STATE_ROOT"
# Inherit _jr1_on_usr1 (with JR1_MAX_REQUEUE=3 guard) from common.sh — do not overwrite USR1 trap.

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "$GPU_NAME" | grep -q "H100" || {
  jr1_log "REFUSED: Exp 15 Part B requires H100 hardware (nvidia-smi reported: $GPU_NAME)"; exit 9; }
jr1_require PREP_OK "run prep first"

I=${SLURM_ARRAY_TASK_ID:?cells15_partB_and_3b_lr.sbatch is an array job (0-12)}
if [ "$I" -lt 0 ] || [ "$I" -gt 12 ]; then
  jr1_log "REFUSED: invalid SLURM_ARRAY_TASK_ID=$I (expected 0..12)"; exit 8
fi
S="$JR1_STATE_ROOT/runs/04/schedule_jr1_9001.jsonl"
EXPECTED_S_SHA="db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"
GRANITE_DIR="/scratch/users/brando9/ut_jr1/hf/hub/models--ibm-granite--granite-3.3-2b-base/snapshots/c15dc681f4b2aeb4e576cdaae5434edfc17ed14d"
QWEN3B_DIR="/scratch/users/brando9/ut_jr1/hf/hub/models--Qwen--Qwen2.5-3B/snapshots/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"

jr1_require "$S" "missing schedule_jr1_9001.jsonl"
ACTUAL_S_SHA="$(sha256sum "$S" | awk '{print $1}')"
[ "$ACTUAL_S_SHA" = "$EXPECTED_S_SHA" ] || {
  jr1_log "REFUSED: schedule $S sha256=$ACTUAL_S_SHA differs from frozen $EXPECTED_S_SHA"; exit 8; }

if [ "$I" -eq 0 ]; then
  jr1_require "$GRANITE_DIR" "missing granite-3.3-2b-base snapshot"
  D="$EXP15_ROOT/runs/base_granite"
  mkdir -p "$D/eval/full_000"
  if [ -f "$D/CELL_DONE" ]; then
    jr1_log "exp15b base_granite already CELL_DONE; skipping"
    exit 0
  fi
  jr1_slurm_note "$D"
  jr1_env_receipt "$D/env.json"
  jr1_log "exp15b base_granite gpu='$GPU_NAME' ckpt=$GRANITE_DIR"
  jr1_py -m jr1.evaluate --ckpt "$GRANITE_DIR" --suite full --out "$D/eval/full_000" --backend hf --resume
  date -Iseconds > "$D/CELL_DONE"
  jr1_log "exp15b base_granite done"
  exit 0
fi

if [ "$I" -le 3 ]; then
  arm="interleaved_granite_lr5e-6"
  ORDER="interleaved"
  seed=$((1100 + I))
  CFG="$EXP15_ROOT/configs/exp15_granite33_2b_lr5e-6.json"
  EXPECTED_CFG_SHA="9b59d72291d84025604083bb59bcf7366beec069c6de0a93226d766ed07e243a"
  MODEL_DIR="$GRANITE_DIR"
elif [ "$I" -le 6 ]; then
  arm="stage_sorted_granite_lr5e-6"
  ORDER="stage_sorted"
  seed=$((1100 + I - 3))
  CFG="$EXP15_ROOT/configs/exp15_granite33_2b_lr5e-6.json"
  EXPECTED_CFG_SHA="9b59d72291d84025604083bb59bcf7366beec069c6de0a93226d766ed07e243a"
  MODEL_DIR="$GRANITE_DIR"
elif [ "$I" -le 9 ]; then
  arm="interleaved_granite_lr1e-6"
  ORDER="interleaved"
  seed=$((1100 + I - 6))
  CFG="$EXP15_ROOT/configs/exp15_granite33_2b_lr1e-6.json"
  EXPECTED_CFG_SHA="d471c38986e4371bd943e192e4e53ba818300bdf5717d2b3354b77a823fa4e6f"
  MODEL_DIR="$GRANITE_DIR"
else
  arm="interleaved_3b_lr1e-6"
  ORDER="interleaved"
  seed=$((1100 + I - 9))
  CFG="$EXP15_ROOT/configs/exp15_qwen25_3b_lr1e-6.json"
  EXPECTED_CFG_SHA="74e1c783f3aa66850ecd7760c2b6a2313e5c754f15ca0a1a5df66ea9bb2dd60d"
  MODEL_DIR="$QWEN3B_DIR"
fi

jr1_require "$MODEL_DIR" "missing model snapshot $MODEL_DIR"
jr1_require "$CFG" "missing config $CFG"
ACTUAL_CFG_SHA="$(sha256sum "$CFG" | awk '{print $1}')"
[ "$ACTUAL_CFG_SHA" = "$EXPECTED_CFG_SHA" ] || {
  jr1_log "REFUSED: config $CFG sha256=$ACTUAL_CFG_SHA differs from frozen $EXPECTED_CFG_SHA"; exit 8; }

D="$EXP15_ROOT/runs/${arm}_s${seed}"
mkdir -p "$D"
if [ -f "$D/CELL_DONE" ]; then
  jr1_log "exp15b cell ${arm}_s${seed} already CELL_DONE; skipping"
  exit 0
fi
jr1_slurm_note "$D"
jr1_env_receipt "$D/env.json"
cp -n "$CFG" "$D/protocol_config.json" 2>/dev/null || true
jr1_log "exp15b arm=$arm order=$ORDER seed=$seed gpu='$GPU_NAME' cfg_sha=$ACTUAL_CFG_SHA"
jr1_py -m jr1.train --replay-schedule "$S" --order "$ORDER" --seed "$seed" --config "$CFG" --out "$D" --resume
jr1_status_is "$D/receipt.json" complete || { jr1_log "exp15b train did not complete"; exit 7; }
jr1_eval_cell "$D"
date -Iseconds > "$D/CELL_DONE"
jr1_log "exp15b cell ${arm}_s${seed} done"
