#!/usr/bin/env bash
#SBATCH -J jr1-e15a
#SBATCH -p gpu
#SBATCH -C GPU_SKU:H100_SXM5
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:30:00
#SBATCH --array=0-6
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

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "$GPU_NAME" | grep -q "H100" || {
  jr1_log "REFUSED: Exp 15 Part A requires H100 hardware (nvidia-smi reported: $GPU_NAME)"; exit 9; }
jr1_require PREP_OK "run prep first"

I=${SLURM_ARRAY_TASK_ID:?cells15_partA.sbatch is an array job (0-6)}
S="$JR1_STATE_ROOT/runs/04/schedule_jr1_9001.jsonl"
CFG="$EXP15_ROOT/configs/exp15_qwen25_3b_lr5e-6.json"
MODEL_DIR="/scratch/users/brando9/ut_jr1/hf/hub/models--Qwen--Qwen2.5-3B/snapshots/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"
EXPECTED_S_SHA="db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"

jr1_require "$S" "missing schedule_jr1_9001.jsonl"
jr1_require "$CFG" "missing exp15_qwen25_3b_lr5e-6.json"
ACTUAL_S_SHA="$(sha256sum "$S" | awk '{print $1}')"
[ "$ACTUAL_S_SHA" = "$EXPECTED_S_SHA" ] || {
  jr1_log "REFUSED: schedule $S sha256=$ACTUAL_S_SHA differs from frozen $EXPECTED_S_SHA"; exit 8; }

if [ "$I" -eq 0 ]; then
  D="$EXP15_ROOT/runs/base_3b"
  mkdir -p "$D/eval/full_000"
  if [ -f "$D/CELL_DONE" ]; then
    jr1_log "exp15a base_3b already CELL_DONE; skipping"
    exit 0
  fi
  jr1_slurm_note "$D"
  jr1_env_receipt "$D/env.json"
  jr1_log "exp15a base_3b gpu='$GPU_NAME' ckpt=$MODEL_DIR"
  jr1_py -m jr1.evaluate --ckpt "$MODEL_DIR" --suite full --out "$D/eval/full_000" --backend hf
  date -Iseconds > "$D/CELL_DONE"
  jr1_log "exp15a base_3b done"
  exit 0
fi

if [ "$I" -le 3 ]; then
  arm="interleaved_3b"
  ORDER="interleaved"
  seed=$((1100 + I))
else
  arm="stage_sorted_3b"
  ORDER="stage_sorted"
  seed=$((1100 + I - 3))
fi

D="$EXP15_ROOT/runs/${arm}_s${seed}"
mkdir -p "$D"
if [ -f "$D/CELL_DONE" ]; then
  jr1_log "exp15a cell ${arm}_s${seed} already CELL_DONE; skipping"
  exit 0
fi
jr1_slurm_note "$D"
jr1_env_receipt "$D/env.json"
cp -n "$CFG" "$D/protocol_config.json" 2>/dev/null || true
jr1_log "exp15a arm=$arm order=$ORDER seed=$seed gpu='$GPU_NAME' sha=$ACTUAL_S_SHA"
jr1_py -m jr1.train --replay-schedule "$S" --order "$ORDER" --seed "$seed" --config "$CFG" --out "$D" --resume
jr1_status_is "$D/receipt.json" complete || { jr1_log "exp15a train did not complete"; exit 7; }
jr1_eval_cell "$D"
date -Iseconds > "$D/CELL_DONE"
jr1_log "exp15a cell ${arm}_s${seed} done"
