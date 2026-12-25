#!/usr/bin/env bash
#SBATCH -J jr1-e16
#SBATCH -p gpu
#SBATCH -C GPU_SKU:H100_SXM5
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --array=0-8
#SBATCH -o /scratch/users/brando9/ut_jr1/exp16/logs/%x_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=brando.science@gmail.com
set -euo pipefail

: "${JR1_STATE_ROOT:=/scratch/users/brando9/ut_jr1}"
: "${EXP16_ROOT:=$JR1_STATE_ROOT/exp16}"
export GPU_SKU=H100_SXM5
JR1_SH="${JR1_SH:-$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock}"
source "$JR1_SH/env.sh"
source "$JR1_SH/common.sh"
export GPU_SKU=H100_SXM5
cd "$JR1_STATE_ROOT"

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "$GPU_NAME" | grep -q "H100" || {
  jr1_log "REFUSED: Exp 16 requires H100 hardware (nvidia-smi reported: $GPU_NAME)"; exit 9; }
jr1_require PREP_OK "run prep first"

I=${SLURM_ARRAY_TASK_ID:?cells16.sbatch is an array job (0-8)}
ARMS=(stage_sorted_logged stage_sorted_rl_const_lr stage_sorted_rl_kl002)
arm=${ARMS[$((I / 3))]}
seed=$((1101 + I % 3))

S="$JR1_STATE_ROOT/runs/04/schedule_jr1_9001.jsonl"
CFG="$JR1_STATE_ROOT/exp14/configs/exp14_lr5e-6.json"
jr1_require "$S" "missing schedule_jr1_9001.jsonl"
jr1_require "$CFG" "missing exp14_lr5e-6.json"

EXTRA_ARGS=()
if [ "$arm" = "stage_sorted_rl_const_lr" ]; then
  EXTRA_ARGS=(--rl-lr-override 5e-6 --rl-kl-beta 0.0)
elif [ "$arm" = "stage_sorted_rl_kl002" ]; then
  EXTRA_ARGS=(--rl-kl-beta 0.02)
else
  EXTRA_ARGS=(--rl-kl-beta 0.0)
fi

D="$EXP16_ROOT/runs/${arm}_s${seed}"
mkdir -p "$D"
if [ -f "$D/CELL_DONE" ]; then
  jr1_log "exp16 cell ${arm}_s${seed} already CELL_DONE; skipping"
  exit 0
fi
jr1_slurm_note "$D"
jr1_env_receipt "$D/env.json"
cp -n "$CFG" "$D/protocol_config.json" 2>/dev/null || true
jr1_log "exp16 arm=$arm seed=$seed gpu='$GPU_NAME' extra='${EXTRA_ARGS[*]}'"
jr1_py "$EXP16_ROOT/run_mech_exp16.py" \
  --replay-schedule "$S" --order stage_sorted --seed "$seed" --config "$CFG" --out "$D" --resume "${EXTRA_ARGS[@]}"
jr1_status_is "$D/receipt.json" complete || { jr1_log "exp16 train did not complete"; exit 7; }
jr1_eval_cell "$D"
jr1_py "$EXP16_ROOT/run_mech_exp16.py" --eval-m1-only \
  --ckpt "$D/ckpt_100" \
  --gsm8k-jsonl "$JR1_STATE_ROOT/data/eval/gsm8k_test.jsonl" \
  --m1-out "$D/eval/exp16_m1_nll.json"
date -Iseconds > "$D/CELL_DONE"
jr1_log "exp16 cell ${arm}_s${seed} done"
