#!/usr/bin/env bash
#SBATCH -J jr1-e14
#SBATCH -p gpu
#SBATCH -C GPU_SKU:H100_SXM5
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH --array=0-11
#SBATCH -o /scratch/users/brando9/ut_jr1/exp14/logs/%x_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=brando.science@gmail.com
set -euo pipefail

: "${JR1_STATE_ROOT:=/scratch/users/brando9/ut_jr1}"
: "${EXP14_ROOT:=$JR1_STATE_ROOT/exp14}"
export GPU_SKU=H100_SXM5
JR1_SH="${JR1_SH:-$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock}"
source "$JR1_SH/env.sh"
source "$JR1_SH/common.sh"
export GPU_SKU=H100_SXM5
cd "$JR1_STATE_ROOT"

[ "$GPU_SKU" = "H100_SXM5" ] || {
  jr1_log "REFUSED: Exp 14 pins GPU_SKU=H100_SXM5 (got $GPU_SKU)"; exit 9; }
jr1_require PREP_OK "run prep first"

I=${SLURM_ARRAY_TASK_ID:?cells14.sbatch is an array job (0-11)}
if [ "$I" -lt 0 ] || [ "$I" -gt 11 ]; then
  jr1_log "REFUSED: SLURM_ARRAY_TASK_ID=$I outside 0..11"; exit 9
fi

ARMS=(interleaved_lr1e-6 stage_sorted_lr1e-6 interleaved_sched2 stage_sorted_sched2)
arm=${ARMS[$((I / 3))]}
seed=$((1101 + I % 3))

if [ "$arm" = "interleaved_lr1e-6" ]; then
  S="$EXP14_ROOT/schedules/schedule_jr1_9001.jsonl"
  ORDER="interleaved"
  CFG="$EXP14_ROOT/configs/exp14_lr1e-6.json"
elif [ "$arm" = "stage_sorted_lr1e-6" ]; then
  S="$EXP14_ROOT/schedules/schedule_jr1_9001.jsonl"
  ORDER="stage_sorted"
  CFG="$EXP14_ROOT/configs/exp14_lr1e-6.json"
elif [ "$arm" = "interleaved_sched2" ]; then
  S="$EXP14_ROOT/schedules/schedule_smooth_joint_9002.jsonl"
  ORDER="interleaved"
  CFG="$EXP14_ROOT/configs/exp14_lr5e-6.json"
elif [ "$arm" = "stage_sorted_sched2" ]; then
  S="$EXP14_ROOT/schedules/schedule_smooth_joint_9002.jsonl"
  ORDER="stage_sorted"
  CFG="$EXP14_ROOT/configs/exp14_lr5e-6.json"
else
  jr1_log "REFUSED: unknown arm $arm"; exit 9
fi

jr1_require "$S" "run build_schedules_exp14.py first"
jr1_require "$S.sha256" "missing schedule sha256 sidecar"
ACTUAL_S_SHA="$(sha256sum "$S" | cut -d' ' -f1)"
[ "$ACTUAL_S_SHA" = "$(tr -d '[:space:]' < "$S.sha256")" ] || {
  jr1_log "REFUSED: schedule $S sha256 differs from sidecar"; exit 8; }
jr1_require "$CFG" "missing Exp 14 config"

D="$EXP14_ROOT/runs/${arm}_s${seed}"
mkdir -p "$D"
if [ -f "$D/CELL_DONE" ]; then
  jr1_log "exp14 cell ${arm}_s${seed} already CELL_DONE; skipping"
  exit 0
fi
jr1_slurm_note "$D"
jr1_env_receipt "$D/env.json"
cp -n "$CFG" "$D/protocol_config.json" 2>/dev/null || true
jr1_log "exp14 arm=$arm order=$ORDER seed=$seed schedule=$(basename "$S") sha=$ACTUAL_S_SHA"
jr1_py -m jr1.train --replay-schedule "$S" --order "$ORDER" --seed "$seed" --config "$CFG" --out "$D" --resume
jr1_status_is "$D/receipt.json" complete || { jr1_log "exp14 train did not complete"; exit 7; }
jr1_eval_cell "$D"
date -Iseconds > "$D/CELL_DONE"
jr1_log "exp14 cell ${arm}_s${seed} done"
