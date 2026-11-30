#!/usr/bin/env bash
#SBATCH -J jr1-e07
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=brando.science@gmail.com
set -euo pipefail
: "${JR1_STATE_ROOT:=/scratch/users/brando9/ut_jr1}"
: "${EXP07_ROOT:=$JR1_STATE_ROOT/exp07}"
JR1_SH=${JR1_SH:-$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock}
source "$JR1_SH/env.sh"
source "$JR1_SH/common.sh"
cd "$JR1_STATE_ROOT"

jr1_require PREP_OK "run prep first"
I=${SLURM_ARRAY_TASK_ID:?cells07.sbatch is an array job}
ARMS=(joint_prefix_rl_tail stage_sorted_rl_pt_replay rl_first_then_joint_suffix stage_sorted_const_lr)
seed=$((1101 + I / 4))
arm=${ARMS[$((I % 4))]}

S="$EXP07_ROOT/schedules/schedule_${arm}.jsonl"
jr1_require "$S.sha256" "build_schedules.py must finish first"
[ "$(sha256sum "$S" | cut -d' ' -f1)" = "$(cat "$S.sha256" | tr -d '[:space:]')" ] || {
  jr1_log "REFUSED: schedule $S sha256 mismatch"; exit 8; }

if [ "$arm" = "stage_sorted_const_lr" ]; then
  CFG="$EXP07_ROOT/code/configs/exp07_constant.json"
else
  CFG="$EXP07_ROOT/code/configs/exp07_cosine.json"
fi
jr1_require "$CFG" "frozen Exp 07 config"
jr1_py -m jr1.sherlock.tools check-frozen --config "$CFG"

D="$EXP07_ROOT/runs/${arm}_s${seed}"
mkdir -p "$D"
jr1_slurm_note "$D"
jr1_env_receipt "$D/env.json"
cp -n "$CFG" "$D/protocol_config.json" 2>/dev/null || true
jr1_log "exp07 replay arm=$arm seed=$seed"
jr1_py -m jr1.train --replay-schedule "$S" --order interleaved --seed "$seed" --config "$CFG" --out "$D" --resume
jr1_status_is "$D/receipt.json" complete || { jr1_log "exp07 train did not complete"; exit 7; }
jr1_eval_cell "$D"
date -Iseconds > "$D/CELL_DONE"
jr1_log "exp07 cell ${arm}_s${seed} done"
