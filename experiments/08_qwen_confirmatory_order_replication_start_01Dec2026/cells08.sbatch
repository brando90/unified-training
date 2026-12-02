#!/usr/bin/env bash
#SBATCH -J jr1-e08
#SBATCH -p gpu
#SBATCH -C GPU_SKU:H100_SXM5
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
: "${EXP08_ROOT:=$JR1_STATE_ROOT/exp08}"
REQ_GPU_SKU="${GPU_SKU:-}"
JR1_SH="${JR1_SH:-$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock}"
source "$JR1_SH/env.sh"
source "$JR1_SH/common.sh"
if [ -n "$REQ_GPU_SKU" ]; then
  export GPU_SKU="$REQ_GPU_SKU"
fi
cd "$JR1_STATE_ROOT"

[ "$GPU_SKU" = "H100_SXM5" ] || {
  jr1_log "REFUSED: Exp 08 pins GPU_SKU=H100_SXM5 (got $GPU_SKU)"; exit 9; }
if [ "${JR1_LOCAL:-0}" != 1 ]; then
  [ "$JR1_CODE_COMMIT" = "22e2a426a4bd40fa83e825f0b0d498af9a300ba0" ] || {
    jr1_log "REFUSED: JR1_CODE_COMMIT=$JR1_CODE_COMMIT != 22e2a426a4bd40fa83e825f0b0d498af9a300ba0"; exit 9; }
fi

jr1_require PREP_OK "run prep first"
I=${SLURM_ARRAY_TASK_ID:?cells08.sbatch is an array job (0-8)}
if [ "$I" -lt 0 ] || [ "$I" -gt 8 ]; then
  jr1_log "REFUSED: SLURM_ARRAY_TASK_ID=$I outside 0..8"; exit 9
fi

ARMS=(interleaved stage_sorted joint_prefix_rl_tail)
seed=$((1104 + I / 3))
arm=${ARMS[$((I % 3))]}
if [ "$seed" -lt 1104 ] || [ "$seed" -gt 1106 ]; then
  jr1_log "REFUSED: seed=$seed outside fresh cohort 1104..1106 (never rerun 1101..1103)"; exit 9
fi

if [ "$arm" = "interleaved" ]; then
  S="$EXP08_ROOT/schedules/schedule_jr1_9001.jsonl"
  EXPECTED_S_SHA="db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"
  ORDER="interleaved"
  CFG="$EXP08_ROOT/code/configs/jr1.json"
  EXPECTED_CFG_SHA="00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05"
elif [ "$arm" = "stage_sorted" ]; then
  S="$EXP08_ROOT/schedules/schedule_jr1_9001.jsonl"
  EXPECTED_S_SHA="db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"
  ORDER="stage_sorted"
  CFG="$EXP08_ROOT/code/configs/jr1.json"
  EXPECTED_CFG_SHA="00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05"
elif [ "$arm" = "joint_prefix_rl_tail" ]; then
  S="$EXP08_ROOT/schedules/schedule_joint_prefix_rl_tail.jsonl"
  EXPECTED_S_SHA="94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6"
  ORDER="interleaved"
  CFG="$EXP08_ROOT/code/configs/exp07_cosine.json"
  EXPECTED_CFG_SHA="25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3"
else
  jr1_log "REFUSED: unknown arm $arm"; exit 9
fi

jr1_require "$S" "run build_schedules.py first"
jr1_require "$S.sha256" "run build_schedules.py first"
ACTUAL_S_SHA="$(sha256sum "$S" | cut -d' ' -f1)"
[ "$ACTUAL_S_SHA" = "$(tr -d '[:space:]' < "$S.sha256")" ] || {
  jr1_log "REFUSED: schedule $S sha256 differs from sidecar"; exit 8; }
[ "$ACTUAL_S_SHA" = "$EXPECTED_S_SHA" ] || {
  jr1_log "REFUSED: schedule $S sha256 $ACTUAL_S_SHA != pinned $EXPECTED_S_SHA"; exit 8; }

jr1_require "$CFG" "frozen Exp 08 config"
ACTUAL_CFG_SHA="$(sha256sum "$CFG" | cut -d' ' -f1)"
[ "$ACTUAL_CFG_SHA" = "$EXPECTED_CFG_SHA" ] || {
  jr1_log "REFUSED: config $CFG sha256 $ACTUAL_CFG_SHA != pinned $EXPECTED_CFG_SHA"; exit 8; }
jr1_py -m jr1.sherlock.tools check-frozen --config "$CFG"

D="$EXP08_ROOT/runs/${arm}_s${seed}"
mkdir -p "$D"
jr1_slurm_note "$D"
jr1_env_receipt "$D/env.json"
cp -n "$CFG" "$D/protocol_config.json" 2>/dev/null || true
jr1_log "exp08 replay arm=$arm order=$ORDER seed=$seed"
jr1_py -m jr1.train --replay-schedule "$S" --order "$ORDER" --seed "$seed" --config "$CFG" --out "$D" --resume
jr1_status_is "$D/receipt.json" complete || { jr1_log "exp08 train did not complete"; exit 7; }
jr1_eval_cell "$D"
date -Iseconds > "$D/CELL_DONE"
jr1_log "exp08 cell ${arm}_s${seed} done"
