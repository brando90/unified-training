#!/usr/bin/env bash
# Submit Exp 08 confirmatory array (0-8) on Sherlock with pinned GPU_SKU=H100_SXM5.
set -euo pipefail

: "${JR1_STATE_ROOT:=/scratch/users/brando9/ut_jr1}"
: "${EXP08_ROOT:=$JR1_STATE_ROOT/exp08}"
export GPU_SKU="${GPU_SKU:-H100_SXM5}"
if [ "$GPU_SKU" != "H100_SXM5" ]; then
  echo "REFUSED: Exp 08 pins GPU_SKU=H100_SXM5 so pooled n=6 never mixes hardware (got $GPU_SKU)" >&2
  exit 9
fi

export JR1_SH="${JR1_SH:-$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock}"
source "$JR1_SH/env.sh"

for req in \
  "$JR1_STATE_ROOT/PREP_OK" \
  "$EXP08_ROOT/schedules/schedule_jr1_9001.jsonl.sha256" \
  "$EXP08_ROOT/schedules/schedule_joint_prefix_rl_tail.jsonl.sha256" \
  "$EXP08_ROOT/code/configs/jr1.json" \
  "$EXP08_ROOT/code/configs/exp07_cosine.json" \
  "$EXP08_ROOT/code/cells08.sbatch"
do
  [ -e "$req" ] || { echo "REFUSED: missing required file $req (see plan/plan.md)" >&2; exit 2; }
done

array="${EXP08_ARRAY:-0-8}"
args=(-C "GPU_SKU:$GPU_SKU" --export="ALL,JR1_STATE_ROOT=$JR1_STATE_ROOT,EXP08_ROOT=$EXP08_ROOT,GPU_SKU=$GPU_SKU" --array="$array")
[ -n "${JR1_TIME:-}" ] && args+=(-t "$JR1_TIME")

cd "$JR1_STATE_ROOT"
mkdir -p logs "$EXP08_ROOT/runs"
SBATCH_FILE="$EXP08_ROOT/code/cells08.sbatch"

if [ "${JR1_TEST_ONLY:-0}" = 1 ]; then
  sbatch --test-only "${args[@]}" "$@" "$SBATCH_FILE"
  exit 0
fi

id=$(sbatch --parsable "${args[@]}" "$@" "$SBATCH_FILE")
if [ -z "${EXP08_COMMIT:-}" ] && [ -s "$EXP08_ROOT/EXP08_FREEZE_COMMIT" ]; then
  EXP08_COMMIT="$(tr -d '[:space:]' < "$EXP08_ROOT/EXP08_FREEZE_COMMIT")"
fi
EXP08_COMMIT="${EXP08_COMMIT:-$(git -C "$EXP08_ROOT/code" rev-parse HEAD 2>/dev/null || echo unknown)}"
echo "$(date -Iseconds) exp08 $id GPU_SKU=$GPU_SKU array=$array code=$JR1_CODE_COMMIT exp08_commit=$EXP08_COMMIT args=$*" | tee -a "$EXP08_ROOT/jobs.txt"
echo "$id"
