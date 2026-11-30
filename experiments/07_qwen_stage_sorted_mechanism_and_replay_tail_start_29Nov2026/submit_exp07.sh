#!/usr/bin/env bash
# Submit Exp 07 array (0-11) on Sherlock with pinned GPU_SKU (default H100_SXM5).
set -euo pipefail
: "${JR1_STATE_ROOT:=/scratch/users/brando9/ut_jr1}"
: "${EXP07_ROOT:=$JR1_STATE_ROOT/exp07}"
export GPU_SKU="${GPU_SKU:-H100_SXM5}"
export JR1_SH="${JR1_SH:-$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock}"
source "$JR1_SH/env.sh"

array="${EXP07_ARRAY:-0-11}"
args=(-C "GPU_SKU:$GPU_SKU" --export="ALL,JR1_STATE_ROOT=$JR1_STATE_ROOT,EXP07_ROOT=$EXP07_ROOT,GPU_SKU=$GPU_SKU" --array="$array")
[ -n "${JR1_TIME:-}" ] && args+=(-t "$JR1_TIME")
cd "$JR1_STATE_ROOT"
mkdir -p logs "$EXP07_ROOT/runs"
SBATCH_FILE="$EXP07_ROOT/code/cells07.sbatch"
if [ "${JR1_TEST_ONLY:-0}" = 1 ]; then
  sbatch --test-only "${args[@]}" "$@" "$SBATCH_FILE"
  exit 0
fi
id=$(sbatch --parsable "${args[@]}" "$@" "$SBATCH_FILE")
EXP07_COMMIT=${EXP07_COMMIT:-$(git -C "$EXP07_ROOT/code" rev-parse HEAD 2>/dev/null || echo unknown)}
echo "$(date -Iseconds) exp07 $id GPU_SKU=$GPU_SKU array=$array code=$JR1_CODE_COMMIT exp07_commit=$EXP07_COMMIT args=$*" | tee -a "$EXP07_ROOT/jobs.txt"
echo "$id"
