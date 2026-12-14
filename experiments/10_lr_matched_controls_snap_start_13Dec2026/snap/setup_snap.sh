#!/usr/bin/env bash
# Usage (on skampere2): bash setup_snap.sh <code_commit> <gpu_index_for_env_receipt>
# Clones the repo at <code_commit> to $JR1_STATE_ROOT/code, builds the hashed venv, prepares + hash-checks data and the
# pinned Qwen2.5-1.5B (prep.sbatch body, unchanged), writes PREP_OK. Idempotent.
set -euo pipefail
COMMIT=${1:?code commit}; GPU=${2:?gpu index}
ROOT=/lfs/$(hostname -s)/0/brando9/ut_exp10; mkdir -p "$ROOT"
if [ ! -d "$ROOT/code/.git" ]; then git clone -q https://github.com/brando90/unified-training "$ROOT/code"; fi
git -C "$ROOT/code" fetch -q origin && git -C "$ROOT/code" checkout -q "$COMMIT"
git -C "$ROOT/code" rev-parse HEAD > "$ROOT/code/CODE_COMMIT"
source "$ROOT/code/experiments/10_lr_matched_controls_snap_start_13Dec2026/snap/env_snap.sh"
( cd "$EXP10_DIR/configs" && sha256sum -c SHA256SUMS )
export CUDA_VISIBLE_DEVICES=$GPU
bash "$JR1_SH/prep.sbatch"
echo "SETUP_DONE $(date -Iseconds)"
