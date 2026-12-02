#!/usr/bin/env bash
# Summarize all 9 planned Exp 08 cells into collect/cell_metrics.json and pack small artifacts
# (excluding model weights and optimizer state) into collect/jr1_exp08_results_<stamp>.tgz + .sha256.
# Usage: bash collect_exp08.sh [--light]
set -euo pipefail

: "${JR1_STATE_ROOT:=/scratch/users/brando9/ut_jr1}"
: "${EXP08_ROOT:=$JR1_STATE_ROOT/exp08}"
PY_BIN="${JR1_PY:-$JR1_STATE_ROOT/venv/bin/python}"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="python3"
fi

cd "$EXP08_ROOT"
mkdir -p collect

"$PY_BIN" "$EXP08_ROOT/code/analyze_exp08.py" \
  --collect-runs "$EXP08_ROOT/runs" \
  --out-metrics "$EXP08_ROOT/collect/cell_metrics.json"
sha256sum "$EXP08_ROOT/collect/cell_metrics.json" > "$EXP08_ROOT/collect/cell_metrics.json.sha256"

stamp=$(date +%Y%m%d_%H%M%S)
list="collect/files_$stamp.txt"
{
  ls -1 jobs.txt EXP08_FREEZE_COMMIT squeue_launch.txt collect/cell_metrics.json collect/cell_metrics.json.sha256 2>/dev/null || true
  find schedules -type f 2>/dev/null || true
  find logs -type f -name '*.log' 2>/dev/null || true
  find "$JR1_STATE_ROOT/logs" -type f -name '*jr1-e08*' 2>/dev/null || true
  find runs -type f \( -name 'receipt.json' -o -name 'log.jsonl' -o -name 'slurm.json' -o -name 'env.json' \
    -o -name 'config.json' -o -name 'protocol_config.json' -o -name 'CELL_DONE' \
    -o -name 'summary.json' -o -name 'jr1_ckpt.json' -o -name 'schedule_*' \) \
    -not -path '*/state/*' 2>/dev/null | grep -v '/ckpt_[0-9]*/config.json$' || true
  if [ "${1:-}" != "--light" ]; then
    find runs -type f -name 'items_*.jsonl' -not -path '*/state/*' 2>/dev/null || true
  fi
} | sort -u > "$list"

out="collect/jr1_exp08_results_$stamp.tgz"
tar czf "$out" -T "$list"
sha256sum "$out" | tee "$out.sha256"
echo "files: $(wc -l < "$list")  size: $(du -h "$out" | cut -f1)"
echo "metrics: $EXP08_ROOT/collect/cell_metrics.json"
echo "archive: $EXP08_ROOT/$out"
