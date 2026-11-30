#!/usr/bin/env bash
# Pack Exp 07 small result files (no weights / optimizer state).
# The campaign-level jr1/sherlock/collect.sh only walks $JR1_STATE_ROOT/{dev,runs}
# (Exp 03/04). Exp 07 lives under $JR1_STATE_ROOT/exp07/runs, so use this script.
#   collect_exp07.sh
# Output: $EXP07_ROOT/collect/jr1_exp07_results_<stamp>.tgz and .sha256
set -euo pipefail
: "${JR1_STATE_ROOT:=/scratch/users/brando9/ut_jr1}"
: "${EXP07_ROOT:=$JR1_STATE_ROOT/exp07}"
cd "$EXP07_ROOT"
mkdir -p collect
stamp=$(date +%Y%m%d_%H%M%S)
list=collect/files_$stamp.txt
{
  ls -1 jobs.txt collect/cell_summaries.json collect/cell_metrics.json 2>/dev/null || true
  find schedules -type f 2>/dev/null || true
  find logs -type f -name '*.log' 2>/dev/null || true
  find "$JR1_STATE_ROOT/logs" -type f \( -name '*54133409*' -o -name '*jr1-e07*' \) 2>/dev/null || true
  find runs -type f \( -name 'receipt.json' -o -name 'log.jsonl' -o -name 'slurm.json' -o -name 'env.json' \
    -o -name 'config.json' -o -name 'protocol_config.json' -o -name 'CELL_DONE' \
    -o -name 'summary.json' -o -name 'jr1_ckpt.json' -o -name 'schedule_*' -o -name 'items_*.jsonl' \) \
    -not -path '*/state/*' 2>/dev/null | grep -v '/ckpt_[0-9]*/config.json$' || true
} | sort -u > "$list"
out=collect/jr1_exp07_results_$stamp.tgz
tar czf "$out" -T "$list"
sha256sum "$out" | tee "$out.sha256"
echo "files: $(wc -l < "$list")  size: $(du -h "$out" | cut -f1)"
echo "root: $EXP07_ROOT/$out"
