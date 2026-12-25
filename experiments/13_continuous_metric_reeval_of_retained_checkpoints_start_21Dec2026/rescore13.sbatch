#!/usr/bin/env bash
#SBATCH -J exp13-rescore
#SBATCH -p normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/users/brando9/ut_jr1/exp13/logs/rescore_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=brando.science@gmail.com
set -euo pipefail

PY=/scratch/users/brando9/ut_jr1/venv/bin/python
ROOT=/scratch/users/brando9/ut_jr1/exp13
CODE="$ROOT/code"
export PYTHONPATH=/scratch/users/brando9/ut_jr1/code/experiments/03_qwen_joint_reasoning_retention/expt_v1
module load python/3.12.1 >/dev/null 2>&1 || true

echo "[$(date -Iseconds)] Starting Exp 13 CPU rescore on $(hostname)"
"$PY" "$CODE/rescore_exp13.py" \
  --data "$ROOT/out" \
  --cells "$ROOT/cells13.tsv" \
  --gsm8k /scratch/users/brando9/ut_jr1/data/eval/gsm8k_test.jsonl \
  --out "$ROOT/out_corrected_v1" \
  --analyzer "$CODE/analyze_exp13.py" \
  --analysis-out "$ROOT/analysis_exp13_corrected_v1.json"

echo "[$(date -Iseconds)] Starting Exp 13 independent verification"
"$PY" "$CODE/verify_exp13.py" \
  --data "$ROOT/out_corrected_v1" \
  --analysis "$ROOT/analysis_exp13_corrected_v1.json" \
  --cells "$ROOT/cells13.tsv" \
  --original-data "$ROOT/out" \
  --stale-analysis "$ROOT/analysis_exp13_0931_stale.json" \
  --require-rescoring \
  --out "$ROOT/verify_exp13_corrected_v1.json"

echo "[$(date -Iseconds)] Packing aggregate corrected metrics (no item dumps)"
cd "$ROOT/out_corrected_v1"
tar -czf "$ROOT/collected_corrected_v1_agg.tgz" */metrics.json */env.json */DONE
echo "[$(date -Iseconds)] Exp 13 CPU rescore and verification COMPLETE"
