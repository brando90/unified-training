#!/usr/bin/env bash
#SBATCH -J exp15-w2
#SBATCH -p gpu
#SBATCH -C GPU_SKU:H100_SXM5
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/users/brando9/ut_jr1/exp15/logs/readiness_wave2_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=brando.science@gmail.com
set -euo pipefail

export HF_HOME=/scratch/users/brando9/ut_jr1/hf
export HF_HUB_OFFLINE=0
export TOKENIZERS_PARALLELISM=false
PY=/scratch/users/brando9/ut_jr1/venv/bin/python

mkdir -p /scratch/users/brando9/ut_jr1/exp15/{logs,readiness}
"$PY" /scratch/users/brando9/ut_jr1/exp15/readiness_exp15.py \
  --data-root /scratch/users/brando9/ut_jr1/data \
  --hf-home /scratch/users/brando9/ut_jr1/hf \
  --candidates tiiuae/Falcon3-3B-Base HuggingFaceTB/SmolLM3-3B-Base ibm-granite/granite-3.3-2b-base microsoft/phi-2 \
  --out /scratch/users/brando9/ut_jr1/exp15/readiness/readiness_wave2_summary.json
