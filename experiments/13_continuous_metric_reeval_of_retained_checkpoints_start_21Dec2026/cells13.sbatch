#!/usr/bin/env bash
# Exp 13 array: one task per checkpoint. Submit: sbatch --array=0-N cells13.sbatch   (manifest: cells13.tsv, columns tag ckpt stored regen)
#SBATCH -J e13
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:30:00
#SBATCH -o /scratch/users/brando9/ut_jr1/exp13/logs/%x_%A_%a.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=brando.science@gmail.com
set -euo pipefail
D=/scratch/users/brando9/ut_jr1; E=$D/exp13
export PYTHONPATH=$D/code/experiments/03_qwen_joint_reasoning_retention/expt_v1:$E/code HF_HOME=$D/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $E/cells13.tsv)
IFS=$'\t' read -r TAG CKPT STORED REGEN <<<"$LINE"
[ -f "$E/out/$TAG/DONE" ] && { echo "already done $TAG"; exit 0; }
if [ "$TAG" = "base_8shot" ]; then
  $D/venv/bin/python $E/code/eval_exp13.py --tag "$TAG" --ckpt "$CKPT" --cot8 --out $E/out
else
  $D/venv/bin/python $E/code/eval_exp13.py --tag "$TAG" --ckpt "$CKPT" --stored "$STORED" --regen-greedy "$REGEN" --out $E/out
fi
