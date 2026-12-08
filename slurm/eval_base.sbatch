#!/bin/bash
#SBATCH --job-name=kd-eval-base
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out
# Baselines without any fine-tuning: S0 (1B base) and T0 (3B base), on the validation and test splits.
# Submit with: bash slurm/submit.sh slurm/eval_base.sbatch

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

MODELS=(meta-llama/Llama-3.2-1B meta-llama/Llama-3.2-3B)
NAMES=(S0_base_1b T0_base_3b)
i=$SLURM_ARRAY_TASK_ID

for split in val test; do
    python -m src.evaluate --model "${MODELS[$i]}" --name "${NAMES[$i]}" --split "$split"
done
