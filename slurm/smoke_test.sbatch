#!/bin/bash
#SBATCH --job-name=kd-smoke
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Submit with: bash slurm/submit.sh slurm/smoke_test.sbatch

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

nvidia-smi
python -m src.smoke_test --model meta-llama/Llama-3.2-1B
