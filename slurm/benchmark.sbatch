#!/bin/bash
#SBATCH --job-name=kd-benchmark
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Inference speed and memory: student (1B) vs teacher (3B + LoRA, merged). Writes results/benchmark.json.
# Submit with: bash slurm/submit.sh slurm/benchmark.sbatch      (~15 min)

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

python -m src.benchmark
