#!/bin/bash
#SBATCH --job-name=kd-seqkd-data
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Sequence-level KD data: the T1v2 teacher's greedy answers to all 12,860 training prompts
# (~1-1.5 h) -> data/train_seqkd.jsonl and data/seqkd_stats.json.
# Submit after the teacher: bash slurm/submit.sh slurm/make_seqkd.sbatch --dependency=afterok:<teacher job id>

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

python -m src.make_seqkd_data --teacher "$KD_OUTPUT_DIR/T1v2_teacher_lora_3b/final"
