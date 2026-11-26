#!/bin/bash
#SBATCH --job-name=kd-teacher
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# T1: LoRA fine-tune Llama-3.2-3B, merge the adapter, then evaluate on the validation split.
# If the job hits the time limit, just resubmit — training resumes from the last checkpoint.
# Submit with: bash slurm/submit.sh slurm/train_teacher.sbatch

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

RUN=T1_teacher_lora_3b
python -m src.train --config configs/teacher_lora.yaml --set run_name=$RUN
python -m src.evaluate --model "$KD_OUTPUT_DIR/$RUN/final" --name $RUN --split val
