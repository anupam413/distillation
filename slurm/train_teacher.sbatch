#!/bin/bash
#SBATCH --job-name=kd-teacher
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# T1v2: LoRA fine-tune Llama-3.2-3B, keep the epoch with the best validation ROUGE-L, save the adapter
# (~100 MB), then evaluate it on the validation and test splits. ~2 h on a V100.
# The adapter is KEPT: every KD student and the seqKD data use it.
# Submit with: bash slurm/submit.sh slurm/train_teacher.sbatch

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

RUN=T1v2_teacher_lora_3b
python -m src.train --config configs/teacher_lora.yaml --set run_name=$RUN
for split in val test; do
    python -m src.evaluate --model "$KD_OUTPUT_DIR/$RUN/final" --name $RUN --split $split
done
