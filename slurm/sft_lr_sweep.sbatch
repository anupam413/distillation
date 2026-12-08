#!/bin/bash
#SBATCH --job-name=kd-sft-sweep
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-3%2
#SBATCH --output=logs/%x-%A_%a.out
# S1 learning-rate sweep: full fine-tuning of Llama-3.2-1B (no distillation), seed 42.
# At most 2 run at once (%2) to limit disk use; each model is deleted after it is scored —
# only the results (results/<run>/) are kept. Week 2 retrains the chosen LR with 3 seeds.
# Pick the LR with the best *validation* ROUGE-L:  python -m src.collect_results --filter S1_ --sort rougeL
# Submit with: bash slurm/submit.sh slurm/sft_lr_sweep.sbatch

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

LRS=(5.0e-6 1.0e-5 2.0e-5 5.0e-5)
LR=${LRS[$SLURM_ARRAY_TASK_ID]}
RUN="S1_sft_1b_lr${LR}_s42"

if [ -f "results/$RUN/eval_val.json" ]; then
    echo "[skip] $RUN already trained and scored"
    exit 0
fi
python -m src.train --config configs/student_sft.yaml --set learning_rate=$LR --set run_name=$RUN
python -m src.evaluate --model "$KD_OUTPUT_DIR/$RUN/final" --name "$RUN" --split val
rm -rf "${KD_OUTPUT_DIR:?}/$RUN"
echo "[cleanup] deleted model for $RUN (results kept in results/$RUN/)"
