#!/bin/bash
#SBATCH --job-name=kd-tasks
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Runs ONE line of a task file per array index. Submit with slurm/submit_tasks.sh, not directly:
#     bash slurm/submit_tasks.sh tasks/week2_sft.txt 3
# Task line:  RUN_NAME  CONFIG  EVAL_SPLITS  [--set key=value ...]
# Each task: train -> evaluate on each split -> delete the model (results/ keeps everything needed).
# A task whose evaluations all exist is skipped, so resubmitting a task file only runs what's missing.

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

LINE=$(grep -vE '^[[:space:]]*(#|$)' "$TASKS" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$LINE" ]; then
    echo "No task $SLURM_ARRAY_TASK_ID in $TASKS"
    exit 0
fi
read -r RUN CONFIG SPLITS OVERRIDES <<< "$LINE"
echo "task $SLURM_ARRAY_TASK_ID of $TASKS: $RUN | $CONFIG | evaluate on: $SPLITS | $OVERRIDES"

FREE_GB=$(df -Pk "$KD_OUTPUT_DIR" | awk 'NR==2 {print int($4 / 1024 / 1024)}')
if [ "$FREE_GB" -lt 5 ]; then
    echo "ERROR: only ${FREE_GB} GB free for $KD_OUTPUT_DIR; a student needs ~2.5 GB. Free space and resubmit."
    exit 1
fi

IFS=, read -ra SPLIT_LIST <<< "$SPLITS"
missing=0
for s in "${SPLIT_LIST[@]}"; do
    [ -f "results/$RUN/eval_$s.json" ] || missing=1
done
if [ "$missing" = 0 ]; then
    echo "[skip] $RUN: all evaluations already exist"
    exit 0
fi

# shellcheck disable=SC2086  # OVERRIDES is intentionally split into separate --set arguments
python -m src.train --config "$CONFIG" --set run_name="$RUN" $OVERRIDES
for s in "${SPLIT_LIST[@]}"; do
    python -m src.evaluate --model "$KD_OUTPUT_DIR/$RUN/final" --name "$RUN" --split "$s"
done
rm -rf "${KD_OUTPUT_DIR:?}/$RUN"   # ~2.5 GB per student; the scores and predictions are in results/
echo "[task done] $RUN"
