#!/bin/bash
#SBATCH --job-name=kd-smoke2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Week-2 check on the GPU before the real runs (~20 min). Each run trains 4 steps on the 128 LONGEST
# training examples (worst-case memory), then runs the end-of-epoch validation check on 32 examples:
#   1. SFT student through the new trainer
#   2. KD student, full vocabulary, with week 1's teacher (the new teacher isn't trained yet)
#   3. KD student, top-10
#   4. LoRA teacher through the new trainer
# Then reloads the saved KD student and scores 16 validation answers. Deletes everything it creates.
# Submit with: bash slurm/submit.sh slurm/smoke_kd.sbatch

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

export KD_RESULTS_DIR="$KD_OUTPUT_DIR/smoke2_results"   # keeps smoke results out of results/
cleanup() { rm -rf "${KD_OUTPUT_DIR:?}"/smoke2_*; }
trap cleanup EXIT

OLD_TEACHER="$KD_OUTPUT_DIR/T1_teacher_lora_3b/final"
if [ ! -f "$OLD_TEACHER/adapter_config.json" ]; then
    echo "ERROR: week-1 teacher not found at $OLD_TEACHER"
    exit 1
fi
SHORT="--set max_steps=4 --set logging_steps=1 --set debug_longest=128 --set val_rouge_limit=32 --force"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo; echo "=== 1. SFT student (new trainer) ==="
python -m src.train --config configs/student_sft.yaml --set run_name=smoke2_sft $SHORT

echo; echo "=== 2. KD student, full vocabulary ==="
python -m src.train --config configs/student_kd.yaml --set run_name=smoke2_kd --set teacher_model="$OLD_TEACHER" $SHORT

echo; echo "=== 3. KD student, top-10 ==="
python -m src.train --config configs/student_kd.yaml --set run_name=smoke2_kdtop10 \
    --set teacher_model="$OLD_TEACHER" --set kd_top_k=10 $SHORT

echo; echo "=== 4. LoRA teacher (new trainer) ==="
python -m src.train --config configs/teacher_lora.yaml --set run_name=smoke2_lora \
    --set max_steps=2 --set logging_steps=1 --set val_rouge_limit=32 --force

echo; echo "=== reload the saved KD student and score 16 answers ==="
python -m src.evaluate --model "$KD_OUTPUT_DIR/smoke2_kd/final" --name smoke2_kd --split val --limit 16

echo; echo "=== summary ==="
python - <<'EOF'
import json, os
root = os.environ["KD_RESULTS_DIR"]
for run in ["smoke2_sft", "smoke2_kd", "smoke2_kdtop10", "smoke2_lora"]:
    info = json.load(open(f"{root}/{run}/run_info.json"))
    last = [e for e in json.load(open(f"{root}/{run}/train_log.json")) if "loss" in e][-1]
    extra = "  ".join(f"{k}={last[k]}" for k in ("ce", "kl", "topk_mass") if k in last)
    val = info["val_rouge_by_epoch"][-1]
    print(f"{run:<15} peak GPU memory {info['peak_gpu_mem_gb']:>5} GB "
          f"(reserved {info.get('peak_gpu_mem_reserved_gb', '?'):>5}) of 34 | {extra} | "
          f"val ROUGE-L (32 ex.) {val['val_rougeL']} in {val['val_gen_seconds']}s")
EOF

# transformers prints this when it swaps greedy decoding for the model's sampling defaults
LOG="logs/kd-smoke2-${SLURM_JOB_ID}.out"
if [ -f "$LOG" ] && grep -q "default values have been modified" "$LOG"; then
    echo; echo "FAILED: generation fell back to the model's sampling defaults (see the warning above)"
    exit 1
fi
echo "decoding check: greedy (no sampling-defaults warning in $LOG)"
echo; echo "ALL WEEK-2 SMOKE CHECKS PASSED"
