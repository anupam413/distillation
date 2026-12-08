#!/bin/bash
#SBATCH --job-name=kd-smoke
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# 1. Environment + data + model checks (src/smoke_test.py).
# 2. The REAL training code for 4 steps on both setups (3B LoRA teacher, 1B full fine-tune student),
#    so fp16 loss scaling, GPU memory, saving and adapter loading are tested before the long jobs.
# Takes ~10-15 minutes and deletes everything it creates.
# Submit with: bash slurm/submit.sh slurm/smoke_test.sbatch

cd "$SLURM_SUBMIT_DIR"
source hpc/activate.sh
set -eo pipefail

nvidia-smi
python -m src.smoke_test --model meta-llama/Llama-3.2-1B

# Short real runs: 4 optimizer steps, loss logged every step, nothing kept.
SHORT="--set max_steps=4 --set logging_steps=1 --set select_by=last --set save_checkpoints=false --set keep_checkpoints=false"
cleanup() { rm -rf "${KD_OUTPUT_DIR:?}"/smoke_* results/smoke_*; }
trap cleanup EXIT

echo; echo "=== 4 real training steps: 3B LoRA teacher (then load the adapter and generate) ==="
python -m src.train --config configs/teacher_lora.yaml --set run_name=smoke_lora $SHORT --force
python -m src.evaluate --model "$KD_OUTPUT_DIR/smoke_lora/final" --name smoke_lora --split val --limit 16

echo; echo "=== 4 real training steps: 1B full fine-tune student ==="
python -m src.train --config configs/student_sft.yaml --set run_name=smoke_sft $SHORT --force

echo; echo "=== summary ==="
python - <<'EOF'
import json
for run in ["smoke_lora", "smoke_sft"]:
    info = json.load(open(f"results/{run}/run_info.json"))
    loss = info["train_metrics"].get("train_loss")
    print(f"{run}: peak GPU memory {info['peak_gpu_mem_gb']} GB of 32 | mean train loss {loss:.3f}")
EOF
echo; echo "ALL SMOKE CHECKS PASSED"
