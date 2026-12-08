#!/bin/bash
# One-time: create the Python environment. Run on the LOGIN node (needs internet).
#     bash hpc/setup_env.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/cluster.env
mkdir -p "$KD_SCRATCH" "$HF_HOME"

# Refuse to start on a nearly full filesystem (a full home quota breaks much more than this project).
MIN_FREE_GB="${KD_MIN_FREE_GB:-20}"
FREE_GB=$(df -Pk "$KD_SCRATCH" | awk 'NR==2 {print int($4 / 1024 / 1024)}')
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
    echo "ERROR: only ${FREE_GB} GB free at $KD_SCRATCH; need at least ${MIN_FREE_GB} GB."
    echo "Free up space first (see docs/WEEK1.md, step 2)."
    exit 1
fi
echo "Storage: $KD_SCRATCH (${FREE_GB} GB free)"

if [ -n "$MODULES_TO_LOAD" ]; then
    module load $MODULES_TO_LOAD
fi

if [ "$ENV_TYPE" = "conda" ]; then
    eval "$(conda shell.bash hook)"
    if [[ "$ENV_NAME" == */* ]]; then
        # ENV_NAME is a path: create the env in that folder
        if [ ! -d "$ENV_NAME" ]; then
            conda create -y -p "$ENV_NAME" "python=$PYTHON_VERSION"
        fi
    elif ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
        conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
    fi
    conda activate "$ENV_NAME"
else
    if [ ! -d "$ENV_NAME" ]; then
        python3 -m venv "$ENV_NAME"
    fi
    source "$ENV_NAME/bin/activate"
fi

# --no-cache-dir: don't keep a second copy of every wheel (~3 GB) in ~/.cache/pip
PIP="python -m pip install --no-cache-dir"
$PIP --upgrade pip
# torch>=2.6 is required: transformers refuses to resume from checkpoints on older torch (CVE-2025-32434).
TORCH_SPEC="${TORCH_SPEC:-torch>=2.6}"
if [ -n "$TORCH_INDEX_URL" ]; then
    $PIP "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL"
else
    $PIP "$TORCH_SPEC"
fi
# The constraint stops any other package from silently swapping in a different torch build.
CONSTRAINT_FILE="$KD_SCRATCH/torch-constraint.txt"
python -c "import torch; print('torch==' + torch.__version__)" > "$CONSTRAINT_FILE"
$PIP -r requirements.txt -c "$CONSTRAINT_FILE"

python - <<'EOF'
import torch, transformers, peft
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
print("transformers", transformers.__version__, "| peft", peft.__version__)
print("(No GPU on the login node is normal — the smoke test checks the GPU.)")
EOF
du -sh "$ENV_NAME" 2>/dev/null | awk '{print "Environment size: " $1}'
python -m pip freeze > "$KD_SCRATCH/requirements-lock.txt"   # exact versions, for reproducibility
echo "Exact package versions saved to $KD_SCRATCH/requirements-lock.txt"
echo "Environment ready."
