#!/bin/bash
# One-time: create the Python environment. Run on the LOGIN node (needs internet).
#     bash hpc/setup_env.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/cluster.env
mkdir -p "$KD_SCRATCH" "$PIP_CACHE_DIR"

if [ -n "$MODULES_TO_LOAD" ]; then
    module load $MODULES_TO_LOAD
fi

if [ "$ENV_TYPE" = "conda" ]; then
    eval "$(conda shell.bash hook)"
    if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
        conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
    fi
    conda activate "$ENV_NAME"
else
    if [ ! -d "$ENV_NAME" ]; then
        python3 -m venv "$ENV_NAME"
    fi
    source "$ENV_NAME/bin/activate"
fi

python -m pip install --upgrade pip
# torch>=2.6 is required: transformers refuses to resume from checkpoints on older torch (CVE-2025-32434).
TORCH_SPEC="${TORCH_SPEC:-torch>=2.6}"
if [ -n "$TORCH_INDEX_URL" ]; then
    python -m pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL"
else
    python -m pip install "$TORCH_SPEC"
fi
# The constraint stops any other package from silently swapping in a different torch build.
CONSTRAINT_FILE="$KD_SCRATCH/torch-constraint.txt"
python -c "import torch; print('torch==' + torch.__version__)" > "$CONSTRAINT_FILE"
python -m pip install -r requirements.txt -c "$CONSTRAINT_FILE"

python - <<'EOF'
import torch, transformers, peft
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
print("transformers", transformers.__version__, "| peft", peft.__version__)
print("(No GPU on the login node is normal — the smoke test checks the GPU.)")
EOF
echo "Environment ready."
