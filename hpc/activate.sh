#!/bin/bash
# Load modules, activate the Python env, and set paths. Used by every job; also handy interactively:
#     source hpc/activate.sh
_KD_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_KD_REPO/hpc/cluster.env"

if [ -n "$MODULES_TO_LOAD" ]; then
    module load $MODULES_TO_LOAD
fi

if [ "$ENV_TYPE" = "conda" ]; then
    eval "$(conda shell.bash hook)"
    conda activate "$ENV_NAME"
else
    source "$ENV_NAME/bin/activate"
fi

mkdir -p "$HF_HOME" "$KD_OUTPUT_DIR"
export TOKENIZERS_PARALLELISM=false
# Less GPU memory fragmentation over long runs (KD peaks at ~31 of 34 GB); results are unchanged.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$_KD_REPO${PYTHONPATH:+:$PYTHONPATH}"

# Inside a SLURM job (compute node): never touch the network, read everything from the cache.
if [ -n "$SLURM_JOB_ID" ]; then
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    export WANDB_MODE=offline
fi

cd "$_KD_REPO"
