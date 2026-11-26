#!/bin/bash
# One-time: download models + dataset, then build the fixed data split. Run on the LOGIN node.
# Prerequisite: Llama 3.2 access approved on huggingface.co, and `hf auth login` done.
#     bash hpc/download_assets.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source hpc/activate.sh

python -m src.download_assets
python -m src.prepare_data
echo "Data split written to data/ — see data/split_stats.json"
