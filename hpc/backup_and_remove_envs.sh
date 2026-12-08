#!/bin/bash
# Back up every conda environment (except base) to small text files, then remove the
# environments to free space in $HOME. Also removes two download caches.
# Never touches: the base environment, ~/model, or anything else in $HOME.
# Asks for confirmation before deleting anything.
#     bash hpc/backup_and_remove_envs.sh
set -o pipefail

BACKUP_DIR="$HOME/env_backups"
CACHES=(
    "$HOME/.cache/huggingface/hub/models--meta-llama--Llama-2-7b-chat-hf"
    "$HOME/.cache/puccinialin"
)
mkdir -p "$BACKUP_DIR"

eval "$(conda shell.bash hook)"
conda activate base
BASE="$(conda info --base)"
mapfile -t ENVS < <(conda env list --json | python -c "import json, sys; print('\n'.join(json.load(sys.stdin)['envs']))")

echo "Free space before:"
df -h ~ | tail -1
echo

# ---- 1. back up each environment ----
TO_REMOVE=()
for prefix in "${ENVS[@]}"; do
    [ "$prefix" = "$BASE" ] && continue
    case "$prefix" in "$HOME/kd"*) continue ;; esac   # never touch this project's own env
    name="$(basename "$prefix")"
    echo "== $name ($(du -sh "$prefix" 2>/dev/null | cut -f1)) =="

    conda env export -p "$prefix" --no-builds > "$BACKUP_DIR/$name.yml" 2>/dev/null
    conda env export -p "$prefix" --from-history > "$BACKUP_DIR/$name.from-history.yml" 2>/dev/null
    if [ -x "$prefix/bin/python" ]; then
        "$prefix/bin/python" -c "import sys; print(sys.version.split()[0])" > "$BACKUP_DIR/$name-python-version.txt" 2>/dev/null
        if ! "$prefix/bin/python" -m pip freeze > "$BACKUP_DIR/$name-requirements.txt" 2>/dev/null; then
            echo "# pip is not installed in this environment; see $name.yml" > "$BACKUP_DIR/$name-requirements.txt"
        fi
    fi

    if grep -q "^dependencies:" "$BACKUP_DIR/$name.yml" 2>/dev/null; then
        n_pip=$(grep -cvE '^\s*(#|$)' "$BACKUP_DIR/$name-requirements.txt" 2>/dev/null)
        n_pip=${n_pip:-0}
        echo "   backed up: $name.yml, $name.from-history.yml, $name-requirements.txt ($n_pip pip packages)"
        TO_REMOVE+=("$prefix")
    else
        echo "   BACKUP FAILED - this environment will NOT be removed"
    fi
done

cat > "$BACKUP_DIR/README.txt" <<'EOF'
Conda environment backups. For each environment <name>:
  <name>.yml                exact package list (conda + pip)
  <name>.from-history.yml   only the packages that were explicitly requested (most portable)
  <name>-requirements.txt   pip packages (pip freeze)
  <name>-python-version.txt Python version

Recreate an environment:
  conda env create -f <name>.yml

If that fails (e.g. an exact version is no longer available), rebuild from the pip list:
  conda create -n <name> python=$(cat <name>-python-version.txt) -y
  conda activate <name>
  pip install -r <name>-requirements.txt

PyTorch builds with a CUDA tag (e.g. torch==2.4.0+cu121) come from PyTorch's own index:
  pip install -r <name>-requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
Lines like "pkg @ file:///..." or "-e ..." point to local source folders; reinstall those
from the project's source code (pip install -e <folder>).
EOF

# ---- 2. confirm ----
echo
echo "Backups are in $BACKUP_DIR"
echo
echo "About to DELETE:"
for p in "${TO_REMOVE[@]}"; do echo "  environment  $p"; done
for c in "${CACHES[@]}"; do
    [ -e "$c" ] && echo "  cache        $c ($(du -sh "$c" 2>/dev/null | cut -f1))"
done
echo "Not touched: the base environment, ~/model, and everything else in $HOME"
echo
read -r -p "Proceed with deletion? Type y to confirm: " answer
if [ "$answer" != "y" ] && [ "$answer" != "Y" ]; then
    echo "Nothing deleted."
    exit 0
fi

# ---- 3. delete ----
for p in "${TO_REMOVE[@]}"; do
    echo "removing $p"
    conda env remove -p "$p" -y > /dev/null
done
for c in "${CACHES[@]}"; do
    rm -rf "$c"
done
conda clean --all -y > /dev/null   # packages that only the removed environments used

echo
echo "Free space after:"
df -h ~ | tail -1
