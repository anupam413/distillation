#!/bin/bash
# Submit every line of a task file as one SLURM job array.
#     bash slurm/submit_tasks.sh tasks/week2_sft.txt                 # at most 4 at a time (default)
#     bash slurm/submit_tasks.sh tasks/week2_sft.txt 2               # at most 2 at a time
#     bash slurm/submit_tasks.sh tasks/week2_kd_tune.txt 4 --dependency=afterok:12345
# Extra arguments after the first two go to sbatch. Logs: logs/kd-<taskfile>-<jobid>_<index>.out
set -eo pipefail
cd "$(dirname "$0")/.."

TASKS="$1"
PARALLEL="${2:-4}"
if [ -z "$TASKS" ]; then
    echo "usage: bash slurm/submit_tasks.sh tasks/<file>.txt [max_parallel] [extra sbatch args]"
    exit 1
fi
if [ ! -f "$TASKS" ]; then
    echo "ERROR: $TASKS not found in $(pwd). Copy tasks/ from the laptop (scp) first. Available:"
    ls tasks/
    exit 1
fi
shift
[ $# -gt 0 ] && shift

N=$(grep -cvE '^[[:space:]]*(#|$)' "$TASKS" || true)
if [ "$N" -lt 1 ]; then
    echo "$TASKS has no tasks"
    exit 1
fi
NAME="kd-$(basename "$TASKS" .txt)"
echo "$TASKS: $N tasks, at most $PARALLEL at a time. Logs: logs/$NAME-<jobid>_<index>.out"
bash slurm/submit.sh slurm/run_tasks.sbatch --array=0-$((N - 1))%"$PARALLEL" --job-name="$NAME" \
    --export=ALL,TASKS="$TASKS" "$@"
