#!/bin/bash
# Submit a job with the partition/account/GPU settings from hpc/cluster.env.
#     bash slurm/submit.sh slurm/smoke_test.sbatch
#     bash slurm/submit.sh slurm/eval_teacher.sbatch --dependency=afterok:12345
# Any extra arguments are passed to sbatch.
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
source hpc/cluster.env

if [ $# -lt 1 ]; then
    echo "usage: bash slurm/submit.sh slurm/<job>.sbatch [extra sbatch args]"
    exit 1
fi
JOB="$1"
shift

ARGS=(--partition="$SLURM_PARTITION")
if [ -n "$SLURM_ACCOUNT" ]; then
    ARGS+=(--account="$SLURM_ACCOUNT")
fi
# shellcheck disable=SC2206  # intentional word-splitting of user-provided flag strings
ARGS+=($SLURM_GPU_ARGS $SLURM_EXTRA_ARGS)

mkdir -p logs
sbatch "${ARGS[@]}" "$@" "$JOB"
