#!/usr/bin/env bash
#SBATCH --job-name=sop-compare
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=sop-compare-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=1
exec python3 -u -m experiments.diagnostics batch --output "results/diagnostics-$SLURM_JOB_ID" "$@"
