#!/usr/bin/env bash
#SBATCH --job-name=sop-hybrid
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=10:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=sop-hybrid-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec python3 -u -m experiments.hybrid_suite --output "results/hybrid-$SLURM_JOB_ID" "$@"
