#!/usr/bin/env bash
#SBATCH --job-name=sop-diag

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with experiments.diagnostics from the repository}"
exec python3 -m experiments.diagnostics run "$@"
