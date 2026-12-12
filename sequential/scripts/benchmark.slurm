#!/usr/bin/env bash
#SBATCH --job-name=sop-seq
#SBATCH --partition=hype
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository or sequential directory}"
if [[ -d sequential ]]; then
    cd sequential
fi

make
srun --cpu-bind=cores python3 scripts/harness.py benchmark \
    --binary build/sop_seq --build-info build/compiler.txt \
    --output "results/hype-${SLURM_JOB_ID}" "$@"
