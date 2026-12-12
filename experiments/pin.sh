#!/usr/bin/env bash
set -eu
read -r host < /proc/sys/kernel/hostname
read -ra masks < "$1/$host.cpus"
mask=${masks[$SLURM_LOCALID]}
IFS=, read -ra team <<< "$mask"
export OMP_NUM_THREADS=${#team[@]} OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_SCHEDULE=$2
printf -v places '{%s},' "${team[@]}"
export OMP_PLACES=${places%,}
shift 2
exec taskset -c "$mask" "$@"
