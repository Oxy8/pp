#!/usr/bin/env bash
set -eu
read -r host < /proc/sys/kernel/hostname
read -ra cpus < "$1/$host.cpus"
shift
exec taskset -c "${cpus[$SLURM_LOCALID]}" "$@"
