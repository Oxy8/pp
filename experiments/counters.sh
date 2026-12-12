#!/usr/bin/env bash
set -eu
dir=$1
shift
if [[ ${SLURM_LOCALID} == 0 ]]; then
    read -r host < /proc/sys/kernel/hostname
    events=cycles,instructions,cache-references,cache-misses
    shopt -s nullglob
    for pmu in /sys/bus/event_source/devices/uncore_imc_*/; do
        name=$(basename "$pmu")
        for event in cas_count_read cas_count_write; do
            if [[ -f "${pmu}events/$event" ]]; then events+=",$name/$event/"; fi
        done
    done
    for group in "$events" cycles,instructions,cache-references,cache-misses; do
        if perf stat -a -e "$group" -- true 2>> "$dir/perf-$host.status"; then
            exec perf stat -a -x ';' -o "$dir/perf-$host.csv" -e "$group" -- "$@"
        fi
    done
    echo 'Node counters unavailable' >> "$dir/perf-$host.status"
fi
exec "$@"
