"""Run the pure MPI and MPI/OpenMP comparison within a single Slurm allocation."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

from .diagnostics import CASES, ROOT, atomic_text, write_json


# Put the primary same-hardware comparisons first, on both workloads.
LARGE_CASES = ("opt-4x20", "hyb-socket-static", "hyb-socket-dynamic", "hyb-node-static",
               "opt-4x40-smt", "hyb-socket-smt-static")
CORE_CASES = (
    "opt-4x20", "hyb-socket-static", "hyb-node-static", "hyb-socket-dynamic",
    "hyb-socket-smt-static", "opt-4x40-smt", "hyb-socket-smt-dynamic",
    "hyb-node-dynamic", "hyb-node-smt-static", "hyb-node-smt-dynamic",
)
SCALING_CASES = (
    "mpi-4x20", "mpi-4x40-smt", "opt-1x20", "hyb-single-node-static",
    "hyb-single-node-dynamic", "hyb-omp-node-static", "hyb-omp-node-dynamic",
    "opt-2x10", "opt-2x20", "opt-1x10-packed",
    "opt-1x10-spread", "opt-1x1", "mpi-1x1", "mpi-1x20", "mpi-2x10",
    "mpi-2x20", "mpi-1x10-packed", "mpi-1x10-spread", "opt-1x4", "opt-4x1",
)


def diversity_inputs():
    # Rotate density order so a shortened run samples every size and density early.
    densities = ("loose", "medium", "tight")
    inputs = {}
    for seed in (17, 73, 119):
        for offset in range(3):
            for i, size in enumerate((192, 384, 768, 1536)):
                density = densities[(offset + i) % len(densities)]
                inputs[f"n{size}-{density}-s{seed}"] = (size, density, seed)
    return inputs


def snapshot(output, matrix, repeats):
    """Summarize committed samples, including a partly finished case."""
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(("profile", "case", "ranks", "threads_per_rank", "workers", "status",
                     "measured", "planned", "median_s", "mean_s", "speedup_vs_seq_median",
                     "speedup_vs_matched_opt_mpi_median", "sample_sd_s", "accepted_moves"))
    for profile, names in matrix.items():
        folder = output / profile
        failed = folder / "failures.json"
        failures = json.loads(failed.read_text()) if failed.exists() else {}
        solution = folder / "seq" / "solution.txt"
        moves = int(solution.read_text().splitlines()[1].split()[1]) if solution.exists() else ""
        records = {}
        for name in names:
            case_dir = folder / name
            times = case_dir / "times.csv"
            values = []
            if times.exists():
                with times.open() as f:
                    values = [float(row["search_seconds"]) for row in csv.DictReader(f) if row["phase"] == "measured"]
            status = "pending"
            if name in failures:
                status = "failed"
            elif (case_dir / "complete.json").exists():
                status = "complete"
            elif case_dir.exists():
                status = "partial"
            records[name] = status, values
        for name, (status, values) in records.items():
            case = CASES[name]
            median = statistics.median(values) if values else None
            def speedup(control):
                state, samples = records.get(control, ("pending", []))
                if median and status == state == "complete":
                    return round(statistics.median(samples) / median, 5)
                return ""
            control = f"opt-{case.nodes}x{case.per_node * case.threads}"
            if case.bind == "threads":
                control += "-smt"
            writer.writerow((profile, name, case.ranks, case.threads, case.ranks * case.threads,
                             status, len(values), repeats, median, statistics.mean(values) if values else "",
                             speedup("seq"), speedup(control) if name.startswith("hyb-") else "",
                             statistics.stdev(values) if len(values) >= 2 else "", moves))
    atomic_text(output / "comparison.csv", stream.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diversity", action="store_true", help="36 paired inputs on a fixed placement")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profiles", nargs="+", choices=("loose", "tight", "loose-large"),
                        default=("loose", "tight", "loose-large"))
    parser.add_argument("--cases", nargs="+", choices=[c for c in CASES if c != "seq"])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.diversity and (args.size != 1536 or args.seed != 42 or tuple(args.profiles) != ("loose", "tight", "loose-large")):
        parser.error("--diversity defines its own sizes, densities, and seeds")
    if args.size < 2 or args.repeats < 5 or len(set(args.profiles)) != len(args.profiles):
        parser.error("need size >= 2, repeats >= 5, and unique profiles")
    if args.cases and len(set(args.cases)) != len(args.cases):
        parser.error("duplicate case")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    matrix = {}
    if args.diversity:
        inputs = diversity_inputs()
        for key in inputs:
            matrix[key] = ("seq", *(args.cases or ("mpi-4x20", "opt-4x20", "hyb-socket-static")))
    else:
        inputs = {}
        for profile in args.profiles:
            cases = CORE_CASES + (SCALING_CASES if profile == "loose" else ())
            if profile == "loose-large":
                cases = LARGE_CASES
            matrix[profile] = ("seq", *(args.cases or cases))
            inputs[profile] = ((3 * args.size // 2, "loose", args.seed) if profile == "loose-large"
                               else (args.size, profile, args.seed))
    write_json(output / "instances.json", {
        key: dict(size=size, profile=density, seed=seed) for key, (size, density, seed) in inputs.items()
    })
    write_json(output / "matrix.json", matrix)

    # Slurm sends the advance warning to this batch process (B:USR1).
    # The end timestamp also covers clusters with delayed or absent warning delivery.
    end = int(os.environ.get("SLURM_JOB_END_TIME", "0")) or time.time() + 36000
    reason = None
    urgent = False
    def warning(signum, frame):
        nonlocal reason, urgent
        reason = signal.Signals(signum).name
        urgent = urgent or signum != signal.SIGUSR1
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, warning)
    stop = output / "STOP"
    failed = []
    snapshot(output, matrix, args.repeats)
    for profile, names in matrix.items():
        if reason or time.time() >= end - 300:
            reason = reason or "wall-time reserve"
            break
        size, workload, seed = inputs[profile]
        cmd = [sys.executable, "-u", "-m", "experiments.diagnostics", "batch",
               "--output", str(output / profile), "--profile", workload, "--size", str(size),
               "--seed", str(seed), "--repeats", str(args.repeats), "--cases", *names[1:]]
        write_json(output / "status.json", {"state": "running", "profile": profile})
        worker = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True,
                                  env={**os.environ, "SOP_STOP_FILE": str(stop)})
        next_snapshot = time.monotonic() + 30
        while worker.poll() is None:
            if time.time() >= end - 300:
                reason = reason or "wall-time reserve"
            if reason:
                atomic_text(stop, reason + "\n")
                # Let the worker validate and publish the in-flight sample if it can finish.
                drain_until = min(end - 60, time.time() + 180)
                while not urgent and worker.poll() is None and time.time() < drain_until:
                    time.sleep(0.2)
                if worker.poll() is None:
                    os.killpg(worker.pid, signal.SIGTERM)
                    try:
                        worker.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(worker.pid, signal.SIGKILL)
                break
            if time.monotonic() >= next_snapshot:
                snapshot(output, matrix, args.repeats)
                next_snapshot = time.monotonic() + 30
            time.sleep(0.25)
        code = worker.wait()
        if (output / profile / "failures.json").exists() or (
                code and (not reason or code not in (75, -signal.SIGTERM, -signal.SIGKILL))):
            failed.append(profile)
        snapshot(output, matrix, args.repeats)
    state = "stopped" if reason else ("failed" if failed else "complete")
    write_json(output / "status.json", {"state": state, "reason": reason, "failed_profiles": failed})
    print(f"{state}: {output / 'comparison.csv'}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
