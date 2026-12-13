#!/usr/bin/env python3
"""Test the sequential executable and run reproducible benchmarks."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone


MAX_COST = (1 << 63) - 1
PROFILES = {"loose": 1, "medium": 3, "tight": 6}


@dataclass(frozen=True)
class Instance:
    points: tuple
    precedence: tuple
    initial: tuple

    def write(self, path):
        lines = [f"{len(self.points)} {len(self.precedence)}"]
        lines.extend(f"{x} {y}" for x, y in self.points)
        lines.extend(f"{a} {b}" for a, b in self.precedence)
        lines.append(" ".join(map(str, self.initial)))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Solution:
    cost: int
    moves: int
    route: tuple

    def text(self):
        return f"cost {self.cost}\nmoves {self.moves}\nroute {' '.join(map(str, self.route))}\n"


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def route_cost(instance, route):
    return sum(distance(instance.points[a], instance.points[b]) for a, b in zip(route, route[1:]))


def respects_precedence(instance, route):
    position = {stop: index for index, stop in enumerate(route)}
    return all(position[a] < position[b] for a, b in instance.precedence)


def exhaustive_reference(instance):
    """Build and score every candidate from scratch. Use only for small instances."""
    route = instance.initial
    cost = route_cost(instance, route)
    moves = 0
    while True:
        best = None
        for start in range(1, len(route) - 1):
            for length in range(1, min(3, len(route) - 1 - start) + 1):
                end = start + length
                remainder = route[:start] + route[end:]
                for insert in range(1, len(remainder)):
                    candidate = remainder[:insert] + route[start:end] + remainder[insert:]
                    candidate_cost = route_cost(instance, candidate)
                    if candidate_cost < cost and respects_precedence(instance, candidate):
                        entry = (candidate_cost, start, length, insert, candidate)
                        if best is None or entry < best:
                            best = entry
        if best is None:
            return Solution(cost, moves, route)
        cost, _, _, _, route = best
        moves += 1


def verify_local_optimum(instance, route):
    """Verify the endpoint via adjacent block swaps, using precedence bit masks."""
    positions = {stop: index for index, stop in enumerate(route)}
    successors = [0] * len(route)
    predecessors = [0] * len(route)
    for before, after in instance.precedence:
        a, b = positions[before], positions[after]
        successors[a] |= 1 << b
        predecessors[b] |= 1 << a

    points = [instance.points[stop] for stop in route]
    edges = [distance(a, b) for a, b in zip(points, points[1:])]

    def improves(left, middle, right):
        # [left, middle) and [middle, right) swap places. Their internal edges stay.
        new = (distance(points[left - 1], points[middle])
               + distance(points[right - 1], points[left])
               + distance(points[middle - 1], points[right]))
        old = edges[left - 1] + edges[middle - 1] + edges[right - 1]
        return new < old

    for start in range(1, len(route) - 1):
        outgoing = incoming = 0
        for end in range(start + 1, min(start + 3, len(route) - 1) + 1):
            outgoing |= successors[end - 1]
            incoming |= predecessors[end - 1]
            for right in range(end + 1, len(route)):
                if improves(start, end, right) and not outgoing & ((1 << right) - (1 << end)):
                    raise ValueError(f"returned route can improve by relocating [{start}, {end}) right")
            for left in range(1, start):
                if improves(left, start, end) and not incoming & ((1 << start) - (1 << left)):
                    raise ValueError(f"returned route can improve by relocating [{start}, {end}) left")


def validate_solution(instance, solution):
    n = len(instance.points)
    if sorted(solution.route) != list(range(n)) or solution.route[0] != 0 or solution.route[-1] != n - 1:
        raise ValueError("output route is not a permutation with the required endpoints")
    if not respects_precedence(instance, solution.route):
        raise ValueError("output route violates a precedence constraint")
    initial_cost = route_cost(instance, instance.initial)
    if solution.cost != route_cost(instance, solution.route) or not 0 <= solution.cost <= initial_cost:
        raise ValueError("reported cost is incorrect or exceeds the initial route cost")
    saving = initial_cost - solution.cost
    if not 0 <= solution.moves <= saving or bool(solution.moves) != bool(saving):
        raise ValueError("move count is inconsistent with strict integer cost improvement")


def run_solver(binary, path, timeout):
    start = time.perf_counter()
    result = subprocess.run([str(binary), str(path)], capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - start
    if result.returncode:
        raise ValueError(f"{path.name}: solver exited {result.returncode}: {result.stderr.strip()}")
    lines = [line.split() for line in result.stdout.splitlines()]
    if (len(lines) != 3 or len(lines[0]) != 2 or len(lines[1]) != 2 or len(lines[2]) < 2
            or [line[0] for line in lines] != ["cost", "moves", "route"]):
        raise ValueError(f"{path.name}: unexpected solver output: {result.stdout!r}")
    timing = result.stderr.split()
    if len(timing) != 2 or timing[0] != "search_seconds":
        raise ValueError(f"{path.name}: unexpected solver timing: {result.stderr!r}")
    elapsed = float(timing[1])
    if not math.isfinite(elapsed) or elapsed < 0 or elapsed > wall:
        raise ValueError(f"{path.name}: invalid elapsed time {elapsed}")
    solution = Solution(int(lines[0][1]), int(lines[1][1]), tuple(map(int, lines[2][1:])))
    return solution, elapsed, wall


def check_case(binary, folder, name, instance, expected=None):
    path = folder / f"{name}.txt"
    instance.write(path)
    reference = exhaustive_reference(instance)
    if expected is not None and reference != expected:
        raise ValueError(f"{name}: fixture disagrees with oracle: {reference} != {expected}")
    actual, _, _ = run_solver(binary, path, 30)
    validate_solution(instance, actual)
    if actual != reference:
        raise ValueError(f"{name}: expected {reference}, got {actual}")
    verify_local_optimum(instance, actual.route)


def test(args):
    with tempfile.TemporaryDirectory(prefix="sop-tests-") as temp:
        folder = Path(temp)
        start_to_finish = Instance(((0, 0), (3, -4)), ((0, 1),), (0, 1))
        check_case(args.binary, folder, "endpoints", start_to_finish, Solution(7, 0, (0, 1)))
        line = ((0, 0), (10, 0), (1, 0), (11, 0))
        check_case(args.binary, folder, "blocked-move", Instance(line, ((1, 2),), tuple(range(4))),
                   Solution(29, 0, tuple(range(4))))
        check_case(args.binary, folder, "equivalent-moves", Instance(line, (), tuple(range(4))),
                   Solution(11, 1, (0, 2, 1, 3)))
        tie = Instance(((1, 0), (1, 0), (4, 4), (0, 4), (1, 1), (2, 5), (1, 4), (3, 4)),
                       ((3, 4), (3, 5)), tuple(range(8)))
        check_case(args.binary, folder, "route-depends-on-tie", tie,
                   Solution(18, 2, (0, 1, 6, 3, 4, 5, 2, 7)))
        three = Instance(((75, 83), (25, 98), (0, 67), (79, 63), (19, 48),
                          (13, 76), (98, 80), (42, 89), (89, 38), (61, 72)),
                         (), (0, 7, 1, 4, 2, 5, 6, 8, 3, 9))
        check_case(args.binary, folder, "three-stop-move", three,
                   Solution(369, 1, (0, 6, 8, 3, 7, 1, 4, 2, 5, 9)))
        try:
            verify_local_optimum(three, three.initial)
        except ValueError:
            pass
        else:
            raise ValueError("local-optimum verifier accepted a known improvable route")
        equal_points = Instance(((5, -7),) * 6, (), (0, 4, 2, 1, 3, 5))
        check_case(args.binary, folder, "zero-cost", equal_points, Solution(0, 0, equal_points.initial))
        limit = Instance(((-MAX_COST - 1, 0), (-1, 0)), (), (0, 1))
        check_case(args.binary, folder, "maximum-cost", limit, Solution(MAX_COST, 0, (0, 1)))
        expensive = Instance(((0, 0), (MAX_COST // 2, 0), (MAX_COST, 0), (MAX_COST, 0)), (), tuple(range(4)))
        check_case(args.binary, folder, "overflowing-candidate", expensive, Solution(MAX_COST, 0, tuple(range(4))))

        rng = random.Random(81347)
        for sample in range(250):
            n = rng.randint(3, 10)
            points = tuple((rng.randint(-5, 5), rng.randint(-5, 5)) for _ in range(n))
            route = (0, *rng.sample(range(1, n - 1), n - 2), n - 1)
            density = rng.choice((0, 0.1, 0.4, 0.9, 1))
            precedence = tuple((a, b) for i, a in enumerate(route) for b in route[i + 1:]
                               if rng.random() < density)
            check_case(args.binary, folder, f"random-{sample}", Instance(points, precedence, route))

        invalid = {
            "missing-stop": "2 0\n0 0\n0 0\n0\n",
            "duplicate-stop": "3 0\n0 0\n0 0\n0 0\n0 0 2\n",
            "wrong-endpoints": "3 0\n0 0\n0 0\n0 0\n1 0 2\n",
            "stop-out-of-range": "2 1\n0 0\n0 0\n0 2\n0 1\n",
            "precedence-violation": "2 1\n0 0\n0 0\n1 0\n0 1\n",
            "invalid-coordinate": "2 0\n0 0\n0 x\n0 1\n",
            "trailing-data": "2 0\n0 0\n0 0\n0 1\n42\n",
            "overflowing-cost": f"2 0\n{-MAX_COST - 1} 0\n0 0\n0 1\n",
        }
        for name, contents in invalid.items():
            path = folder / f"{name}.txt"
            path.write_text(contents, encoding="utf-8")
            result = subprocess.run([str(args.binary), str(path)], capture_output=True, text=True, timeout=30)
            if result.returncode != 1 or result.stdout or not result.stderr.startswith("error:"):
                raise ValueError(f"{name}: input was not rejected cleanly: {result}")
    print("Passed 8 fixed cases, 250 randomized exhaustive comparisons, and 8 invalid input cases.")


def generate_instance(n, profile, seed):
    # Separate random streams keep points and initial route identical across profiles.
    rng = random.Random(seed)
    points = tuple((rng.randrange(-100_000, 100_001), rng.randrange(-100_000, 100_001)) for _ in range(n))
    interior = rng.sample(range(1, n - 1), n - 2)
    edges = []
    for index, stop in enumerate(interior):
        available = range(index + 1, len(interior))
        for following in sorted(rng.sample(available, min(PROFILES[profile], len(available)))):
            edges.append((stop, interior[following]))
    return Instance(points, tuple(edges), (0, *interior, n - 1))


def file_sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_metadata(args):
    fields = ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_JOB_NUM_NODES",
              "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_CPU_BIND")
    metadata = {
        "utc_start": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "binary": str(args.binary),
        "binary_sha256": file_sha256(args.binary),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm": {name: os.environ[name] for name in fields if name in os.environ},
        "sizes": args.sizes,
        "profiles": args.profiles,
        "seeds": args.seeds,
        "repetitions": args.repeats,
        "warmups": args.warmups,
        "timeout_seconds": args.timeout,
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if shutil.which("lscpu"):
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True)
        if cpu.returncode == 0:
            (args.output / "lscpu.txt").write_text(cpu.stdout, encoding="utf-8")
    if args.build_info is not None:
        shutil.copyfile(args.build_info, args.output / "compiler.txt")


def benchmark(args):
    args.output.mkdir(parents=True, exist_ok=False)
    instances = args.output / "instances"
    solutions = args.output / "solutions"
    instances.mkdir()
    solutions.mkdir()
    write_metadata(args)

    fields = ("instance", "stops", "constraints", "profile", "seed", "input_sha256")
    with ((args.output / "runs.csv").open("w", newline="", encoding="utf-8") as runs,
          (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as summaries):
        raw = csv.writer(runs)
        summary = csv.writer(summaries)
        raw.writerow((*fields, "repetition", "search_seconds", "wall_seconds", "cost", "moves"))
        summary.writerow((*fields, "repetitions", "mean_search_seconds", "sample_sd_search_seconds", "cost", "moves"))
        for n in args.sizes:
            for seed in args.seeds:
                for profile in args.profiles:
                    name = f"n{n}-{profile}-seed{seed}"
                    instance = generate_instance(n, profile, seed)
                    path = instances / f"{name}.txt"
                    instance.write(path)
                    info = (name, n, len(instance.precedence), profile, seed, file_sha256(path))
                    expected = None
                    samples = []
                    for iteration in range(1 - args.warmups, args.repeats + 1):
                        solution, elapsed, wall = run_solver(args.binary, path, args.timeout)
                        validate_solution(instance, solution)
                        if expected is None:
                            verify_local_optimum(instance, solution.route)
                            if n <= 12 and solution != exhaustive_reference(instance):
                                raise ValueError(f"{name}: solver disagrees with exhaustive oracle")
                            expected = solution
                            (solutions / f"{name}.txt").write_text(solution.text(), encoding="utf-8")
                        elif solution != expected:
                            raise ValueError(f"{name}: solution changed between runs")
                        if iteration > 0:
                            samples.append(elapsed)
                            raw.writerow((*info, iteration, elapsed, wall, solution.cost, solution.moves))
                            runs.flush()
                    mean = statistics.mean(samples)
                    deviation = statistics.stdev(samples)
                    summary.writerow((*info, len(samples), mean, deviation, expected.cost, expected.moves))
                    summaries.flush()
                    print(f"{name}: {len(samples)} runs, {expected.moves} moves, {mean:.6f} ± {deviation:.6f} s",
                          flush=True)
    print(f"Validated results saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tests = commands.add_parser("test", help="check fixed, randomized, and invalid inputs")
    bench = commands.add_parser("benchmark", help="generate inputs, validate outputs, and measure search time")
    for command in (tests, bench):
        command.add_argument("--binary", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True, help="new directory for input and result artifacts")
    bench.add_argument("--build-info", type=Path, help="optional file containing compiler details")
    bench.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512])
    bench.add_argument("--profiles", choices=PROFILES, nargs="+", default=["loose", "tight"])
    bench.add_argument("--seeds", type=int, nargs="+", default=[42])
    bench.add_argument("--repeats", type=int, default=5)
    bench.add_argument("--warmups", type=int, default=1)
    bench.add_argument("--timeout", type=float, default=600, help="per invocation, in seconds")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if args.command == "benchmark":
        if (args.repeats < 5 or args.warmups < 0 or any(n < 2 for n in args.sizes)
                or not math.isfinite(args.timeout) or args.timeout <= 0):
            parser.error("benchmark needs at least 5 repeats, nonnegative warmups, sizes >= 2, and a positive timeout")
        if any(len(values) != len(set(values)) for values in (args.sizes, args.profiles, args.seeds)):
            parser.error("sizes, profiles, and seeds must each contain distinct values")
    try:
        if args.command == "test":
            test(args)
        else:
            benchmark(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"harness: {error}\n")


if __name__ == "__main__":
    main()
