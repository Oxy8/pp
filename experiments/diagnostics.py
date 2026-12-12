"""Submit and report matched sequential and MPI placement tests on Hype."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import socket
import statistics
import subprocess

from sequential.scripts.harness import (
    Instance, PROFILES, Solution, generate_instance, validate_solution, verify_local_optimum,
)


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    nodes: int
    per_node: int
    bind: str = "cores"
    distribution: str = "block:cyclic"
    sockets: tuple = ()

    @property
    def ranks(self):
        return self.nodes * self.per_node


CASES = {
    "seq": Case(1, 1),
    "mpi-1x1": Case(1, 1),
    "mpi-1x4": Case(1, 4),
    "mpi-4x1": Case(4, 1),
    "mpi-1x20": Case(1, 20),
    "mpi-2x10": Case(2, 10),
    "mpi-2x20": Case(2, 20),
    "mpi-4x20": Case(4, 20),
    "mpi-4x40-smt": Case(4, 40, "threads"),
    "mpi-1x10-packed": Case(1, 10, distribution="block:block", sockets=(10,)),
    "mpi-1x10-spread": Case(1, 10, sockets=(5, 5)),
}
DEFAULT_CASES = ("mpi-1x20", "mpi-2x10", "mpi-4x20", "mpi-4x40-smt")
FIRST_PASS = ("mpi-4x20", "mpi-4x40-smt", "mpi-1x1", "mpi-1x20", "mpi-2x20",
              "mpi-2x10", "mpi-1x10-packed", "mpi-1x10-spread")
SOLVERS = {"seq": ("sequential", "sop_seq"), "mpi": ("mpi_baseline", "sop_mpi")}


SOLVERS["opt"] = ("mpi_optimized", "sop_mpi")
for baseline in tuple(CASES):
    if baseline.startswith("mpi-"):
        CASES[baseline.replace("mpi-", "opt-")] = CASES[baseline]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solver_hashes(solver):
    directory, executable = SOLVERS[solver]
    files = ["Makefile", f"src/{executable}.cpp"]
    if solver != "seq":
        files.append("src/profile.hpp")
    return {name: sha256(ROOT / directory / name) for name in files}


def prepare_plan(args):
    if args.size < 2 or args.repeats < 5 or args.warmups < 0:
        raise ValueError("need at least two stops, five repeats, and nonnegative warmups")
    if len(args.cases) != len(set(args.cases)):
        raise ValueError("each case can only be submitted once per plan")
    output = args.output.resolve()
    names = ("seq", *args.cases)
    if not getattr(args, "dry_run", False):
        output.mkdir(parents=True, exist_ok=False)
        generate_instance(args.size, args.profile, args.seed).write(output / "input.txt")
        write_json(output / "plan.json", {
            "size": args.size, "profile": args.profile, "seed": args.seed, "cases": names,
            "repeats": args.repeats, "warmups": args.warmups, "mpi_plugin": args.mpi_plugin,
            "input_sha256": sha256(output / "input.txt"),
            "solver_hashes": {solver: solver_hashes(solver) for solver in SOLVERS},
        })
    return output, names


def submit(args):
    output, names = prepare_plan(args)

    jobs = {}
    for name in names:
        case = CASES[name]
        threads = 2 if case.bind == "threads" else 1
        command = ["sbatch", "--parsable", "--partition=hype", "--exclusive", f"--time={args.time}",
                   f"--nodes={case.nodes}", f"--ntasks={case.ranks}", f"--ntasks-per-node={case.per_node}",
                   "--cpus-per-task=1", f"--threads-per-core={threads}",
                   f"--job-name=sop-{name}", f"--output={output / (name + '-%j.log')}"]
        if name != "seq":
            command.append(f"--dependency=afterok:{jobs['seq']}")
        command.extend(["experiments/hype.sbatch", str(output), name])
        if args.dry_run:
            print(shlex.join(command))
            jobs[name] = "SEQUENTIAL_JOB_ID"
            continue
        job = subprocess.check_output(command, cwd=ROOT, text=True).strip().split(";", 1)[0]
        jobs[name] = int(job)
        write_json(output / "jobs.json", jobs)
        print(f"{name} {job}", flush=True)


def cpu_topology():
    cpus = sorted(os.sched_getaffinity(0))
    cores = defaultdict(list)
    for cpu in cpus:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = (int((topology / "physical_package_id").read_text()), int((topology / "core_id").read_text()))
        cores[key].append(cpu)
    return cores


def placement():
    cores = cpu_topology()
    print(json.dumps({"host": socket.gethostname(), "rank": int(os.environ["SLURM_PROCID"]),
                      "cpus": sorted(os.sched_getaffinity(0)), "cores": sorted(cores)}), flush=True)


def topology():
    rows = [[package, core, cpus] for (package, core), cpus in sorted(cpu_topology().items())]
    print(json.dumps({"host": socket.gethostname(), "slurm_node": os.environ.get("SLURMD_NODENAME", socket.gethostname()),
                      "cores": rows}), flush=True)


def pin_order(case, node):
    packages = defaultdict(list)
    for package, _, siblings in node["cores"]:
        packages[package].append(siblings)
    sockets = list(packages.values())
    if case.sockets == (10,):
        cores = list(itertools.chain.from_iterable(sockets))
    else:
        cores = [core for group in itertools.zip_longest(*sockets) for core in group if core]
    cpus = [siblings[0] for siblings in cores]
    if case.bind == "threads":
        cpus.extend(siblings[1] for siblings in cores if len(siblings) > 1)
    if len(cpus) < case.per_node:
        raise ValueError(f"{node['host']} exposes too few CPUs for {case.per_node} ranks")
    return cpus[:case.per_node]


def verify_placement(rows, case):
    hosts = defaultdict(list)
    if sorted(row["rank"] for row in rows) != list(range(case.ranks)):
        raise ValueError("placement did not report every expected Slurm task exactly once")
    for row in rows:
        hosts[row["host"]].append(row)
    if len(hosts) != case.nodes or any(len(tasks) != case.per_node for tasks in hosts.values()):
        raise ValueError("node count or tasks per node disagrees with the requested placement")
    for host, tasks in hosts.items():
        if any(len(task["cores"]) != 1 for task in tasks):
            raise ValueError(f"{host}: each rank must be bound within one physical core")
        cores = Counter(tuple(task["cores"][0]) for task in tasks)
        if case.bind == "threads":
            if (any(len(task["cpus"]) != 1 for task in tasks) or
                    len({task["cpus"][0] for task in tasks}) != len(tasks) or set(cores.values()) != {2}):
                raise ValueError(f"{host}: SMT case must bind two ranks per core on distinct hardware threads")
        elif set(cores.values()) != {1}:
            raise ValueError(f"{host}: expected one rank per physical core")
        sockets = Counter(package for package, _ in cores)
        if case.sockets and tuple(sorted(sockets.values())) != case.sockets:
            raise ValueError(f"{host}: placement spans sockets as {dict(sockets)}, expected {case.sockets}")


def launch(case, plugin, program, nodes=None, case_dir=None):
    step = ["srun", f"--mpi={plugin}", "--kill-on-bad-exit=1", f"--nodes={case.nodes}",
            f"--ntasks={case.ranks}", f"--ntasks-per-node={case.per_node}"]
    if nodes is None:
        return [*step, "--cpus-per-task=1", f"--distribution={case.distribution}", f"--cpu-bind={case.bind}", *program]
    hosts = ",".join(node["slurm_node"] for node in nodes)
    return [*step, f"--nodelist={hosts}", "--distribution=block", "--cpu-bind=none",
            "bash", str(ROOT / "experiments" / "pin.sh"), str(case_dir), *program]


def save_run(command, stdout, stderr, env=None):
    with stdout.open("w", encoding="utf-8") as output, stderr.open("w", encoding="utf-8") as errors:
        subprocess.run(command, cwd=ROOT, stdout=output, stderr=errors, check=True, env=env)


def read_search_time(path):
    # The MPI runtime can also print transport warnings to this file.
    values = [line.split()[1:] for line in path.read_text().splitlines() if line.startswith("search_seconds ")]
    if len(values) != 1 or len(values[0]) != 1:
        raise ValueError(f"expected one search_seconds value in {path}")
    seconds = float(values[0][0])
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"invalid search_seconds in {path}")
    return seconds


def validate_reference(input_path, text):
    data = iter(map(int, input_path.read_text().split()))
    n, m = next(data), next(data)
    points = tuple((next(data), next(data)) for _ in range(n))
    precedence = tuple((next(data), next(data)) for _ in range(m))
    instance = Instance(points, precedence, tuple(data))
    cost, moves, route = (line.split() for line in text.splitlines())
    if (cost[0], moves[0], route[0]) != ("cost", "moves", "route"):
        raise ValueError("invalid solution output from the sequential reference")
    solution = Solution(int(cost[1]), int(moves[1]), tuple(map(int, route[1:])))
    validate_solution(instance, solution)
    verify_local_optimum(instance, solution.route)


def run(args, topology_rows=None):
    output = args.output.resolve()
    plan = json.loads((output / "plan.json").read_text())
    name = args.case
    case = CASES[name]
    input_path = output / "input.txt"
    if name not in plan["cases"] or sha256(input_path) != plan["input_sha256"]:
        raise ValueError("case or input differs from the saved plan")
    sequential = name == "seq"
    solver = name.split("-")[0]
    project, executable = SOLVERS[solver]
    if solver_hashes(solver) != plan["solver_hashes"][solver]:
        raise ValueError(f"{project} source or Makefile changed since submission")
    case_dir = output / name
    case_dir.mkdir(exist_ok=False)
    build = case_dir / "build"
    subprocess.run(["make", "-C", project, f"BUILD_DIR={build}"], cwd=ROOT, check=True)
    if solver_hashes(solver) != plan["solver_hashes"][solver]:
        raise ValueError(f"{project} source or Makefile changed during the build")
    binary = build / executable
    nodes = None if topology_rows is None else topology_rows[:case.nodes]
    if nodes is not None:
        if len(nodes) != case.nodes:
            raise ValueError(f"allocation has too few nodes for {name}")
        for node in nodes:
            cpus = pin_order(case, node)
            (case_dir / f"{node['host']}.cpus").write_text(" ".join(map(str, cpus)) + "\n")
    plugin = "none" if sequential else plan["mpi_plugin"]
    command = launch(case, plugin, [str(binary), str(input_path)], nodes, case_dir)
    write_json(case_dir / "environment.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "nodes": case.nodes, "ranks": case.ranks, "ranks_per_node": case.per_node,
        "binding": case.bind, "distribution": case.distribution, "command": command,
        "binary_sha256": sha256(binary), "input_sha256": plan["input_sha256"],
        "slurm_version": subprocess.check_output(["srun", "--version"], text=True).strip(),
    })
    placement_file = case_dir / "placement.jsonl"
    save_run(launch(case, "none", ["python3", "-m", "experiments.diagnostics", "placement"], nodes, case_dir),
             placement_file, case_dir / "placement.stderr")
    verify_placement([json.loads(line) for line in placement_file.read_text().splitlines()], case)

    solution_file = output / "seq" / "solution.txt"
    expected = None if sequential else solution_file.read_bytes()
    samples = []
    with (case_dir / "times.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("phase", "run", "search_seconds"))
        for phase, count in (("warmup", plan["warmups"]), ("measured", plan["repeats"])):
            for index in range(1, count + 1):
                stdout = case_dir / f"{phase}-{index}.out"
                stderr = case_dir / f"{phase}-{index}.stderr"
                save_run(command, stdout, stderr)
                seconds = read_search_time(stderr)
                result = stdout.read_bytes()
                if expected is None:
                    validate_reference(input_path, result.decode())
                    expected = result
                elif result != expected:
                    raise ValueError(f"{stdout} differs from the sequential result")
                writer.writerow((phase, index, seconds))
                stream.flush()
                if phase == "measured":
                    samples.append(seconds)
                print(f"{name} {phase} {index}: {seconds:.6f} s", flush=True)
    if sequential:
        solution_file.write_bytes(expected)
    write_json(case_dir / "summary.json", {
        "samples": len(samples), "mean_seconds": statistics.mean(samples),
        "sample_sd_seconds": statistics.stdev(samples), "min_seconds": min(samples), "max_seconds": max(samples),
    })
    if nodes is not None and not sequential:
        subprocess.run(["make", "-C", project, f"BUILD_DIR={build}", "profile"], cwd=ROOT, check=True)
        profiled = launch(case, plugin, [str(build / "sop_mpi_profile"), str(input_path)], nodes, case_dir)
        save_run(profiled, case_dir / "profile.out", case_dir / "profile.stderr",
                 env={**os.environ, "SOP_PROFILE_CSV": str(case_dir / "rank-phases.csv")})
        if (case_dir / "profile.out").read_bytes() != expected:
            raise ValueError(f"{name} profiled output differs from the sequential reference")
        summarize_profile(case_dir, case.ranks, expected)
        if case.ranks in (80, 160):
            counter = launch(case, plugin, ["bash", str(ROOT / "experiments" / "counters.sh"),
                             str(case_dir), str(binary), str(input_path)], nodes, case_dir)
            save_run(counter, case_dir / "counters.out", case_dir / "counters.stderr")
            if (case_dir / "counters.out").read_bytes() != expected:
                raise ValueError(f"{name} hardware-counter run differs from the sequential reference")


def summarize_profile(directory, ranks, expected):
    with (directory / "rank-phases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(row["rank"]) for row in rows) != list(range(ranks)):
        raise ValueError("incomplete rank profile")
    metrics = dict(line.split() for line in (directory / "profile.stderr").read_text().splitlines()
                   if line.startswith("profile_"))
    rounds = int(metrics["profile_rounds"])
    if rounds != int(expected.splitlines()[1].split()[1]) + 1:
        raise ValueError("round count differs from reference")
    means = {k: statistics.mean(float(row[k]) for row in rows) for k in rows[0] if k != "rank"}
    elapsed = read_search_time(directory / "profile.stderr")
    write_json(directory / "phases.json", {
        **means, "rounds": rounds, "elapsed_s": elapsed,
        "collective_residence_pct": 100 * (means["gather_s"] + means["bcast_s"]) / elapsed,
        "search_imbalance": float(metrics["profile_sum_round_max_search_s"]) / means["search_s"]
                            if means["search_s"] else None,
        "candidate_imbalance": float(metrics["profile_sum_round_max_candidates"]) / means["candidates"]
                               if means["candidates"] else None,
        "control_pair_us": 1e6 * float(metrics["profile_control_pair_s"]),
    })


def batch(args):
    output, names = prepare_plan(args)
    write_json(output / "jobs.json", dict.fromkeys(names, os.environ["SLURM_JOB_ID"]))
    count = int(os.environ["SLURM_JOB_NUM_NODES"])
    path = output / "topology.jsonl"
    save_run(["srun", "--mpi=none", f"--nodes={count}", f"--ntasks={count}", "--ntasks-per-node=1",
              "--cpu-bind=none", "python3", "-m", "experiments.diagnostics", "topology"],
             path, output / "topology.stderr")
    nodes = sorted((json.loads(line) for line in path.read_text().splitlines()), key=lambda n: n["slurm_node"])
    if len({node["host"] for node in nodes}) != count:
        raise ValueError("incomplete topology")
    failures = {}
    phases = []
    for name in names:
        try:
            run(argparse.Namespace(output=output, case=name), nodes)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            failures[name] = str(error)
            write_json(output / "failures.json", failures)
            print(f"{name} failed: {error}", flush=True)
            if name == "seq":
                raise
        phase_file = output / name / "phases.json"
        if phase_file.exists():
            phases.append({"case": name, **json.loads(phase_file.read_text())})
            with (output / "phases.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=phases[0])
                writer.writeheader()
                writer.writerows(phases)
        with (output / "report.txt").open("w") as stream, redirect_stdout(stream):
            report(output)
    print((output / "report.txt").read_text())
    if failures:
        raise ValueError(f"failed cases: {', '.join(failures)}")


def report(output):
    plan = json.loads((output / "plan.json").read_text())
    jobs_file = output / "jobs.json"
    jobs = json.loads(jobs_file.read_text()) if jobs_file.is_file() else {}
    summaries = {}
    for name in plan["cases"]:
        path = output / name / "summary.json"
        if path.is_file():
            summaries[name] = json.loads(path.read_text())
    reference = summaries.get("seq", {}).get("mean_seconds")
    print(f"{'case':<17} {'job':>9}  {'runs':>4}  {'mean (s)':>11}  {'stdev (s)':>11}  {'speedup':>8}")
    for name in plan["cases"]:
        job = str(jobs.get(name, "-"))
        if name not in summaries:
            print(f"{name:<17} {job:>9}  no completed summary")
            continue
        sample = summaries[name]
        mean = sample["mean_seconds"]
        speedup = f"{reference / mean:.2f}x" if reference is not None else "-"
        print(f"{name:<17} {job:>9}  {sample['samples']:>4}  {mean:>11.6f}  "
              f"{sample['sample_sd_seconds']:>11.6f}  {speedup:>8}")


    for name, sample in summaries.items():
        other = name.replace("opt-", "mpi-", 1)
        if name.startswith("opt-") and other in summaries:
            ratio = summaries[other]["mean_seconds"] / sample["mean_seconds"]
            print(f"{name} baseline / optimized time {ratio:.3f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    submission = commands.add_parser("submit", help="generate one input and schedule a set of configurations")
    submission.add_argument("--output", type=Path, required=True, help="fresh result directory")
    submission.add_argument("--cases", nargs="+", choices=list(CASES)[1:], default=DEFAULT_CASES)
    submission.add_argument("--size", type=int, default=1536)
    submission.add_argument("--profile", choices=PROFILES, default="loose")
    submission.add_argument("--seed", type=int, default=42)
    submission.add_argument("--repeats", type=int, default=5)
    submission.add_argument("--warmups", type=int, default=1)
    submission.add_argument("--time", default="00:30:00", help="wall time limit per Slurm job")
    submission.add_argument("--mpi-plugin", default="pmix_v4")
    submission.add_argument("--dry-run", action="store_true", help="print commands only")
    single = commands.add_parser("batch", help="run the comparison within one allocation")
    single.add_argument("--output", type=Path, required=True)
    pairs = []
    for idx, case in enumerate(FIRST_PASS):
        pair = [case, case.replace("mpi-", "opt-")]
        pairs.extend(reversed(pair) if idx % 2 else pair)
    single.add_argument("--cases", nargs="+", choices=list(CASES)[1:], default=pairs)
    single.add_argument("--size", type=int, default=1536)
    single.add_argument("--profile", choices=PROFILES, default="loose")
    single.add_argument("--seed", type=int, default=42)
    single.add_argument("--repeats", type=int, default=5)
    single.add_argument("--warmups", type=int, default=1)
    single.add_argument("--mpi-plugin", default="pmix_v4")
    commands.add_parser("topology")
    execution = commands.add_parser("run", help="execute a configuration inside its Slurm allocation")
    execution.add_argument("output", type=Path)
    execution.add_argument("case", choices=CASES)
    summary = commands.add_parser("report", help="show completed configurations and sequential speedup")
    summary.add_argument("output", type=Path)
    commands.add_parser("placement", help="print the calling Slurm task's CPU affinity")
    args = parser.parse_args()
    try:
        if args.command == "submit":
            submit(args)
        elif args.command == "batch":
            batch(args)
        elif args.command == "topology":
            topology()
        elif args.command == "run":
            run(args)
        elif args.command == "report":
            report(args.output)
        else:
            placement()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"diagnostics: {error}\n")


if __name__ == "__main__":
    main()
