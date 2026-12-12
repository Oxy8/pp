# Sequential precedence-constrained route improvement

The executable finds a deterministic local optimum under relocations of one to three consecutive stops. It follows the [assignment prompt](mpi-route-search-prompt.md). The input supplies the starting route so different implementations can search from the same state.

## Build and run

Use GNU Make, a C++17 compiler with `__int128` support (GCC or Clang on x86-64), and Python 3.10 or newer for the harness. The harness uses the Python standard library. The local verification environment was Linux x86-64 with GCC 14.2 and Python 3.13.5.

```sh
make
make test
make benchmark
```

Run a saved or hand-written instance directly with `build/sop_seq path/to/instance.txt`. In addition to the [input format](mpi-route-search-prompt.md#input), this executable requires at least two stops and signed 64-bit integers for coordinates and initial route cost. The three standard output lines start with `cost`, `moves`, and `route`; the standard error timing line starts with `search_seconds`.

The solver derives legal insertion gaps from the input precedence relations and scores candidate moves from the edges they change. The search timer includes building route positions and edge costs, evaluating moves, and producing the final route in memory. Parsing, input validation, and printing are outside that timer.

## Correctness checks

`make test` runs fixed cases, 250 seeded randomized cases, and malformed inputs. The fixed cases include a precedence-blocked improvement, a tie that changes the final route, an improvement that requires a three-stop move, and costs at the signed 64-bit limit. A Python reference independently constructs every neighbor, checks its precedence constraints, recomputes its complete cost, and applies the specified tie-break. The harness compares the route, cost, and accepted move count against that reference.

During benchmarks, the harness checks every result for valid endpoints, complete stop coverage, precedence, and reported cost. It uses a separate adjacent-block-swap check to verify local optimality once per input and checks that subsequent runs match that result. The full search trajectory is verified by the exhaustive reference for the small test cases and benchmark inputs with at most 12 stops.

## Sequential experiments

The default pilot uses 128, 256, and 512 stops with two precedence profiles. For each size and seed, both profiles use identical coordinates and the same initial route. The profiles assign up to one or six later interior stops per stop, so the generated precedence edges respect that route. Each configuration has one discarded warmup and five measured executions. To specify an output directory, use `make benchmark RESULTS=results/my-run`. The harness requires a fresh output directory to preserve earlier runs.

To choose larger cases, multiple seeds, or a different repeat count, call the harness directly.

```sh
python3 scripts/harness.py benchmark \
    --binary build/sop_seq --build-info build/compiler.txt \
    --output results/larger-pilot --sizes 256 512 1024 --seeds 42 43 --repeats 5
```

Each run directory contains:

| Artifact | Contents |
| --- | --- |
| `instances/` and `solutions/` | Exact input files and validated results for reuse |
| `runs.csv` | Every measured run, with solver search time and end-to-end wall time |
| `summary.csv` | Mean and sample standard deviation of search time for each configuration |
| `environment.json`, `compiler.txt`, `lscpu.txt` | Benchmark settings, executable hash, CPU affinity, Slurm allocation when present, compiler details, and CPU topology when available |

The assignment specifies the PCAD Hype partition. The target configuration supplied for this project is four nodes with 20 physical cores per node. The sequential baseline uses one node, one Slurm task, and one allocated CPU. From the project root on PCAD, select a compiler and Python that meet the requirements above, then submit the provided job.

```sh
sbatch scripts/benchmark.slurm
```

The script requests partition `hype`, runs the benchmark with Slurm core binding, and saves artifacts under `results/hype-<job-id>/`. Pass harness options after the script name to tune the pilot. Local results are useful for checking the harness. Use measurements from Hype for the assignment report.

## Local MPI tools

This workspace has a local MPICH 5.0.2 installation. Run `source .mpi/bin/activate` to put `mpicc`, `mpicxx`, and `mpiexec` on your `PATH`. If you need to recreate it in another checkout on Linux x86-64, use [the MPICH wheel](https://pypi.org/project/mpich/5.0.2/) with `uv`.

```sh
python3 -m venv --without-pip .mpi
uv pip install --python .mpi/bin/python --only-binary :all: mpich==5.0.2
source .mpi/bin/activate
```

The local launcher requires local sockets, so it needs approval when run from an agent sandbox that blocks them. Use the cluster's own MPI installation for Hype runs.

## MPI solver

`src/sop_mpi.cpp` builds a separate MPI executable. It needs an MPI C++ compiler wrapper compatible with C++17 and MPI-3 collectives (MPICH or Open MPI are suitable). The ordinary `make` and `make test` targets continue to build and check the sequential reference. Build the MPI target with the compiler wrapper from the MPI stack that will launch it:

```sh
source .mpi/bin/activate                 # local MPICH 5.0.2
make build/sop_mpi MPI_CXX=mpicxx
mpiexec -n 4 build/sop_mpi path/to/instance.txt
```

The search gives each rank a cyclic subset of block start positions. Ranks use the same route and precedence data, score their own feasible candidate moves with the reference solver's exact 128-bit deltas, and gather one local winner per round. Rank zero chooses by cost delta and then `(start, length, insert)`; the selected move is applied identically on all ranks. This keeps the ordered result independent of process count. Standard output matches the sequential executable; only rank zero prints the result and `search_seconds` timing.

On Hype, load the site's supported compiler and MPI modules, then set `MPI_CXX` to that stack's C++ wrapper when building. Launch through the site's configured Slurm MPI integration. For example, after substituting the supported `--mpi` plugin and module names, a one-node run using 20 physical cores is:

```sh
make build/sop_mpi MPI_CXX=mpicxx
srun --mpi=<site-supported-plugin> -N 1 --ntasks-per-node=20 --cpus-per-task=1 \
    --cpu-bind=cores build/sop_mpi path/to/instance.txt
```

A four-node run using the 80 physical cores is:

```sh
srun --partition=hype --mpi=<site-supported-plugin> -N 4 \
    --ntasks-per-node=20 --cpus-per-task=1 --cpu-bind=cores \
    build/sop_mpi path/to/instance.txt
```

If the site recommends `mpiexec` inside a Slurm allocation instead of `srun`, use its documented launcher and host integration. The exact network fabric, Slurm MPI plugin, modules, and compiler versions were not provided, so those launch details must be selected from Hype's installed configuration. Local verification used MPICH 5.0.2 with 1, 2, 4, and 8 ranks; cluster scaling and multi-node transport require Hype access.
