# Sequential reference

Build with GNU Make and a C++17 compiler with `__int128` support, such as GCC or Clang on x86-64. Python 3.10 or newer is needed for the harness. From this directory:

```sh
make
make test
make benchmark
build/sop_seq path/to/instance.txt
```

The sequential solver implements the [route search specification](../mpi-route-search-prompt.md). It derives legal insertion gaps from the precedence relations and scores each move from the edges it changes. Search timing includes building route positions and edge costs, evaluating moves, and producing the final route in memory. Input parsing, initial route validation, and printing are outside the timer.

The test harness covers 8 fixed cases, 250 seeded randomized comparisons with an exhaustive Python reference, and 8 invalid cases. The standalone benchmark validates every route and checks repeatability. An independent adjacent-block-swap check verifies local optimality once per input, and inputs with at most 12 stops are also checked against the full reference search.

The default standalone pilot generates 128, 256, and 512 stop instances with loose and tight precedence profiles, then makes one warmup and five measured runs per input. Each run directory keeps the exact instances, verified routes, raw timings, mean and sample standard deviation, and compiler and environment details. Pass an explicit fresh directory with `make benchmark RESULTS=results/my-run`. For more options, run `python3 scripts/harness.py benchmark --help`.

PCAD blocks compilation on the login node. From the repository root, submit the standalone sequential benchmark with:

```sh
sbatch sequential/scripts/benchmark.slurm
```

It writes to `sequential/results/hype-<job-id>/`. For a sequential reference measured alongside multiple MPI configurations, use the [diagnostic runner](../experiments/README.md).
