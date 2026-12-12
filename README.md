# Precedence-constrained route improvement

The solvers find a deterministic local optimum by relocating blocks of one to three stops. The input supplies the starting route, so all implementations search from the same state. The [MPI prompt](mpi-route-search-prompt.md) defines the input, output, and tie-breaking rules.

| Directory | Contents |
| --- | --- |
| [sequential](sequential/README.md) | Sequential reference, correctness tests, and its original Slurm benchmark |
| [mpi_baseline](mpi_baseline/README.md) | First MPI implementation and independent build |
| [mpi_optimized](mpi_optimized/README.md) | MPI candidate search with guarded 64-bit arithmetic |
| [mpi_hybrid](mpi_hybrid/README.md) | MPI ranks with OpenMP teams and guarded 64-bit arithmetic |
| [experiments](experiments/README.md) | Hype configuration matrix and reporting for the sequential, MPI and hybrid solvers |

Build the solvers independently with `make -C sequential` and `make -C mpi_baseline`. Run `make test` for the sequential checks. Each solver writes its executable and compiler details to its own build directory.

From the repository root on PCAD, submit one job for the sequential reference, pure MPI implementations and hybrid solver.

```sh
sbatch experiments/hybrid-suite.sbatch
```

The [experiment guide](experiments/README.md) describes the matrix, the measurements and how to retrieve the results.
