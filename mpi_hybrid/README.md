# MPI + OpenMP route search

This version starts from the guarded-arithmetic MPI solver. Ranks own cyclic subsets of block starts, and an OpenMP team evaluates its rank's starts using the runtime schedule. All threads read one copy of the route, positions and edge costs. The OpenMP reduction gives each thread a private winning move and applies the same deterministic ordering as rank zero. Rank preparation and route updates run once per rank each round. The initializing thread performs the gather and broadcast with MPI_THREAD_FUNNELED support.

```sh
make -C mpi_hybrid
OMP_NUM_THREADS=2 OMP_SCHEDULE=static mpiexec -n 2 mpi_hybrid/build/sop_mpi input.txt
python3 -m unittest experiments.test_hybrid
```

Use a C++17 MPI wrapper with OpenMP support. The [experiment guide](../experiments/README.md) describes the Hype placements, scheduling comparisons, timing profiles and time-limit checkpoints.
