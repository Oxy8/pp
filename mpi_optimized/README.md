# Optimized MPI candidate evaluation

The baseline evaluates each insertion using two Manhattan distances and a move delta, all in signed 128-bit arithmetic. This version computes a coordinate bounding box once per rank. When its Manhattan diameter fits within one sixth of the maximum signed 64-bit integer, every coordinate difference, edge cost and intermediate sum for a three-edge exchange fits in signed 64 bits. The candidate loop then uses that narrower type. Larger coordinate spans use the original wide arithmetic. Total route cost still accumulates in 128 bits.

The experiment isolates this arithmetic change. Both implementations enumerate the same feasible candidates, break ties in the same order, partition starts cyclically and communicate the same records. The hypothesis is that native-width operations reduce candidate evaluation time. At high rank counts, waiting for other ranks may limit the effect on elapsed time. Compare each implementation at the same placement using the [experiment guide](../experiments/README.md).

Build with `make -C mpi_optimized`. The diagnostic build uses `make -C mpi_optimized profile`.
