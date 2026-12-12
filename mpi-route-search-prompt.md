# MPI precedence-constrained route improvement

Implement a **high-performance MPI program for precedence-constrained route improvement** in C or C++, without an external optimization solver. The program must support runs on one or multiple nodes and return the same result for the same input regardless of the MPI process count.

## Target environment

Hype is the Slurm partition on the PCAD cluster where the assignment requires the experiments to run. The available hardware for this project is four nodes. Each node has two Intel Xeon E5-2650 v3 processors at 2.3 GHz and 128 GB DDR4 RAM. That gives each node 20 physical cores and 40 hardware threads, for a total of 80 physical cores and 160 hardware threads across four nodes.

Support one-node and multi-node Slurm runs. The interconnect and installed compiler and MPI versions have not been supplied. Document software requirements and keep launch instructions adaptable to the available MPI stack and Slurm configuration.

For local testing in this workspace, activate the MPICH 5.0.2 installation with `source .mpi/bin/activate`. It provides `mpicc`, `mpicxx`, and `mpiexec`. The local runner needs permission to open local sockets. If the agent sandbox blocks `mpiexec`, request permission for the test command. Use Hype's MPI environment for cluster runs.

## Sequential reference

Base the MPI implementation on [the existing sequential solver](sequential/src/sop_seq.cpp). Read that source and use `make -C sequential` to build `sequential/build/sop_seq`. Treat it as the behavioral reference. Given the same input, the MPI program must produce exactly the same cost, accepted move count, and ordered route, including on instances where tie-breaking affects the answer. Choose the parallel strategy and internal data structures yourself.

Add the MPI implementation as a separate executable and Makefile target. Preserve the sequential source, build and test targets, and benchmark harness so the reference remains available for comparison.

## Input

Read a whitespace-separated text file with the following fields in order.

1. `n m`, the number of stops and the number of precedence constraints.
2. `n` pairs of integer coordinates `x y`, in stop ID order from `0` to `n-1`.
3. `m` pairs `a b`, each requiring stop `a` to appear before stop `b`.
4. A feasible initial route containing every stop ID exactly once.

Stop `0` is the fixed start and stop `n-1` is the fixed end. There must be at least two stops. Coordinates and the initial route cost must fit in signed 64-bit integers. Route cost is the exact sum of Manhattan distances between consecutive stops.

## Required behavior

A candidate move removes a contiguous block of one, two, or three interior stops and reinserts it elsewhere, preserving their order. A move is feasible if the resulting route respects every precedence constraint and retains both endpoints.

In each round, apply the feasible move that produces the lowest route cost, provided it strictly improves the current cost. Break ties by choosing the lexicographically smallest tuple `(start, length, insert)`. `start` is the zero-based position of the block in the current route, `length` is the number of stops in the block, and `insert` is the zero-based position **before which** the block is inserted in the route **after removal**.

Stop when no feasible move strictly improves the route. The result must be locally optimal under this move set.

## Output and timing

Accept the instance file path as the sole positional argument, as `sequential/build/sop_seq` does. Print exactly three lines to standard output once per run, in the sequential program's format.

```text
cost <integer>
moves <integer>
route <stop IDs separated by single spaces>
```

Print one `search_seconds <seconds>` line to standard error. Include MPI data distribution, search-specific preprocessing, and the work needed to produce the final route. Exclude input parsing, input validation, and output printing.

## Validation and deliverables

Run `make test` to verify the sequential reference. Consult the [harness](sequential/scripts/harness.py) and [benchmark instructions](sequential/README.md) for fixed cases and reproducible inputs. Compare the MPI program's standard output against `sequential/build/sop_seq` on the same inputs with one rank and several multi-rank configurations. Include a case where ties affect the route and a case with active precedence constraints. Compare timing separately.

Provide the MPI source, the Makefile target, and build and run commands. Report the process counts and configurations you verified, with any configurations that require access to Hype identified separately. The objective is to minimize runtime while preserving the exact behavior above.
