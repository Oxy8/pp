# First MPI implementation

This is the baseline to preserve when developing the optimized version. It gives each rank a cyclic subset of block start positions. Ranks evaluate their candidate moves locally. Every round gathers the local winners to rank zero, then broadcasts the selected move to every rank. The solver uses the shared input/output specification and builds independently of the sequential code.

Use a C++17 MPI compiler wrapper. From the repository root, with the appropriate MPI environment active:

```sh
make -C mpi_baseline MPI_CXX=mpicxx
mpiexec -n 4 mpi_baseline/build/sop_mpi path/to/instance.txt
```

On the local development machine, `source .mpi/bin/activate` enables the workspace's MPICH 5.0.2 installation if present. To recreate it on Linux x86-64, install [the MPICH wheel](https://pypi.org/project/mpich/5.0.2/) into a local environment:

```sh
python3 -m venv --without-pip .mpi
uv pip install --python .mpi/bin/python --only-binary :all: mpich==5.0.2
source .mpi/bin/activate
```

Use PCAD's Open MPI on Hype and build on a compute node. The `pmix_v4` launcher passed single-node and four-node smoke tests there. See the [diagnostic runner](../experiments/README.md) to submit jobs with controlled rank placement. The solver's standard output contains the result. Its `search_seconds` line is on standard error, which can also contain MPI runtime warnings.
