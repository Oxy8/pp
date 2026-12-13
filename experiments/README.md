# Hype MPI and OpenMP comparison

From the repository root, submit the full suite in one allocation. Four exclusive Hype nodes are reserved for up to ten hours. The job exits when the matrix finishes.

```sh
job=$(sbatch --parsable experiments/hybrid-suite.sbatch)
echo "$job"
squeue -j "$job"
```

| Workers across four nodes | MPI ranks × threads per rank | Comparison |
| --- | --- | --- |
| 80 on physical cores | 80 × 1, 8 × 10, 4 × 20 | Pure MPI, one team per socket, one team per node |
| 160 on both SMT lanes | 160 × 1, 8 × 20, 4 × 40 | Same placements with hardware multithreading |
| Fixed hybrid placement | Static vs. dynamic scheduling with chunk size one for dynamic | Local work balance and scheduling overhead |

The first two workloads have 1,536 stops with loose and tight precedence constraints; seed 42 gives both the same coordinates and starting route. Both include the full four-node placement and schedule matrix. The loose workload also includes the original pure-MPI scaling and arithmetic comparisons, one-node controls with 20 MPI ranks, two teams of ten, and one OpenMP team of twenty, 10-rank socket affinity and a fixed four ranks on one vs. four nodes. A final 2,304-stop loose workload repeats the main comparisons with more candidate work per round. Each workload starts with one independently validated sequential reference. Each case gets one warmup, five measured runs and byte-for-byte checks of cost, move count and route. MPI cases also get separate phase profiles. The 80- and 160-worker cases attempt node-wide hardware counters.

The runner discovers CPU IDs on each host. Each hybrid team gets explicit OpenMP places inside its rank's mask. For socket-local teams all places belong to one socket. A separate run through the MPI/OpenMP binary checks every thread's actual affinity before timing. The node-wide configuration allows the team to span sockets and initializes its rank's route data on the primary thread. The comparison includes this natural memory placement; it does not measure remote memory access directly.

### Progress and time limit

```sh
tail -f "sop-hybrid-$job.log"
cat "results/hybrid-$job/status.json"
cat "results/hybrid-$job/comparison.csv"
```

Every validated sample is atomically checkpointed to its case's `times.csv`. The supervisor refreshes `comparison.csv` about every 30 seconds and at shutdown. It includes partial sample counts and medians, and reports speedups for completed comparisons. Each workload also has a `phases.csv`. The hybrid column `within_rank_thread_candidate_imbalance` compares the busiest thread each round with the average thread in its rank, weighted by candidate counts. A value of 1 means equal counts. Compare scheduling policies on elapsed time as well as balance.

Slurm is asked for an advance warning five minutes before the limit. The supervisor also checks the end time. On warning it stops launching steps and gives the active step up to three minutes to finish, leaving time for cleanup. An unfinished repetition is excluded. The final `status.json` distinguishes a completed suite, a stop at the time budget and failures. To collect partial results, copy the entire `results/hybrid-<jobid>/` directory. A fresh submission writes a new job directory.

## Earlier pure-MPI comparison

Submit from the repository root on the login node.

```sh
job=$(sbatch --parsable experiments/first-pass.sbatch)
echo "$job"
```

The job requests four exclusive nodes for up to two hours and runs its steps consecutively. The sequential reference runs first. Both MPI implementations then run the following placements, starting with 80 and 160 ranks. Paired cases reuse the same hosts and alternate which implementation goes first across configurations.

| Nodes × ranks per node | What it tests |
| --- | --- |
| 4 × 20 and 4 × 40 | All 80 physical cores, then both hardware threads on each core |
| 1 × 1 | MPI overhead and arithmetic change on one core |
| 1 × 20, 2 × 20, 4 × 20 | Strong scaling with physical cores |
| 1 × 20 and 2 × 10 | Effect of changing node count with a fixed 20 ranks; memory and cache resources change too |
| 1 × 10 packed and spread | Ten cores on one socket versus five on each socket |

All cases use the same 1,536-stop loose instance with seed 42. Each gets one warmup and five measured solves. A separate MPI profile records one diagnostic solve per placement. Linux affinity masks are assigned from the node topology and verified in a separate step using the same launcher. Each measured and profiled result must exactly match the independently validated sequential result.

## Read the results

```sh
squeue -j "$job"
tail -f "sop-compare-$job.log"
# After the job
cat "results/diagnostics-$job/report.txt"
cat "results/diagnostics-$job/phases.csv"
```

The report gives mean search time, sample standard deviation, speedup over sequential and the paired baseline/optimized ratio. Solver timings exclude process launch. The MPI timer includes initial input distribution. Per-case directories keep raw timing samples, outputs, stderr, compiler information and placement. A failed MPI case is recorded in `failures.json` and the job continues with subsequent cases.

## Diagnose the limit

1. Compare the two implementations at fixed placement. Inspect mean per-rank `search_s` and total elapsed time. A decrease confined to search points to another phase limiting the benefit.
2. Compare 80 with 160 ranks. Both use the same 80 physical cores. Compare search duration, per-rank candidate counts and collective residence. SMT siblings share core execution resources.
3. Examine `search_imbalance` and `candidate_imbalance`. These divide the sum of the slowest rank's value each round by the average rank's total. Values above one indicate uneven duration or work. Similar candidate counts with uneven duration warrant inspecting per-rank timings and host placement.
4. Inspect `gather_s`, `bcast_s`, and rank zero's `select_s` in `rank-phases.csv`. Each round gathers one best move per rank to the root and broadcasts three 64-bit move fields. Early arrivals may wait inside either call. Compare the observed collective residence with `rounds × control_pair_us / 1000000`, a reference using the same collectives and payload sizes with no candidate search. The difference cannot uniquely identify network latency. Inspect `prep_s` and `apply_s` for route work repeated by every rank.
5. At 80 and 160 ranks a separate launch attempts node-wide perf counters, including memory-controller reads and writes when exposed. Each node writes its own perf CSV or a status file explaining access limits. Counter windows cover the solver process lifetime, including MPI setup and teardown. Check event units and time running before comparing counts. Establish sustainable bandwidth with a matched streaming benchmark if DRAM traffic suggests saturation. Generic cache misses alone cannot establish a bandwidth bottleneck.

Use the timing samples for speedup and the separate profiles for attribution. The per-rank phase averages are seconds per rank. Summing times over all ranks counts overlapping work.

## Instance diversity

Submit `sbatch experiments/diversity.sbatch` from the checkout root. This separate ten-hour job tests 36 synthetic inputs. It crosses 192, 384, 768 and 1,536 stops with one, three or six forward precedence edges per interior stop (capped by available successors) and seeds 17, 73 and 119. At each size and seed the three densities share the same coordinates and feasible starting route. Density can reduce search work. Use measured search time, moves, and the profile's candidate counts to characterize difficulty.

Each instance runs sequential, baseline MPI (80 ranks), optimized MPI (80 ranks), and hybrid (8 ranks × 10 threads, static). All parallel runs use four nodes and 80 physical cores. Five timed solves per case give 720 planned measurements plus warmups and profiling. Results use the same validated checkpoints and time-limit handling as the hybrid suite. Under `results/diversity-<jobid>/`, `instances.json` lists every intended input, `comparison.csv` records completion, mean, sample SD and accepted moves, and each instance directory retains its generated input and raw measurements. Report within-instance ratios before aggregating across seeds.
