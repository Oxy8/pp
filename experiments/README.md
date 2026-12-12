# One-job Hype comparison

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
