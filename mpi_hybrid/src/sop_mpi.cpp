#include <mpi.h>
#include <omp.h>
#include <sched.h>
#include <cstdlib>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifdef SOP_PROFILE
#include "profile.hpp"
#define PROFILE(expr) do { expr; } while (false)
#else
#define PROFILE(expr) do {} while (false)
#endif

namespace {

using Cost = std::int64_t;
using WideCost = __int128;
using Index = std::size_t;

struct Point { Cost x, y; };
struct Instance {
    std::vector<Point> points;
    std::vector<std::vector<Index>> predecessors, successors;
    std::vector<Index> route;
};
struct Move {
    Index start = 0, length = 0, insert = 0;
    WideCost delta = 0;
};
struct Result { Cost cost; Index moves; };

Cost read_integer(std::istream& input, const char* field) {
    std::string token;
    if (!(input >> token)) throw std::runtime_error(std::string("missing ") + field);
    const char* first = token.data();
    const char* last = first + token.size();
    if (*first == '+' && first + 1 != last && first[1] >= '0' && first[1] <= '9') ++first;
    Cost value;
    auto parsed = std::from_chars(first, last, value);
    if (parsed.ec != std::errc{} || parsed.ptr != last)
        throw std::runtime_error(std::string("invalid integer for ") + field);
    return value;
}

Index read_stop(std::istream& input, Index count) {
    Cost value = read_integer(input, "stop ID");
    if (value < 0 || static_cast<std::uint64_t>(value) >= count)
        throw std::runtime_error("stop ID is out of range");
    return static_cast<Index>(value);
}

Instance read_instance(std::istream& input) {
    Cost stop_count = read_integer(input, "stop count");
    Cost constraint_count = read_integer(input, "constraint count");
    if (stop_count < 2 || constraint_count < 0 || stop_count > INT32_MAX / 2 ||
        constraint_count > INT32_MAX / 2)
        throw std::runtime_error("expected at least two stops and MPI-sized input counts");
    Index n = static_cast<Index>(stop_count);
    Instance in;
    in.points.reserve(n);
    for (Index i = 0; i < n; ++i)
        in.points.push_back({read_integer(input, "x coordinate"), read_integer(input, "y coordinate")});
    in.predecessors.resize(n);
    in.successors.resize(n);
    for (Cost i = 0; i < constraint_count; ++i) {
        Index a = read_stop(input, n), b = read_stop(input, n);
        in.successors[a].push_back(b);
        in.predecessors[b].push_back(a);
    }
    std::vector<Index> position(n, n);
    in.route.reserve(n);
    for (Index i = 0; i < n; ++i) {
        Index stop = read_stop(input, n);
        if (position[stop] != n) throw std::runtime_error("initial route repeats a stop");
        position[stop] = i;
        in.route.push_back(stop);
    }
    if (in.route.front() != 0 || in.route.back() != n - 1)
        throw std::runtime_error("initial route has incorrect endpoints");
    for (Index a = 0; a < n; ++a)
        for (Index b : in.successors[a])
            if (position[a] >= position[b]) throw std::runtime_error("initial route violates a precedence constraint");
    std::string extra;
    if (input >> extra) throw std::runtime_error("unexpected data after initial route");
    return in;
}

template<class Number = WideCost>
Number distance(const Point& a, const Point& b) {
    Number dx = static_cast<Number>(a.x) - b.x;
    Number dy = static_cast<Number>(a.y) - b.y;
    return (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
}

bool better(const Move& a, const Move& b) {
    if (a.delta != b.delta) return a.delta < b.delta;
    if (a.delta >= 0) return false;
    return std::tie(a.start, a.length, a.insert) < std::tie(b.start, b.length, b.insert);
}

#pragma omp declare reduction(best_candidate : Move : omp_out = better(omp_in, omp_out) ? omp_in : omp_out) initializer(omp_priv = Move{})

template<class Number>
Move best_move(const Instance& in, const std::vector<Index>& position,
               const std::vector<WideCost>& edges, int rank, int ranks) {
    const auto& route = in.route;
    Move best;
    // Static cyclic ownership across ranks. OpenMP schedules the starts within each rank.
#ifdef SOP_PROFILE
    std::uint64_t count = 0, busiest = 0;
    #pragma omp parallel reduction(best_candidate:best) reduction(+:count) reduction(max:busiest)
#else
    #pragma omp parallel reduction(best_candidate:best)
#endif
    {
        #pragma omp for schedule(runtime) nowait
        for (Index start = 1 + static_cast<Index>(rank); start < route.size() - 1;
             start += static_cast<Index>(ranks)) {
            const Point& first = in.points[route[start]];
            for (Index length = 1; length <= 3 && length < route.size() - start; ++length) {
                const Index end = start + length;
                Index earliest = 1, latest = route.size() - length - 1;
                for (Index at = start; at < end; ++at) {
                    for (Index stop : in.predecessors[route[at]]) {
                        Index other = position[stop];
                        if (other < start || other >= end) {
                            Index shortened = other < start ? other : other - length;
                            earliest = std::max(earliest, shortened + 1);
                        }
                    }
                    for (Index stop : in.successors[route[at]]) {
                        Index other = position[stop];
                        if (other < start || other >= end) {
                            Index shortened = other < start ? other : other - length;
                            latest = std::min(latest, shortened);
                        }
                    }
                }
                const Point& last = in.points[route[end - 1]];
                Number removal = distance<Number>(in.points[route[start - 1]], in.points[route[end]])
                                 - static_cast<Number>(edges[start - 1]) - static_cast<Number>(edges[end - 1]);
                // The unchanged gap (start) is always in the feasible interval.
                PROFILE(count += latest - earliest);
                for (Index insert = earliest; insert <= latest; ++insert) {
                    if (insert == start) continue;
                    Index gap_after = insert < start ? insert : insert + length;
                    Number delta = removal + distance<Number>(in.points[route[gap_after - 1]], first)
                                   + distance<Number>(last, in.points[route[gap_after]]) - static_cast<Number>(edges[gap_after - 1]);
                    if (delta < best.delta || (delta == best.delta && delta < 0 &&
                        std::tie(start, length, insert) < std::tie(best.start, best.length, best.insert)))
                        best = {start, length, insert, delta};
                }
            }
        }
        PROFILE(busiest = count);
    }
    PROFILE(probe.sum_busiest_worker += busiest);
    PROFILE(probe.candidates = count);
    return best;
}

Result solve(Instance& in, int rank, int ranks, double& elapsed) {
    auto& route = in.route;
    std::vector<Index> position(route.size());
    std::vector<WideCost> edges(route.size() - 1);
    // The bounding box bounds every Manhattan distance. A move adds and
    // subtracts three edges each. Compute spans in wide arithmetic first.
    Point low = in.points.front(), high = low;
    for (const Point& point : in.points) {
        low.x = std::min(low.x, point.x);
        low.y = std::min(low.y, point.y);
        high.x = std::max(high.x, point.x);
        high.y = std::max(high.y, point.y);
    }
    const bool narrow = distance(high, low) <= std::numeric_limits<Cost>::max() / 6;
    Index moves = 0;
    for (;;) {
        PROFILE(probe.begin_round());
        WideCost cost = 0;
        for (Index i = 0; i < route.size(); ++i) {
            position[route[i]] = i;
            if (i + 1 < route.size()) {
                edges[i] = distance(in.points[route[i]], in.points[route[i + 1]]);
                cost += edges[i];
            }
        }
        if (cost > std::numeric_limits<Cost>::max()) throw std::runtime_error("route cost exceeds signed 64-bit range");

        PROFILE(probe.split(Prep));
        Move local = narrow ? best_move<Cost>(in, position, edges, rank, ranks)
                            : best_move<WideCost>(in, position, edges, rank, ranks);
        PROFILE(probe.split(Search));
        std::vector<Move> candidates;
        if (rank == 0) candidates.resize(static_cast<Index>(ranks));
        MPI_Gather(&local, static_cast<int>(sizeof(Move)), MPI_BYTE,
                   rank == 0 ? candidates.data() : nullptr, static_cast<int>(sizeof(Move)), MPI_BYTE,
                   0, MPI_COMM_WORLD);
        PROFILE(probe.split(Gather));
        Move winner;
        if (rank == 0) {
            for (const Move& candidate : candidates) if (better(candidate, winner)) winner = candidate;
        }
        std::int64_t fields[3] = {0, 0, 0};
        if (rank == 0 && winner.delta < 0) {
            fields[0] = static_cast<std::int64_t>(winner.start);
            fields[1] = static_cast<std::int64_t>(winner.length);
            fields[2] = static_cast<std::int64_t>(winner.insert);
        }
        PROFILE(probe.split(Select));
        MPI_Bcast(fields, 3, MPI_INT64_T, 0, MPI_COMM_WORLD);
        PROFILE(probe.split(Broadcast));
        if (fields[0] == 0) {
            elapsed = MPI_Wtime();
            return {static_cast<Cost>(cost), moves};
        }
        Index start = static_cast<Index>(fields[0]), length = static_cast<Index>(fields[1]);
        Index insert = static_cast<Index>(fields[2]);
        if (insert < start)
            std::rotate(route.begin() + insert, route.begin() + start, route.begin() + start + length);
        else
            std::rotate(route.begin() + start, route.begin() + start + length, route.begin() + insert + length);
        ++moves;
        PROFILE(probe.split(Apply));
    }
}

} // namespace

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        std::cerr << "MPI_THREAD_FUNNELED unavailable\n";
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    // Use the actual MPI/OpenMP runtime team for the untimed placement check.
    if (argc == 3 && std::string(argv[1]) == "--placement") {
        std::ofstream file(std::string(argv[2]) + "/team-" + std::to_string(rank) + ".csv");
        file << "thread,cpu,allowed_cpus\n";
        #pragma omp parallel
        {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            int allowed = sched_getaffinity(0, sizeof(mask), &mask) == 0 ? CPU_COUNT(&mask) : -1;
            #pragma omp critical
            file << omp_get_thread_num() << ',' << sched_getcpu() << ',' << allowed << '\n';
        }
        file.close();
        if (!file) MPI_Abort(MPI_COMM_WORLD, 2);
        MPI_Finalize();
        return 0;
    }
    int status = 0;
    std::string error;
    Instance in;
    if (rank == 0) {
        try {
            if (argc != 2) throw std::runtime_error("usage: sop_mpi INSTANCE");
            std::ifstream input(argv[1]);
            if (!input) throw std::runtime_error("cannot open instance file");
            in = read_instance(input);
        } catch (const std::exception& e) { status = 1; error = e.what(); }
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (status) {
        int length = rank == 0 ? static_cast<int>(error.size()) : 0;
        MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank != 0) error.resize(static_cast<Index>(length));
        MPI_Bcast(error.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
        if (rank == 0) std::cerr << "error: " << error << '\n';
        MPI_Finalize();
        return 1;
    }

    // The timer starts before distributing input; parsing and validation above are excluded.
    PROFILE(probe.distribution = MPI_Wtime());
    double started = rank == 0 ? MPI_Wtime() : 0.0;
    std::int64_t counts[2] = {rank == 0 ? static_cast<std::int64_t>(in.points.size()) : 0, 0};
    if (rank == 0) for (const auto& v : in.successors) counts[1] += static_cast<std::int64_t>(v.size());
    MPI_Bcast(counts, 2, MPI_INT64_T, 0, MPI_COMM_WORLD);
    int n = static_cast<int>(counts[0]), m = static_cast<int>(counts[1]);
    if (rank != 0) {
        in.points.resize(static_cast<Index>(n));
        in.route.resize(static_cast<Index>(n));
        in.predecessors.resize(static_cast<Index>(n));
        in.successors.resize(static_cast<Index>(n));
    }
    std::vector<Cost> coords(static_cast<Index>(2) * n);
    std::vector<std::int64_t> constraints(static_cast<Index>(2) * m);
    std::vector<std::int64_t> route(static_cast<Index>(n));
    if (rank == 0) {
        for (int i = 0; i < n; ++i) { coords[2 * i] = in.points[i].x; coords[2 * i + 1] = in.points[i].y; route[i] = in.route[i]; }
        int j = 0;
        for (int a = 0; a < n; ++a) for (Index b : in.successors[a]) { constraints[2 * j] = a; constraints[2 * j + 1] = static_cast<std::int64_t>(b); ++j; }
    }
    MPI_Bcast(coords.data(), 2 * n, MPI_INT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(constraints.data(), 2 * m, MPI_INT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(route.data(), n, MPI_INT64_T, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        for (int i = 0; i < n; ++i) { in.points[i] = {coords[2 * i], coords[2 * i + 1]}; in.route[i] = static_cast<Index>(route[i]); }
        for (int j = 0; j < m; ++j) {
            Index a = static_cast<Index>(constraints[2 * j]), b = static_cast<Index>(constraints[2 * j + 1]);
            in.successors[a].push_back(b); in.predecessors[b].push_back(a);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    PROFILE(probe.distribution = MPI_Wtime() - probe.distribution);
    double search_elapsed = 0;
    Result result{};
    try { result = solve(in, rank, ranks, search_elapsed); }
    catch (const std::exception& e) {
        std::cerr << "rank " << rank << " error: " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // Root's clock covers distribution, all search rounds, and materializing the final route.
    if (rank == 0) search_elapsed = MPI_Wtime() - started;
    if (rank == 0) {
        std::cout << "cost " << result.cost << "\nmoves " << result.moves << "\nroute";
        for (Index stop : in.route) std::cout << ' ' << stop;
        std::cout << '\n';
        std::cerr << "search_seconds " << std::setprecision(12) << search_elapsed << '\n';
    }
    PROFILE(probe.write(rank, ranks, sizeof(Move)));
    MPI_Finalize();
    return 0;
}
