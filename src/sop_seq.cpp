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
#include <vector>

namespace {

using Cost = std::int64_t;
// Widen intermediate sums and coordinate differences before checking the output range.
using WideCost = __int128;
using Index = std::size_t;

struct Point {
    Cost x;
    Cost y;
};

struct Instance {
    std::vector<Point> points;
    std::vector<std::vector<Index>> predecessors;
    std::vector<std::vector<Index>> successors;
    std::vector<Index> route;
};

Cost read_integer(std::istream& input, const char* field) {
    std::string token;
    if (!(input >> token)) {
        throw std::runtime_error(std::string("missing ") + field);
    }
    const char* first = token.data();
    const char* last = first + token.size();
    if (*first == '+' && first + 1 != last && first[1] >= '0' && first[1] <= '9') {
        ++first;
    }
    Cost value;
    auto parsed = std::from_chars(first, last, value);
    if (parsed.ec != std::errc{} || parsed.ptr != last) {
        throw std::runtime_error(std::string("invalid integer for ") + field);
    }
    return value;
}

Index read_stop(std::istream& input, Index count) {
    Cost value = read_integer(input, "stop ID");
    if (value < 0 || static_cast<std::uint64_t>(value) >= count) {
        throw std::runtime_error("stop ID is out of range");
    }
    return static_cast<Index>(value);
}

Instance read_instance(std::istream& input) {
    Cost stop_count = read_integer(input, "stop count");
    Cost constraint_count = read_integer(input, "constraint count");
    if (stop_count < 2 || constraint_count < 0 ||
        static_cast<std::uint64_t>(stop_count) > std::numeric_limits<Index>::max()) {
        throw std::runtime_error("expected at least two stops and a nonnegative constraint count");
    }
    Index count = static_cast<Index>(stop_count);

    Instance instance;
    instance.points.reserve(count);
    for (Index stop = 0; stop < count; ++stop) {
        instance.points.push_back({read_integer(input, "x coordinate"),
                                   read_integer(input, "y coordinate")});
    }
    instance.predecessors.resize(count);
    instance.successors.resize(count);
    for (Cost edge = 0; edge < constraint_count; ++edge) {
        Index before = read_stop(input, count);
        Index after = read_stop(input, count);
        instance.successors[before].push_back(after);
        instance.predecessors[after].push_back(before);
    }

    std::vector<Index> position(count, count);
    instance.route.reserve(count);
    for (Index index = 0; index < count; ++index) {
        Index stop = read_stop(input, count);
        if (position[stop] != count) {
            throw std::runtime_error("initial route repeats a stop");
        }
        position[stop] = index;
        instance.route.push_back(stop);
    }
    if (instance.route.front() != 0 || instance.route.back() != count - 1) {
        throw std::runtime_error("initial route has incorrect endpoints");
    }
    for (Index before = 0; before < count; ++before) {
        for (Index after : instance.successors[before]) {
            if (position[before] >= position[after]) {
                throw std::runtime_error("initial route violates a precedence constraint");
            }
        }
    }
    std::string extra;
    if (input >> extra) {
        throw std::runtime_error("unexpected data after initial route");
    }
    return instance;
}

WideCost distance(const Point& a, const Point& b) {
    WideCost dx = static_cast<WideCost>(a.x) - b.x;
    WideCost dy = static_cast<WideCost>(a.y) - b.y;
    return (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
}

struct Move {
    Index start = 0;
    Index length = 0;
    Index insert = 0;
    WideCost delta = 0;
};

struct Result {
    Cost cost;
    Index moves;
};

Move best_move(const Instance& instance, const std::vector<Index>& position,
               const std::vector<WideCost>& edges) {
    const auto& route = instance.route;
    const auto& points = instance.points;
    Move best;

    for (Index start = 1; start < route.size() - 1; ++start) {
        const Point& first = points[route[start]];
        for (Index length = 1; length <= 3 && length < route.size() - start; ++length) {
            const Index end = start + length;
            Index earliest = 1;
            Index latest = route.size() - length - 1;

            // Edges inside the block retain their order. External endpoints bound
            // the insertion gap in the route after the block is removed.
            for (Index at = start; at < end; ++at) {
                for (Index stop : instance.predecessors[route[at]]) {
                    Index other = position[stop];
                    if (other < start || other >= end) {
                        Index shortened = other < start ? other : other - length;
                        earliest = std::max(earliest, shortened + 1);
                    }
                }
                for (Index stop : instance.successors[route[at]]) {
                    Index other = position[stop];
                    if (other < start || other >= end) {
                        Index shortened = other < start ? other : other - length;
                        latest = std::min(latest, shortened);
                    }
                }
            }

            const Point& last = points[route[end - 1]];
            WideCost removal = distance(points[route[start - 1]], points[route[end]])
                             - edges[start - 1] - edges[end - 1];
            for (Index insert = earliest; insert <= latest; ++insert) {
                if (insert == start) {
                    continue;
                }
                Index gap_after = insert < start ? insert : insert + length;
                WideCost delta = removal + distance(points[route[gap_after - 1]], first)
                               + distance(last, points[route[gap_after]]) - edges[gap_after - 1];
                // The loops visit tuples in lexicographic order, so keep the first tie.
                if (delta < best.delta) {
                    best = {start, length, insert, delta};
                }
            }
        }
    }
    return best;
}

Result solve(Instance& instance) {
    auto& route = instance.route;
    std::vector<Index> position(route.size());
    std::vector<WideCost> edges(route.size() - 1);
    Index moves = 0;

    for (;;) {
        WideCost cost = 0;
        for (Index index = 0; index < route.size(); ++index) {
            position[route[index]] = index;
            if (index + 1 < route.size()) {
                edges[index] = distance(instance.points[route[index]], instance.points[route[index + 1]]);
                cost += edges[index];
            }
        }
        if (cost > std::numeric_limits<Cost>::max()) {
            throw std::runtime_error("route cost exceeds signed 64-bit range");
        }

        Move move = best_move(instance, position, edges);
        if (move.delta == 0) {
            return {static_cast<Cost>(cost), moves};
        }
        if (move.insert < move.start) {
            std::rotate(route.begin() + move.insert, route.begin() + move.start,
                        route.begin() + move.start + move.length);
        } else {
            std::rotate(route.begin() + move.start, route.begin() + move.start + move.length,
                        route.begin() + move.insert + move.length);
        }
        ++moves;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: sop_seq INSTANCE\n";
        return 2;
    }
    try {
        std::ifstream input(argv[1]);
        if (!input) {
            throw std::runtime_error("cannot open instance file");
        }
        Instance instance = read_instance(input);
        const auto start = std::chrono::steady_clock::now();
        Result result = solve(instance);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

        std::cout << "cost " << result.cost << "\nmoves " << result.moves << "\nroute";
        for (Index stop : instance.route) {
            std::cout << ' ' << stop;
        }
        std::cout << '\n';
        std::cerr << "search_seconds " << std::setprecision(12) << elapsed.count() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
