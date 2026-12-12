// Compiled only into the diagnostic executable. No communication is added inside the search.
#pragma once

#include <array>
#include <cstdlib>
#include <numeric>

namespace {
enum Phase { Prep, Search, Gather, Select, Broadcast, Apply, PhaseCount };

struct SearchProfile {
    std::array<double, PhaseCount> totals{};
    std::vector<double> search_per_round;
    std::vector<double> candidates_per_round;
    std::uint64_t candidates = 0;
    double sum_busiest_worker = 0;
    double distribution = 0;
    double last = 0;

    void begin_round() {
        candidates = 0;
        last = MPI_Wtime();
    }
    void split(Phase phase) {
        double now = MPI_Wtime();
        double dt = now - last;
        totals[phase] += dt;
        if (phase == Search) {
            search_per_round.push_back(dt);
            candidates_per_round.push_back(static_cast<double>(candidates));
        }
        last = now;
    }

    void write(int rank, int ranks, int candidate_bytes) {
        // Aggregate only after the application timer has stopped. The per-round maximum
        // detects a straggler even when a different rank is slow on every iteration.
        const int rounds = static_cast<int>(search_per_round.size());
        std::vector<double> maxima(rounds);
        double sum_maxima[2]{};
        int metric = 0;
        for (const auto* values : {&search_per_round, &candidates_per_round}) {
            MPI_Reduce(values->data(), maxima.data(), rounds, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0) sum_maxima[metric] = std::accumulate(maxima.begin(), maxima.end(), 0.0);
            ++metric;
        }
        std::array<double, PhaseCount + 2> row{};
        std::copy(totals.begin(), totals.end(), row.begin());
        row[PhaseCount] = distribution;
        row[PhaseCount + 1] = std::accumulate(candidates_per_round.begin(), candidates_per_round.end(), 0.0);
        std::vector<double> rows(rank == 0 ? ranks * row.size() : 0);
        MPI_Gather(row.data(), row.size(), MPI_DOUBLE, rows.data(), row.size(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Reference cost of the same message sizes, without a search or winner scan.
        std::vector<char> send(candidate_bytes), receive(rank == 0 ? ranks * candidate_bytes : 0);
        std::int64_t winner[3]{};
        constexpr int repetitions = 200;
        double start = 0;
        for (int i = -10; i < repetitions; ++i) {
            if (i == 0) { MPI_Barrier(MPI_COMM_WORLD); start = MPI_Wtime(); }
            MPI_Gather(send.data(), candidate_bytes, MPI_BYTE, receive.data(), candidate_bytes,
                       MPI_BYTE, 0, MPI_COMM_WORLD);
            MPI_Bcast(winner, 3, MPI_INT64_T, 0, MPI_COMM_WORLD);
        }
        double pair = (MPI_Wtime() - start) / repetitions, slowest = 0;
        MPI_Reduce(&pair, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        double global_busiest = 0;
        MPI_Reduce(&sum_busiest_worker, &global_busiest, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank != 0) return;
        std::cerr << std::setprecision(15) << "profile_sum_local_max_thread_candidates "
                  << global_busiest << '\n';
        const char* path = std::getenv("SOP_PROFILE_CSV");
        std::ofstream out(path ? path : "rank-phases.csv");
        out << "rank,prep_s,search_s,gather_s,select_s,bcast_s,apply_s,distribution_s,candidates\n";
        out << std::setprecision(15);
        for (int r = 0; r < ranks; ++r) {
            out << r;
            for (size_t k = 0; k < row.size(); ++k) out << ',' << rows[r * row.size() + k];
            out << '\n';
        }
        out.close();
        if (!out) MPI_Abort(MPI_COMM_WORLD, 2);
        std::cerr << std::setprecision(15) << "profile_rounds " << rounds
                  << "\nprofile_gather_bytes_per_rank " << candidate_bytes
                  << "\nprofile_sum_round_max_search_s " << sum_maxima[0]
                  << "\nprofile_sum_round_max_candidates " << sum_maxima[1]
                  << "\nprofile_control_pair_s " << slowest << '\n';
    }
};
SearchProfile probe;
}
