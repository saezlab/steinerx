#include "pcst_fast.h"

#include <chrono>
#include <iostream>
#include <utility>
#include <vector>

namespace {

void print_diagnostic(const char* message) {
    std::cerr << message;
}

}  // namespace

int main() {
    using cluster_approx::PCSTFast;
    using Clock = std::chrono::steady_clock;

    int num_nodes, num_edges, num_queries, warmups, samples;
    if (!(std::cin >> num_nodes >> num_edges >> num_queries >> warmups >> samples) ||
        num_nodes < 1 || num_edges < 0 || num_queries < 1 || warmups < 0 || samples < 1) {
        std::cerr << "Invalid benchmark dimensions\n";
        return 1;
    }

    std::vector<std::pair<int, int>> edges(num_edges);
    std::vector<double> costs(num_edges);
    for (int i = 0; i < num_edges; ++i) {
        if (!(std::cin >> edges[i].first >> edges[i].second >> costs[i])) {
            std::cerr << "Incomplete benchmark edge list\n";
            return 1;
        }
    }

    std::vector<std::vector<double>> prize_vectors(num_queries, std::vector<double>(num_nodes));
    for (auto& prizes : prize_vectors) {
        for (auto& prize : prizes) {
            if (!(std::cin >> prize)) {
                std::cerr << "Incomplete benchmark prize vector\n";
                return 1;
            }
        }
    }

    std::vector<std::chrono::nanoseconds> timings;
    timings.reserve(samples);
    for (int iteration = -warmups; iteration < samples; ++iteration) {
        const auto& prizes = prize_vectors[(iteration + warmups) % num_queries];
        std::vector<int> selected_nodes;
        std::vector<int> selected_edges;
        bool solved;
        const auto start = Clock::now();
        {
            PCSTFast solver(edges, prizes, costs, -1, 1, PCSTFast::kGWPruning, 0, print_diagnostic);
            solved = solver.run(&selected_nodes, &selected_edges);
        }
        const auto elapsed = Clock::now() - start;
        if (!solved) {
            std::cerr << "Reference solver failed\n";
            return 1;
        }
        if (iteration >= 0) {
            timings.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed));
        }
    }

    for (const auto elapsed : timings) {
        std::cout << elapsed.count() << '\n';
    }
}
