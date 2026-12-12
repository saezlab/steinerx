#include "pcst_fast.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using cluster_approx::PCSTFast;
using Clock = std::chrono::steady_clock;

void print_diagnostic(const char* message) {
    std::cerr << message;
}

int main() {
    std::ios::sync_with_stdio(false);
    int num_nodes, num_edges, warmups, samples, cases;
    if (!(std::cin >> num_nodes >> num_edges >> warmups >> samples >> cases) ||
        num_nodes < 1 || num_edges < 0 || warmups < 0 || samples < 1 || cases < 1) {
        std::cerr << "Invalid pruning benchmark dimensions\n";
        return 1;
    }

    std::vector<std::pair<int, int>> edges(num_edges);
    std::vector<double> costs(num_edges);
    std::vector<double> prizes(num_nodes);
    for (int i = 0; i < num_edges; ++i) {
        if (!(std::cin >> edges[i].first >> edges[i].second >> costs[i])) {
            std::cerr << "Incomplete benchmark edge list\n";
            return 1;
        }
    }
    for (double& prize : prizes) {
        if (!(std::cin >> prize)) {
            std::cerr << "Incomplete benchmark prize vector\n";
            return 1;
        }
    }

    std::cout << "workload,graph_nodes,candidate_nodes,candidate_edges,warmups,samples,"
                 "median_ns,p95_ns,objective\n";
    for (int trial = 0; trial < cases; ++trial) {
        std::string name;
        int candidate_node_count, candidate_edge_count;
        if (!(std::cin >> name >> candidate_node_count >> candidate_edge_count) ||
            candidate_node_count < 1 || candidate_edge_count < 0) {
            std::cerr << "Invalid benchmark candidate\n";
            return 1;
        }
        std::vector<int> candidate_nodes(candidate_node_count);
        std::vector<int> candidate_edges(candidate_edge_count);
        for (int& node : candidate_nodes) {
            if (!(std::cin >> node) || node < 0 || node >= num_nodes) {
                std::cerr << "Invalid candidate node ID\n";
                return 1;
            }
        }
        for (int& edge : candidate_edges) {
            if (!(std::cin >> edge) || edge < 0 || edge >= num_edges) {
                std::cerr << "Invalid candidate edge ID\n";
                return 1;
            }
        }

        std::vector<std::chrono::nanoseconds> timings;
        timings.reserve(samples);
        std::vector<int> selected_nodes, selected_edges;
        for (int sample = -warmups; sample < samples; ++sample) {
            std::vector<int> result_nodes, result_edges;
            PCSTFast solver(edges, prizes, costs, -1, 1, PCSTFast::kStrongPruning, 0,
                            print_diagnostic, true);
            solver.set_pruning_candidate(candidate_nodes, candidate_edges);
            const auto start = Clock::now();
            const bool solved = solver.benchmark_strong_pruning(&result_nodes, &result_edges);
            const auto elapsed = Clock::now() - start;
            if (!solved) {
                std::cerr << "Reference pruning failed\n";
                return 1;
            }
            if (sample >= 0) {
                timings.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed));
            }
            if (sample == samples - 1) {
                selected_nodes = std::move(result_nodes);
                selected_edges = std::move(result_edges);
            }
        }

        std::vector<bool> selected(num_nodes, false);
        for (int node : selected_nodes) selected[node] = true;
        double objective = 0.0;
        for (int edge : selected_edges) objective += costs[edge];
        for (int node = 0; node < num_nodes; ++node) {
            if (!selected[node]) objective += prizes[node];
        }

        std::sort(timings.begin(), timings.end());
        const auto median = timings[samples / 2].count();
        const auto p95 = timings[(95 * samples + 99) / 100 - 1].count();
        std::cout << name << ',' << num_nodes << ',' << candidate_node_count << ','
                  << candidate_edge_count << ',' << warmups << ',' << samples << ','
                  << median << ',' << p95 << ',' << std::setprecision(17) << objective << '\n';
    }
}
