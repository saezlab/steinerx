#include "pcst_fast.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <sys/resource.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using cluster_approx::PCSTFast;
using Clock = std::chrono::steady_clock;

void print_diagnostic(const char* message) {
    std::cerr << message;
}

long long get_peak_rss_kb() {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return -1;
    }
#ifdef __APPLE__
    return static_cast<long long>(usage.ru_maxrss / 1024);
#else
    return static_cast<long long>(usage.ru_maxrss);
#endif
}

struct DisjointSet {
    std::vector<int> parent;
    std::vector<int> rank;

    explicit DisjointSet(int n) : parent(n), rank(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void unite(int a, int b) {
        int ra = find(a);
        int rb = find(b);
        if (ra == rb) {
            return;
        }
        if (rank[ra] < rank[rb]) {
            parent[ra] = rb;
        } else if (rank[ra] > rank[rb]) {
            parent[rb] = ra;
        } else {
            parent[rb] = ra;
            ++rank[ra];
        }
    }
};

struct Feasibility {
    int node_count = 0;
    int edge_count = 0;
    int component_count = 0;
    bool has_required_node = true;
    double objective = 0.0;
};

Feasibility check_solution(int num_nodes,
                           const std::vector<std::pair<int, int>>& edges,
                           const std::vector<double>& costs,
                           const std::vector<double>& prizes,
                           int root,
                           const std::vector<int>& selected_nodes,
                           const std::vector<int>& selected_edges) {
    Feasibility f;
    f.node_count = static_cast<int>(selected_nodes.size());
    f.edge_count = static_cast<int>(selected_edges.size());

    std::vector<bool> in_nodes(num_nodes, false);
    std::unordered_map<int, int> node_to_idx;
    node_to_idx.reserve(selected_nodes.size());
    for (int i = 0; i < f.node_count; ++i) {
        int node = selected_nodes[i];
        in_nodes[node] = true;
        node_to_idx[node] = i;
    }

    DisjointSet dsu(f.node_count);
    double edge_cost_sum = 0.0;
    for (int edge_idx : selected_edges) {
        edge_cost_sum += costs[edge_idx];
        auto it_u = node_to_idx.find(edges[edge_idx].first);
        auto it_v = node_to_idx.find(edges[edge_idx].second);
        if (it_u != node_to_idx.end() && it_v != node_to_idx.end()) {
            dsu.unite(it_u->second, it_v->second);
        }
    }

    int components = 0;
    for (int i = 0; i < f.node_count; ++i) {
        if (dsu.find(i) == i) {
            ++components;
        }
    }
    f.component_count = components;
    f.has_required_node = (root < 0) ? true : in_nodes[root];

    double missed_prize_sum = 0.0;
    for (int node = 0; node < num_nodes; ++node) {
        if (!in_nodes[node]) {
            missed_prize_sum += prizes[node];
        }
    }
    f.objective = edge_cost_sum + missed_prize_sum;
    return f;
}

PCSTFast::PruningMethod parse_pruning(const std::string& mode) {
    if (mode == "strong") {
        return PCSTFast::kStrongPruning;
    }
    if (mode == "gw") {
        return PCSTFast::kGWPruning;
    }
    return PCSTFast::kUnknownPruning;
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [--pruning strong|gw] [--format csv|json]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string cli_pruning;
    std::string format = "csv";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--pruning" && i + 1 < argc) {
            cli_pruning = argv[++i];
        } else if (arg == "--format" && i + 1 < argc) {
            format = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << '\n';
            print_usage(argv[0]);
            return 1;
        }
    }
    if (format != "csv" && format != "json") {
        std::cerr << "Unsupported format: " << format << '\n';
        return 1;
    }
    if (!cli_pruning.empty() && parse_pruning(cli_pruning) == PCSTFast::kUnknownPruning) {
        std::cerr << "Unsupported pruning mode: " << cli_pruning << '\n';
        return 1;
    }

    int num_cases = 0;
    if (!(std::cin >> num_cases) || num_cases < 1) {
        std::cerr << "Invalid number of cases\n";
        return 1;
    }

    if (format == "csv") {
        std::cout << "workload,pruning,nodes,edges,prize_vectors,root,num_trees,"
                     "warmups,samples,median_ns,p95_ns,repeated_throughput_qps,"
                     "peak_rss_kb,node_count,edge_count,component_count,"
                     "has_required_node,objective\n";
    }

    for (int c = 0; c < num_cases; ++c) {
        std::string name;
        std::string input_pruning;
        int num_nodes = 0, num_edges = 0, num_queries = 0, warmups = 0, samples = 0;
        int root = -1, num_trees = 1;
        if (!(std::cin >> name >> num_nodes >> num_edges >> num_queries >> warmups >> samples
                       >> root >> num_trees >> input_pruning)) {
            std::cerr << "Invalid workload header\n";
            return 1;
        }
        if (num_nodes < 1 || num_edges < 0 || num_queries < 1 || warmups < 0 || samples < 1 ||
            root < -1 || root >= num_nodes || num_trees < 1 || num_trees > num_nodes) {
            std::cerr << "Out-of-range workload parameters for " << name << '\n';
            return 1;
        }

        const std::string pruning_name = cli_pruning.empty() ? input_pruning : cli_pruning;
        const PCSTFast::PruningMethod pruning = parse_pruning(pruning_name);
        if (pruning == PCSTFast::kUnknownPruning) {
            std::cerr << "Invalid pruning mode: " << pruning_name << '\n';
            return 1;
        }

        std::vector<std::pair<int, int>> edges(num_edges);
        std::vector<double> costs(num_edges);
        for (int i = 0; i < num_edges; ++i) {
            if (!(std::cin >> edges[i].first >> edges[i].second >> costs[i])) {
                std::cerr << "Incomplete edge list for " << name << '\n';
                return 1;
            }
        }

        std::vector<std::vector<double>> prize_vectors(num_queries, std::vector<double>(num_nodes));
        for (auto& prizes : prize_vectors) {
            for (auto& prize : prizes) {
                if (!(std::cin >> prize)) {
                    std::cerr << "Incomplete prize vector for " << name << '\n';
                    return 1;
                }
            }
        }

        // pcst_fast convention: when root >= 0, target_num_active_clusters is 0.
        const int target_clusters = (root >= 0) ? 0 : num_trees;

        std::vector<int64_t> timings_ns;
        timings_ns.reserve(samples);
        int64_t total_ns = 0;

        // Keep the last query's solution (or query 0 for deterministic comparison across backends).
        std::vector<int> last_nodes;
        std::vector<int> last_edges;
        int last_query_idx = 0;

        for (int iter = -warmups; iter < samples; ++iter) {
            const int q = (iter + warmups) % num_queries;
            const auto& prizes = prize_vectors[q];
            std::vector<int> selected_nodes;
            std::vector<int> selected_edges;
            bool solved = false;
            const auto start = Clock::now();
            {
                PCSTFast solver(edges, prizes, costs, root, target_clusters, pruning, 0,
                                print_diagnostic);
                solved = solver.run(&selected_nodes, &selected_edges);
            }
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            if (!solved) {
                std::cerr << "pcst_fast failed on workload " << name << '\n';
                return 1;
            }
            if (iter >= 0) {
                timings_ns.push_back(elapsed);
                total_ns += elapsed;
                if (q == 0) {
                    last_nodes = std::move(selected_nodes);
                    last_edges = std::move(selected_edges);
                    last_query_idx = 0;
                }
            }
        }

        // Fallback if samples < num_queries and q==0 didn't run during timed iterations.
        if (last_nodes.empty() && last_edges.empty()) {
            PCSTFast solver(edges, prize_vectors[0], costs, root, target_clusters, pruning, 0,
                            print_diagnostic);
            if (!solver.run(&last_nodes, &last_edges)) {
                std::cerr << "pcst_fast feasibility solve failed on workload " << name << '\n';
                return 1;
            }
            last_query_idx = 0;
        }

        const Feasibility feas = check_solution(num_nodes, edges, costs,
                                                prize_vectors[last_query_idx], root,
                                                last_nodes, last_edges);
        const long long peak_rss_kb = get_peak_rss_kb();
        std::sort(timings_ns.begin(), timings_ns.end());
        const int64_t median_ns = timings_ns[samples / 2];
        const int64_t p95_ns = timings_ns[(95 * samples + 99) / 100 - 1];
        const double throughput_qps =
            total_ns > 0 ? (static_cast<double>(samples) * 1e9 / static_cast<double>(total_ns))
                         : 0.0;

        if (format == "csv") {
            std::cout << name << ',' << pruning_name << ',' << num_nodes << ',' << num_edges << ','
                      << num_queries << ',' << root << ',' << num_trees << ','
                      << warmups << ',' << samples << ',' << median_ns << ',' << p95_ns << ','
                      << std::setprecision(10) << throughput_qps << ',' << peak_rss_kb << ','
                      << feas.node_count << ',' << feas.edge_count << ','
                      << feas.component_count << ',' << (feas.has_required_node ? "true" : "false")
                      << ',' << std::setprecision(17) << feas.objective << '\n';
        } else {
            std::cout << '{'
                      << "\"workload\":\"" << name << "\","
                      << "\"pruning\":\"" << pruning_name << "\","
                      << "\"nodes\":" << num_nodes << ','
                      << "\"edges\":" << num_edges << ','
                      << "\"prize_vectors\":" << num_queries << ','
                      << "\"root\":" << root << ','
                      << "\"num_trees\":" << num_trees << ','
                      << "\"warmups\":" << warmups << ','
                      << "\"samples\":" << samples << ','
                      << "\"median_ns\":" << median_ns << ','
                      << "\"p95_ns\":" << p95_ns << ','
                      << "\"repeated_throughput_qps\":" << std::setprecision(10) << throughput_qps << ','
                      << "\"peak_rss_kb\":" << peak_rss_kb << ','
                      << "\"node_count\":" << feas.node_count << ','
                      << "\"edge_count\":" << feas.edge_count << ','
                      << "\"component_count\":" << feas.component_count << ','
                      << "\"has_required_node\":" << (feas.has_required_node ? "true" : "false") << ','
                      << "\"objective\":" << std::setprecision(17) << feas.objective
                      << "}\n";
        }
    }
    return 0;
}
