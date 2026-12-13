#include "pcst_fast.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    std::cerr << "Usage: " << prog
              << " [--pruning strong|gw] [--format csv|json] [--input-bin PATH] [--emit-ids]\n";
}

void write_sorted_ids(std::ostream& out, std::vector<int> ids) {
    std::sort(ids.begin(), ids.end());
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) {
            out << ';';
        }
        out << ids[i];
    }
}

void write_multi_query_ids(std::ostream& out, const std::vector<std::vector<int>>& all_ids) {
    for (size_t q = 0; q < all_ids.size(); ++q) {
        if (q > 0) {
            out << '|';
        }
        write_sorted_ids(out, all_ids[q]);
    }
}

struct WorkloadCase {
    std::string name;
    std::string pruning_name;
    int num_nodes = 0;
    int num_edges = 0;
    int num_queries = 0;
    int warmups = 0;
    int samples = 0;
    int root = -1;
    int num_trees = 1;
    std::vector<std::pair<int, int>> edges;
    std::vector<double> costs;
    std::vector<std::vector<double>> prize_vectors;
};

template <typename T>
bool read_pod(std::istream& in, T& out) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

bool read_case_text(std::istream& in, WorkloadCase& out) {
    if (!(in >> out.name >> out.num_nodes >> out.num_edges >> out.num_queries >> out.warmups
             >> out.samples >> out.root >> out.num_trees >> out.pruning_name)) {
        std::cerr << "Invalid workload header\n";
        return false;
    }
    if (out.num_nodes < 1 || out.num_edges < 0 || out.num_queries < 1 || out.warmups < 0 ||
        out.samples < 1 || out.root < -1 || out.root >= out.num_nodes || out.num_trees < 1 ||
        out.num_trees > out.num_nodes) {
        std::cerr << "Out-of-range workload parameters for " << out.name << '\n';
        return false;
    }
    out.edges.resize(out.num_edges);
    out.costs.resize(out.num_edges);
    for (int i = 0; i < out.num_edges; ++i) {
        if (!(in >> out.edges[i].first >> out.edges[i].second >> out.costs[i])) {
            std::cerr << "Incomplete edge list for " << out.name << '\n';
            return false;
        }
    }
    out.prize_vectors.assign(out.num_queries, std::vector<double>(out.num_nodes));
    for (auto& prizes : out.prize_vectors) {
        for (auto& prize : prizes) {
            if (!(in >> prize)) {
                std::cerr << "Incomplete prize vector for " << out.name << '\n';
                return false;
            }
        }
    }
    return true;
}

bool read_case_binary(std::istream& in, WorkloadCase& out) {
    uint32_t name_len = 0;
    if (!read_pod(in, name_len)) {
        std::cerr << "Incomplete binary workload name length\n";
        return false;
    }
    out.name.resize(name_len);
    if (name_len > 0 && !in.read(&out.name[0], name_len)) {
        std::cerr << "Incomplete binary workload name\n";
        return false;
    }
    uint32_t u_nodes = 0, u_edges = 0, u_queries = 0, u_warmups = 0, u_samples = 0;
    int32_t i_root = -1;
    uint32_t u_trees = 1, u_pruning = 0;
    if (!read_pod(in, u_nodes) || !read_pod(in, u_edges) || !read_pod(in, u_queries) ||
        !read_pod(in, u_warmups) || !read_pod(in, u_samples) || !read_pod(in, i_root) ||
        !read_pod(in, u_trees) || !read_pod(in, u_pruning)) {
        std::cerr << "Incomplete binary workload header for " << out.name << '\n';
        return false;
    }
    out.num_nodes = static_cast<int>(u_nodes);
    out.num_edges = static_cast<int>(u_edges);
    out.num_queries = static_cast<int>(u_queries);
    out.warmups = static_cast<int>(u_warmups);
    out.samples = static_cast<int>(u_samples);
    out.root = static_cast<int>(i_root);
    out.num_trees = static_cast<int>(u_trees);
    out.pruning_name = (u_pruning == 0) ? "strong" : (u_pruning == 1 ? "gw" : "unknown");

    if (out.num_nodes < 1 || out.num_edges < 0 || out.num_queries < 1 || out.warmups < 0 ||
        out.samples < 1 || out.root < -1 || out.root >= out.num_nodes || out.num_trees < 1 ||
        out.num_trees > out.num_nodes) {
        std::cerr << "Out-of-range binary workload parameters for " << out.name << '\n';
        return false;
    }

    out.edges.resize(out.num_edges);
    constexpr size_t kChunkEdges = 8192;
    std::vector<uint32_t> chunk(kChunkEdges * 2);
    size_t read_edges = 0;
    while (read_edges < static_cast<size_t>(out.num_edges)) {
        const size_t batch =
            std::min(kChunkEdges, static_cast<size_t>(out.num_edges) - read_edges);
        if (!in.read(reinterpret_cast<char*>(chunk.data()),
                     static_cast<std::streamsize>(batch * 2 * sizeof(uint32_t)))) {
            std::cerr << "Incomplete binary edge list for " << out.name << '\n';
            return false;
        }
        for (size_t i = 0; i < batch; ++i) {
            out.edges[read_edges + i] = {
                static_cast<int>(chunk[2 * i]),
                static_cast<int>(chunk[2 * i + 1]),
            };
        }
        read_edges += batch;
    }

    out.costs.resize(out.num_edges);
    if (out.num_edges > 0 &&
        !in.read(reinterpret_cast<char*>(out.costs.data()),
                 static_cast<std::streamsize>(out.num_edges * sizeof(double)))) {
        std::cerr << "Incomplete binary edge costs for " << out.name << '\n';
        return false;
    }

    out.prize_vectors.assign(out.num_queries, std::vector<double>(out.num_nodes));
    for (auto& prizes : out.prize_vectors) {
        if (!in.read(reinterpret_cast<char*>(prizes.data()),
                     static_cast<std::streamsize>(out.num_nodes * sizeof(double)))) {
            std::cerr << "Incomplete binary prize vector for " << out.name << '\n';
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string cli_pruning;
    std::string format = "csv";
    std::string input_bin;
    bool emit_ids = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--pruning" && i + 1 < argc) {
            cli_pruning = argv[++i];
        } else if (arg == "--format" && i + 1 < argc) {
            format = argv[++i];
        } else if (arg == "--input-bin" && i + 1 < argc) {
            input_bin = argv[++i];
        } else if (arg == "--emit-ids") {
            emit_ids = true;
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

    std::ifstream bin_file;
    int num_cases = 0;
    if (!input_bin.empty()) {
        bin_file.open(input_bin, std::ios::binary);
        if (!bin_file) {
            std::cerr << "Failed to open binary fixture: " << input_bin << '\n';
            return 1;
        }
        char magic[8];
        uint32_t u_cases = 0;
        if (!bin_file.read(magic, 8) || std::memcmp(magic, "SXBENCH1", 8) != 0 ||
            !read_pod(bin_file, u_cases) || u_cases < 1) {
            std::cerr << "Invalid binary fixture header in " << input_bin << '\n';
            return 1;
        }
        num_cases = static_cast<int>(u_cases);
    } else if (!(std::cin >> num_cases) || num_cases < 1) {
        std::cerr << "Invalid number of cases\n";
        return 1;
    }

    if (format == "csv") {
        std::cout << "workload,pruning,nodes,edges,prize_vectors,root,num_trees,"
                     "warmups,samples,median_ns,p95_ns,repeated_throughput_qps,"
                     "peak_rss_kb,node_count,edge_count,component_count,"
                     "has_required_node,objective";
        if (emit_ids) {
            std::cout << ",node_ids,edge_ids";
        }
        std::cout << '\n';
    }

    for (int c = 0; c < num_cases; ++c) {
        WorkloadCase wc;
        const bool ok = input_bin.empty() ? read_case_text(std::cin, wc)
                                          : read_case_binary(bin_file, wc);
        if (!ok) {
            return 1;
        }
        if (!input_bin.empty() && c + 1 == num_cases) {
            bin_file.close();
        }

        const std::string& name = wc.name;
        const int num_nodes = wc.num_nodes;
        const int num_edges = wc.num_edges;
        const int num_queries = wc.num_queries;
        const int warmups = wc.warmups;
        const int samples = wc.samples;
        const int root = wc.root;
        const int num_trees = wc.num_trees;
        const auto& edges = wc.edges;
        const auto& costs = wc.costs;
        const auto& prize_vectors = wc.prize_vectors;

        const std::string pruning_name = cli_pruning.empty() ? wc.pruning_name : cli_pruning;
        const PCSTFast::PruningMethod pruning = parse_pruning(pruning_name);
        if (pruning == PCSTFast::kUnknownPruning) {
            std::cerr << "Invalid pruning mode: " << pruning_name << '\n';
            return 1;
        }

        // pcst_fast convention: when root >= 0, target_num_active_clusters is 0.
        const int target_clusters = (root >= 0) ? 0 : num_trees;

        std::vector<int64_t> timings_ns;
        timings_ns.reserve(samples);
        int64_t total_ns = 0;

        // Keep query 0 for scalar feasibility reporting, and all queries 0..num_queries
        // when --emit-ids is enabled so multi-query parity covers every prize vector.
        std::vector<int> last_nodes;
        std::vector<int> last_edges;
        int last_query_idx = 0;
        std::vector<bool> have_query(emit_ids ? num_queries : 0, false);
        std::vector<std::vector<int>> all_nodes(emit_ids ? num_queries : 0);
        std::vector<std::vector<int>> all_edges(emit_ids ? num_queries : 0);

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
                if (emit_ids && !have_query[q]) {
                    all_nodes[q] = selected_nodes;
                    all_edges[q] = selected_edges;
                    have_query[q] = true;
                }
                if (q == 0) {
                    last_nodes = std::move(selected_nodes);
                    last_edges = std::move(selected_edges);
                    last_query_idx = 0;
                }
            }
        }

        // Fill any query not captured during timed iterations (e.g. samples < num_queries).
        if (emit_ids) {
            for (int q = 0; q < num_queries; ++q) {
                if (!have_query[q]) {
                    PCSTFast solver(edges, prize_vectors[q], costs, root, target_clusters, pruning,
                                    0, print_diagnostic);
                    if (!solver.run(&all_nodes[q], &all_edges[q])) {
                        std::cerr << "pcst_fast feasibility solve failed on workload " << name
                                  << '\n';
                        return 1;
                    }
                    have_query[q] = true;
                }
            }
            if (last_nodes.empty() && last_edges.empty()) {
                last_nodes = all_nodes[0];
                last_edges = all_edges[0];
                last_query_idx = 0;
            }
        } else if (last_nodes.empty() && last_edges.empty()) {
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
                      << ',' << std::setprecision(17) << feas.objective;
            if (emit_ids) {
                std::cout << ',';
                write_multi_query_ids(std::cout, all_nodes);
                std::cout << ',';
                write_multi_query_ids(std::cout, all_edges);
            }
            std::cout << '\n';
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
