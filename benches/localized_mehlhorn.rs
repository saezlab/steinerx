//! Localized Mehlhorn Steiner tree benchmark suite.
//!
//! Measures settled vertices, scanned edges (Dijkstra + boundary pass),
//! warm reused-`Solver` latency (median & p95), one-shot latency, and solution
//! objective across grid scaling, Barabasi-Albert scale-free graphs,
//! multi-community clustered graphs, and distinct edge-weight regimes.
//!
//! Run via:
//!   cargo bench --bench localized_mehlhorn --features bench-internals -- --bench
//!   cargo bench --bench localized_mehlhorn --features bench-internals -- --bench --json
//!   cargo bench --bench localized_mehlhorn --features bench-internals -- --bench --filter grid_102k

use std::{collections::VecDeque, hint::black_box, sync::Arc, time::Instant};

use steinerx::{Graph, Solver, SteinerTreeStats, steiner_tree};

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    #[inline]
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * u
    }
}

#[derive(Clone, Copy)]
enum WeightRegime {
    Continuous,
    TiedInt,
    ZeroMixed,
    HeavyTail,
}

impl WeightRegime {
    fn as_str(self) -> &'static str {
        match self {
            Self::Continuous => "continuous",
            Self::TiedInt => "tied_int",
            Self::ZeroMixed => "zero_mixed",
            Self::HeavyTail => "heavy_tail",
        }
    }

    fn sample(self, rng: &mut Rng) -> f64 {
        match self {
            Self::Continuous => rng.uniform(0.5, 2.0),
            Self::TiedInt => (1 + rng.next_usize(3)) as f64,
            Self::ZeroMixed => rng.next_usize(3) as f64,
            Self::HeavyTail => rng.uniform(0.0, 4.0).exp(),
        }
    }
}

fn gen_grid(side: usize, regime: WeightRegime, seed: u64) -> Arc<Graph> {
    let mut rng = Rng::new(seed);
    let n = side * side;
    let mut endpoints = Vec::with_capacity(2 * side * (side - 1));
    let mut costs = Vec::with_capacity(2 * side * (side - 1));
    for r in 0..side {
        let row = r * side;
        for c in 0..side {
            let u = row + c;
            if c + 1 < side {
                endpoints.push([u, u + 1]);
                costs.push(regime.sample(&mut rng));
            }
            if r + 1 < side {
                endpoints.push([u, u + side]);
                costs.push(regime.sample(&mut rng));
            }
        }
    }
    Arc::new(Graph::new(n, endpoints, costs).unwrap())
}

fn gen_barabasi_albert(n: usize, attach: usize, seed: u64) -> Arc<Graph> {
    let mut rng = Rng::new(seed);
    let m0 = (attach + 1).max(3);
    let mut endpoints = Vec::with_capacity(n * attach + m0 * m0);
    let mut costs = Vec::with_capacity(n * attach + m0 * m0);
    let mut stub_pool = Vec::with_capacity(2 * (n * attach + m0 * m0));

    for u in 0..m0 {
        for v in (u + 1)..m0 {
            endpoints.push([u, v]);
            costs.push(rng.uniform(0.5, 5.0));
            stub_pool.push(u);
            stub_pool.push(v);
        }
    }

    let mut chosen = Vec::with_capacity(attach);
    for u in m0..n {
        chosen.clear();
        while chosen.len() < attach {
            let cand = stub_pool[rng.next_usize(stub_pool.len())];
            if !chosen.contains(&cand) {
                chosen.push(cand);
            }
        }
        for &v in &chosen {
            endpoints.push([u, v]);
            costs.push(rng.uniform(0.5, 5.0));
            stub_pool.push(u);
            stub_pool.push(v);
        }
    }

    Arc::new(Graph::new(n, endpoints, costs).unwrap())
}

fn gen_clustered(num_clusters: usize, cluster_size: usize, seed: u64) -> Arc<Graph> {
    let mut rng = Rng::new(seed);
    let n = num_clusters * cluster_size;
    let mut endpoints = Vec::with_capacity(n * 4);
    let mut costs = Vec::with_capacity(n * 4);

    // Dense local structure inside each community (ring + chords).
    for c in 0..num_clusters {
        let base = c * cluster_size;
        for i in 0..cluster_size {
            let u = base + i;
            let v1 = base + (i + 1) % cluster_size;
            endpoints.push([u, v1]);
            costs.push(rng.uniform(0.5, 2.0));
            let v2 = base + (i + 7) % cluster_size;
            endpoints.push([u, v2]);
            costs.push(rng.uniform(0.5, 2.5));
            let v3 = base + rng.next_usize(cluster_size);
            if v3 != u {
                endpoints.push([u, v3]);
                costs.push(rng.uniform(0.5, 3.0));
            }
        }
    }

    // Ring + sparse long-range bridges between communities (higher cost).
    for c in 0..num_clusters {
        let next_c = (c + 1) % num_clusters;
        for _ in 0..2 {
            let u = c * cluster_size + rng.next_usize(cluster_size);
            let v = next_c * cluster_size + rng.next_usize(cluster_size);
            endpoints.push([u, v]);
            costs.push(rng.uniform(4.0, 8.0));
        }
        let jump_c = (c + 13) % num_clusters;
        let u = c * cluster_size + rng.next_usize(cluster_size);
        let v = jump_c * cluster_size + rng.next_usize(cluster_size);
        endpoints.push([u, v]);
        costs.push(rng.uniform(6.0, 12.0));
    }

    Arc::new(Graph::new(n, endpoints, costs).unwrap())
}

/// Builds adjacency lists from a graph's endpoints solely for selecting BFS-local terminals.
fn build_adj(graph: &Graph) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); graph.num_nodes()];
    for &[u, v] in graph.endpoints() {
        if u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    adj
}

/// Collects `k` distinct vertices from a BFS neighborhood around `seed_node`,
/// skipping the first `skip_first` visited vertices so terminals span a few hops.
fn bfs_local_terminals(
    adj: &[Vec<usize>],
    seed_node: usize,
    k: usize,
    stride: usize,
) -> Vec<usize> {
    let mut visited = vec![false; adj.len()];
    let mut queue = VecDeque::new();
    let mut order = Vec::with_capacity(k * stride + 4);
    visited[seed_node] = true;
    queue.push_back(seed_node);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        if order.len() >= k * stride {
            break;
        }
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                queue.push_back(v);
            }
        }
    }
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let idx = (i * stride).min(order.len() - 1);
        if !out.contains(&order[idx]) {
            out.push(order[idx]);
        }
    }
    for &u in &order {
        if out.len() == k {
            break;
        }
        if !out.contains(&u) {
            out.push(u);
        }
    }
    out
}

struct CaseResult {
    name: String,
    topology: &'static str,
    weight_regime: &'static str,
    num_nodes: usize,
    num_edges: usize,
    num_terminals: usize,
    stats: SteinerTreeStats,
    reused_median_ns: u128,
    reused_p95_ns: u128,
    oneshot_median_ns: u128,
    objective: f64,
    selected_nodes: usize,
    selected_edges: usize,
}

fn measure_case(
    name: &str,
    topology: &'static str,
    weight_regime: &'static str,
    graph: &Arc<Graph>,
    solver: &mut Solver,
    terminals: &[usize],
    samples_override: Option<usize>,
) -> CaseResult {
    // Warm up CSR & workspace and capture exact exploration stats + solution.
    let (sol, stats) = solver.steiner_tree_with_stats(terminals).unwrap();
    let objective = sol.objective();
    let selected_nodes = sol.node_indices().len();
    let selected_edges = sol.edge_indices().len();

    // Probe one timed call to pick an adaptive sample count (fast vs slow queries).
    let t_probe = Instant::now();
    let _ = black_box(solver.steiner_tree(black_box(terminals)).unwrap());
    let probe_us = t_probe.elapsed().as_micros();

    let (warmups, samples) = match samples_override {
        Some(s) => (2usize, s.max(1)),
        None if probe_us < 100 => (5, 31),
        None if probe_us < 2_000 => (3, 15),
        None => (2, 7),
    };

    let mut reused_times = Vec::with_capacity(samples);
    for i in 0..(warmups + samples) {
        let start = Instant::now();
        let res = black_box(solver.steiner_tree(black_box(terminals)).unwrap());
        let elapsed = start.elapsed().as_nanos();
        drop(res);
        if i >= warmups {
            reused_times.push(elapsed);
        }
    }
    reused_times.sort_unstable();
    let reused_median_ns = reused_times[samples / 2];
    let reused_p95_ns = reused_times[(95 * samples).div_ceil(100) - 1];

    let oneshot_samples = samples.min(9);
    let mut oneshot_times = Vec::with_capacity(oneshot_samples);
    for i in 0..(1 + oneshot_samples) {
        let start = Instant::now();
        let res = black_box(steiner_tree(Arc::clone(graph), black_box(terminals)).unwrap());
        let elapsed = start.elapsed().as_nanos();
        drop(res);
        if i >= 1 {
            oneshot_times.push(elapsed);
        }
    }
    oneshot_times.sort_unstable();
    let oneshot_median_ns = oneshot_times[oneshot_samples / 2];

    CaseResult {
        name: name.to_string(),
        topology,
        weight_regime,
        num_nodes: graph.num_nodes(),
        num_edges: graph.num_edges(),
        num_terminals: terminals.len(),
        stats,
        reused_median_ns,
        reused_p95_ns,
        oneshot_median_ns,
        objective,
        selected_nodes,
        selected_edges,
    }
}

fn print_result(r: &CaseResult, json_mode: bool) {
    let settled_pct = 100.0 * (r.stats.settled_vertices as f64) / (r.num_nodes.max(1) as f64);
    let total_half_edges = (2 * r.num_edges).max(1) as f64;
    let scanned_pct = 100.0 * (r.stats.scanned_edges as f64) / total_half_edges;
    if json_mode {
        println!(
            "{{\"workload\":\"{}\",\"topology\":\"{}\",\"weight_regime\":\"{}\",\
             \"num_nodes\":{},\"num_edges\":{},\"num_terminals\":{},\
             \"settled_vertices\":{},\"settled_pct\":{:.3},\
             \"dijkstra_scanned_edges\":{},\"boundary_scanned_edges\":{},\"scanned_edges\":{},\"scanned_pct\":{:.3},\
             \"reused_median_us\":{:.3},\"reused_p95_us\":{:.3},\"oneshot_median_us\":{:.3},\
             \"objective\":{:.12},\"selected_nodes\":{},\"selected_edges\":{}}}",
            r.name,
            r.topology,
            r.weight_regime,
            r.num_nodes,
            r.num_edges,
            r.num_terminals,
            r.stats.settled_vertices,
            settled_pct,
            r.stats.dijkstra_scanned_edges,
            r.stats.boundary_scanned_edges,
            r.stats.scanned_edges,
            scanned_pct,
            r.reused_median_ns as f64 / 1e3,
            r.reused_p95_ns as f64 / 1e3,
            r.oneshot_median_ns as f64 / 1e3,
            r.objective,
            r.selected_nodes,
            r.selected_edges,
        );
    } else {
        println!(
            "{:<28} {:>7} {:>3} | {:>7} ({:>5.1}%) | {:>8} ({:>5.1}%) | {:>9.2}us {:>9.2}us {:>9.2}us | {:>10.4} ({:>3}n/{:>3}e)",
            r.name,
            r.num_nodes,
            r.num_terminals,
            r.stats.settled_vertices,
            settled_pct,
            r.stats.scanned_edges,
            scanned_pct,
            r.reused_median_ns as f64 / 1e3,
            r.reused_p95_ns as f64 / 1e3,
            r.oneshot_median_ns as f64 / 1e3,
            r.objective,
            r.selected_nodes,
            r.selected_edges,
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if !args.iter().any(|a| a == "--bench") {
        return;
    }

    let json_mode = args.iter().any(|a| a == "--json");
    let filter = args
        .windows(2)
        .find(|w| w[0] == "--filter")
        .map(|w| w[1].clone());
    let samples_override = args
        .windows(2)
        .find(|w| w[0] == "--samples")
        .and_then(|w| w[1].parse::<usize>().ok());

    let matches = |name: &str| match &filter {
        Some(f) => name.contains(f.as_str()),
        None => true,
    };

    if !json_mode {
        println!(
            "{:<28} {:>7} {:>3} | {:>15} | {:>16} | {:>11} {:>11} {:>11} | {:>19}",
            "workload",
            "nodes",
            "k",
            "settled (%n)",
            "scanned (%2m)",
            "reused_med",
            "reused_p95",
            "oneshot_med",
            "objective (n/e)"
        );
        println!("{}", "-".repeat(126));
    }

    // 1. Grid size scaling (1k, 16k, 102k) with fixed localized, medium, and spread terminals.
    for &(label, side, seed) in &[
        ("grid_1k", 32usize, 101u64),
        ("grid_16k", 128usize, 102u64),
        ("grid_102k", 320usize, 103u64),
    ] {
        let g = gen_grid(side, WeightRegime::Continuous, seed);
        let mut solver = Solver::new(Arc::clone(&g));
        let c = side / 2;
        let center = c * side + c;

        let local_2 = vec![center, center + side + 1];
        let local_5 = vec![
            center,
            center + 1,
            center + side,
            center + side + 2,
            center + 2 * side + 1,
        ];
        let local_10 = vec![
            center - 2 * side - 2,
            center - 2 * side + 1,
            center - side - 1,
            center - side + 2,
            center,
            center + 2,
            center + side - 2,
            center + side + 1,
            center + 2 * side - 1,
            center + 2 * side + 2,
        ];
        let r_med = (side / 8).max(4);
        let medium_5 = vec![
            center,
            (c - r_med) * side + (c - r_med),
            (c - r_med) * side + (c + r_med),
            (c + r_med) * side + (c - r_med),
            (c + r_med) * side + (c + r_med),
        ];
        let spread_5 = vec![0, side - 1, (side - 1) * side, side * side - 1, center];

        for (suffix, terms) in [
            ("k2_local", &local_2),
            ("k5_local", &local_5),
            ("k10_local", &local_10),
            ("k5_medium", &medium_5),
            ("k5_spread", &spread_5),
        ] {
            let name = format!("{label}_{suffix}");
            if matches(&name) {
                let r = measure_case(
                    &name,
                    "grid",
                    WeightRegime::Continuous.as_str(),
                    &g,
                    &mut solver,
                    terms,
                    samples_override,
                );
                print_result(&r, json_mode);
            }
        }
    }

    // 2. Barabasi-Albert scale-free graphs (biological PPI / knowledge-graph proxy).
    for &(label, n, seed) in &[
        ("ba_16k", 16_384usize, 201u64),
        ("ba_65k", 65_536usize, 202u64),
    ] {
        let g = gen_barabasi_albert(n, 3, seed);
        let adj = build_adj(&g);
        let mut solver = Solver::new(Arc::clone(&g));

        let low_deg_seed = n - 17;
        let hub_seed = 0usize; // early BA vertex is a high-degree hub
        let k2_local = bfs_local_terminals(&adj, low_deg_seed, 2, 2);
        let k5_local = bfs_local_terminals(&adj, low_deg_seed, 5, 2);
        let k5_hub = bfs_local_terminals(&adj, hub_seed, 5, 3);
        let k10_local = bfs_local_terminals(&adj, low_deg_seed, 10, 2);
        let mut rng = Rng::new(seed ^ 0xABCD);
        let mut k5_random = Vec::with_capacity(5);
        while k5_random.len() < 5 {
            let v = rng.next_usize(n);
            if !k5_random.contains(&v) {
                k5_random.push(v);
            }
        }

        for (suffix, terms) in [
            ("k2_local", &k2_local),
            ("k5_local", &k5_local),
            ("k5_hub", &k5_hub),
            ("k10_local", &k10_local),
            ("k5_random", &k5_random),
        ] {
            let name = format!("{label}_{suffix}");
            if matches(&name) {
                let r = measure_case(
                    &name,
                    "barabasi_albert",
                    WeightRegime::Continuous.as_str(),
                    &g,
                    &mut solver,
                    terms,
                    samples_override,
                );
                print_result(&r, json_mode);
            }
        }
    }

    // 3. Multi-community clustered graph (64 clusters x 256 nodes = 16,384 nodes).
    {
        let clusters = 64usize;
        let cluster_size = 256usize;
        let g = gen_clustered(clusters, cluster_size, 301);
        let mut solver = Solver::new(Arc::clone(&g));

        let k2_intra = vec![10, 15];
        let k5_intra = vec![10, 17, 25, 42, 60];
        let k10_intra = vec![5, 12, 21, 33, 47, 58, 72, 91, 110, 135];
        let k5_two_comm = vec![10, 25, 42, cluster_size + 12, cluster_size + 30];
        let k5_five_comm = vec![
            10,
            12 * cluster_size + 10,
            25 * cluster_size + 10,
            39 * cluster_size + 10,
            53 * cluster_size + 10,
        ];

        for (name, terms) in [
            ("clustered_16k_k2_intra", &k2_intra),
            ("clustered_16k_k5_intra", &k5_intra),
            ("clustered_16k_k10_intra", &k10_intra),
            ("clustered_16k_k5_2comm", &k5_two_comm),
            ("clustered_16k_k5_5comm", &k5_five_comm),
        ] {
            if matches(name) {
                let r = measure_case(
                    name,
                    "clustered",
                    WeightRegime::Continuous.as_str(),
                    &g,
                    &mut solver,
                    terms,
                    samples_override,
                );
                print_result(&r, json_mode);
            }
        }
    }

    // 4. Weight-regime sensitivity on 16,384-node grid (5 localized terminals).
    {
        let side = 128usize;
        let c = side / 2;
        let center = c * side + c;
        let local_5 = vec![
            center,
            center + 1,
            center + side,
            center + side + 2,
            center + 2 * side + 1,
        ];
        for (idx, regime) in [
            WeightRegime::Continuous,
            WeightRegime::TiedInt,
            WeightRegime::ZeroMixed,
            WeightRegime::HeavyTail,
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("weights_16k_k5_{}", regime.as_str());
            if matches(&name) {
                let g = gen_grid(side, regime, 401 + idx as u64);
                let mut solver = Solver::new(Arc::clone(&g));
                let r = measure_case(
                    &name,
                    "grid",
                    regime.as_str(),
                    &g,
                    &mut solver,
                    &local_5,
                    samples_override,
                );
                print_result(&r, json_mode);
            }
        }
    }
}
