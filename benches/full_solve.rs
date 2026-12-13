use std::{
    hint::black_box,
    io::{self, Read},
    sync::Arc,
    time::Instant,
};

use steinerx::{
    Forest, Graph, Problem, grow_moats, gw_prune, prize_collecting_forest, prize_collecting_tree,
    score,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pruning {
    Strong,
    Gw,
}

impl Pruning {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "strong" => Some(Self::Strong),
            "gw" => Some(Self::Gw),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Strong => "strong",
            Self::Gw => "gw",
        }
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
fn get_peak_rss_kb() -> i64 {
    #[repr(C)]
    struct RusageBuf {
        // ru_utime (16B) + ru_stime (16B) + ru_maxrss (8B at offset 32) + padding
        words: [i64; 32],
    }

    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut RusageBuf) -> i32;
    }

    const RUSAGE_SELF: i32 = 0;
    let mut usage = RusageBuf { words: [0; 32] };
    let rc = unsafe { getrusage(RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return -1;
    }
    let raw = usage.words[4];
    if cfg!(target_os = "macos") {
        raw / 1024
    } else {
        raw
    }
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
fn get_peak_rss_kb() -> i64 {
    -1
}

fn solve_once(
    graph: Arc<Graph>,
    prizes: Vec<f64>,
    root: isize,
    num_trees: usize,
    pruning: Pruning,
) -> (Forest, f64) {
    let required_node = if root >= 0 { Some(root as usize) } else { None };
    match pruning {
        Pruning::Strong => {
            let sol = if let Some(req) = required_node {
                prize_collecting_tree(graph, prizes, Some(req)).unwrap()
            } else if num_trees == 1 {
                prize_collecting_tree(graph, prizes, None).unwrap()
            } else {
                prize_collecting_forest(graph, prizes, num_trees).unwrap()
            };
            let objective = sol.objective();
            (sol.into_forest(), objective)
        }
        Pruning::Gw => {
            let problem = if let Some(req) = required_node {
                Problem::tree(graph, prizes, Some(req)).unwrap()
            } else if num_trees == 1 {
                Problem::tree(graph, prizes, None).unwrap()
            } else {
                Problem::forest(graph, prizes, num_trees).unwrap()
            };
            let growth = grow_moats(&problem).unwrap();
            let forest = gw_prune(&growth).unwrap();
            let objective = score(&forest, &problem).unwrap();
            (forest, objective)
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if !args.iter().any(|a| a == "--bench") {
        return;
    }

    let mut cli_pruning: Option<Pruning> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--pruning" {
            i += 1;
            let val = args.get(i).expect("missing value for --pruning");
            cli_pruning = Some(Pruning::parse(val).expect("unsupported pruning mode"));
        }
        i += 1;
    }

    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut tokens = input.split_whitespace();

    let num_cases: usize = tokens
        .next()
        .expect("missing num_cases")
        .parse()
        .expect("invalid num_cases");

    println!(
        "workload,pruning,nodes,edges,prize_vectors,root,num_trees,warmups,samples,\
         graph_prep_ns,cold_median_ns,median_ns,p95_ns,repeated_throughput_qps,\
         peak_rss_kb,node_count,edge_count,component_count,has_required_node,objective"
    );

    for _ in 0..num_cases {
        let name = tokens.next().expect("missing workload name");
        let num_nodes: usize = tokens.next().unwrap().parse().unwrap();
        let num_edges: usize = tokens.next().unwrap().parse().unwrap();
        let num_queries: usize = tokens.next().unwrap().parse().unwrap();
        let warmups: usize = tokens.next().unwrap().parse().unwrap();
        let samples: usize = tokens.next().unwrap().parse().unwrap();
        let root: isize = tokens.next().unwrap().parse().unwrap();
        let num_trees: usize = tokens.next().unwrap().parse().unwrap();
        let input_pruning = Pruning::parse(tokens.next().unwrap()).expect("invalid pruning mode");
        let pruning = cli_pruning.unwrap_or(input_pruning);

        let mut endpoints = Vec::with_capacity(num_edges);
        let mut costs = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            let u: usize = tokens.next().unwrap().parse().unwrap();
            let v: usize = tokens.next().unwrap().parse().unwrap();
            let c: f64 = tokens.next().unwrap().parse().unwrap();
            endpoints.push([u, v]);
            costs.push(c);
        }

        let mut prize_vectors = Vec::with_capacity(num_queries);
        for _ in 0..num_queries {
            let mut prizes = Vec::with_capacity(num_nodes);
            for _ in 0..num_nodes {
                prizes.push(tokens.next().unwrap().parse().unwrap());
            }
            prize_vectors.push(prizes);
        }

        // Measure Graph::new prep time separately.
        let prep_samples = 5usize;
        let mut prep_times = Vec::with_capacity(prep_samples);
        for _ in 0..prep_samples {
            let ep = endpoints.clone();
            let cs = costs.clone();
            let start = Instant::now();
            let g = black_box(Graph::new(num_nodes, ep, cs).unwrap());
            prep_times.push(start.elapsed().as_nanos() as u64);
            drop(g);
        }
        prep_times.sort_unstable();
        let graph_prep_ns = prep_times[prep_samples / 2];

        // Measure cold single-solve latency (Graph::new + solve on query 0 + drop).
        let cold_samples = 5usize;
        let mut cold_times = Vec::with_capacity(cold_samples);
        for _ in 0..cold_samples {
            let ep = endpoints.clone();
            let cs = costs.clone();
            let pz = prize_vectors[0].clone();
            let start = Instant::now();
            {
                let g = Arc::new(Graph::new(num_nodes, ep, cs).unwrap());
                let out = black_box(solve_once(g, pz, root, num_trees, pruning));
                drop(out);
            }
            cold_times.push(start.elapsed().as_nanos() as u64);
        }
        cold_times.sort_unstable();
        let cold_median_ns = cold_times[cold_samples / 2];

        // Build shared Arc<Graph> once and measure warm / repeated solves.
        let graph = Arc::new(Graph::new(num_nodes, endpoints, costs).unwrap());
        let mut timings_ns = Vec::with_capacity(samples);
        let mut total_ns: u128 = 0;
        let mut q0_result: Option<(Forest, f64)> = None;

        for iter in 0..(warmups + samples) {
            let q = iter % num_queries;
            let prizes = prize_vectors[q].clone();
            let g = Arc::clone(&graph);
            let save_q0 = iter >= warmups && q == 0 && q0_result.is_none();
            let start = Instant::now();
            let result = black_box(solve_once(g, prizes, root, num_trees, pruning));
            if !save_q0 {
                drop(result);
                let elapsed = start.elapsed().as_nanos();
                if iter >= warmups {
                    timings_ns.push(elapsed as u64);
                    total_ns += elapsed;
                }
            } else {
                let elapsed = start.elapsed().as_nanos();
                timings_ns.push(elapsed as u64);
                total_ns += elapsed;
                q0_result = Some(result);
            }
        }

        let (feas_forest, objective) = q0_result.unwrap_or_else(|| {
            solve_once(
                Arc::clone(&graph),
                prize_vectors[0].clone(),
                root,
                num_trees,
                pruning,
            )
        });
        let node_count = feas_forest.node_indices().len();
        let edge_count = feas_forest.edge_indices().len();
        let component_count = feas_forest.num_components();
        let has_required_node = if root >= 0 {
            feas_forest.node_indices().contains(&(root as usize))
        } else {
            true
        };

        let peak_rss_kb = get_peak_rss_kb();
        timings_ns.sort_unstable();
        let median_ns = timings_ns[samples / 2];
        let p95_ns = timings_ns[(95 * samples).div_ceil(100) - 1];
        let throughput_qps = if total_ns > 0 {
            (samples as f64) * 1e9 / (total_ns as f64)
        } else {
            0.0
        };

        println!(
            "{name},{},{num_nodes},{num_edges},{num_queries},{root},{num_trees},{warmups},{samples},\
             {graph_prep_ns},{cold_median_ns},{median_ns},{p95_ns},{throughput_qps:.10},\
             {peak_rss_kb},{node_count},{edge_count},{component_count},{has_required_node},{objective}",
            pruning.as_str()
        );
    }
}
