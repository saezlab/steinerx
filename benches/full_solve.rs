use std::{
    fs::File,
    hint::black_box,
    io::{self, BufReader, Read},
    sync::Arc,
    time::Instant,
};

use steinerx::experimental::{Problem, solve};
use steinerx::{Forest, Graph, Pruning, Solver};

fn parse_pruning(s: &str) -> Option<Pruning> {
    match s {
        "strong" => Some(Pruning::Strong),
        "gw" => Some(Pruning::Gw),
        _ => None,
    }
}

fn pruning_as_str(pruning: Pruning) -> &'static str {
    match pruning {
        Pruning::Strong => "strong",
        Pruning::Gw => "gw",
    }
}

#[cfg(all(
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux")
))]
fn get_peak_rss_kb() -> i64 {
    #[repr(C)]
    struct RusageBuf {
        // Validated 64-bit macOS / Linux `struct rusage` layout:
        // ru_utime (16B) + ru_stime (16B) + ru_maxrss (8B at offset 32) + padding.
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

#[cfg(not(all(
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux")
)))]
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
    let problem = if let Some(req) = required_node {
        Problem::tree(graph, prizes, Some(req)).unwrap()
    } else if num_trees == 1 {
        Problem::tree(graph, prizes, None).unwrap()
    } else {
        Problem::forest(graph, prizes, num_trees).unwrap()
    };
    let sol = solve(&problem, pruning).unwrap();
    let objective = sol.objective();
    (sol.into_forest(), objective)
}

struct WorkloadCase {
    name: String,
    num_nodes: usize,
    num_edges: usize,
    num_queries: usize,
    warmups: usize,
    samples: usize,
    root: isize,
    num_trees: usize,
    input_pruning: Pruning,
    endpoints: Vec<[usize; 2]>,
    costs: Vec<f64>,
    prize_vectors: Vec<Vec<f64>>,
}

fn read_u32_le<R: Read>(reader: &mut R) -> u32 {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .expect("unexpected EOF reading u32");
    u32::from_le_bytes(buf)
}

fn read_i32_le<R: Read>(reader: &mut R) -> i32 {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .expect("unexpected EOF reading i32");
    i32::from_le_bytes(buf)
}

fn read_f64_vec_le<R: Read>(reader: &mut R, len: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(len);
    const CHUNK: usize = 4096;
    let mut buf = vec![0u8; CHUNK * 8];
    let mut remaining = len;
    while remaining > 0 {
        let count = remaining.min(CHUNK);
        let slice = &mut buf[..count * 8];
        reader
            .read_exact(slice)
            .expect("unexpected EOF reading f64 array");
        #[allow(clippy::chunks_exact_to_as_chunks)]
        for chunk in slice.chunks_exact(8) {
            out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }
        remaining -= count;
    }
    out
}

fn read_case_binary<R: Read>(reader: &mut R) -> WorkloadCase {
    let name_len = read_u32_le(reader) as usize;
    let mut name_bytes = vec![0u8; name_len];
    reader
        .read_exact(&mut name_bytes)
        .expect("unexpected EOF reading name");
    let name = String::from_utf8(name_bytes).expect("invalid UTF-8 workload name");

    let num_nodes = read_u32_le(reader) as usize;
    let num_edges = read_u32_le(reader) as usize;
    let num_queries = read_u32_le(reader) as usize;
    let warmups = read_u32_le(reader) as usize;
    let samples = read_u32_le(reader) as usize;
    let root = read_i32_le(reader) as isize;
    let num_trees = read_u32_le(reader) as usize;
    let pruning_code = read_u32_le(reader);
    let input_pruning = match pruning_code {
        0 => Pruning::Strong,
        1 => Pruning::Gw,
        _ => panic!("invalid binary pruning code {pruning_code}"),
    };

    let mut endpoints = Vec::with_capacity(num_edges);
    const EDGE_CHUNK: usize = 4096;
    let mut edge_buf = vec![0u8; EDGE_CHUNK * 8];
    let mut remaining_edges = num_edges;
    while remaining_edges > 0 {
        let count = remaining_edges.min(EDGE_CHUNK);
        let slice = &mut edge_buf[..count * 8];
        reader
            .read_exact(slice)
            .expect("unexpected EOF reading edges");
        #[allow(clippy::chunks_exact_to_as_chunks)]
        for chunk in slice.chunks_exact(8) {
            let u = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as usize;
            let v = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
            endpoints.push([u, v]);
        }
        remaining_edges -= count;
    }

    let costs = read_f64_vec_le(reader, num_edges);
    let mut prize_vectors = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        prize_vectors.push(read_f64_vec_le(reader, num_nodes));
    }

    WorkloadCase {
        name,
        num_nodes,
        num_edges,
        num_queries,
        warmups,
        samples,
        root,
        num_trees,
        input_pruning,
        endpoints,
        costs,
        prize_vectors,
    }
}

fn read_case_text<'a>(tokens: &mut impl Iterator<Item = &'a str>) -> WorkloadCase {
    let name = tokens.next().expect("missing workload name").to_string();
    let num_nodes: usize = tokens.next().unwrap().parse().unwrap();
    let num_edges: usize = tokens.next().unwrap().parse().unwrap();
    let num_queries: usize = tokens.next().unwrap().parse().unwrap();
    let warmups: usize = tokens.next().unwrap().parse().unwrap();
    let samples: usize = tokens.next().unwrap().parse().unwrap();
    let root: isize = tokens.next().unwrap().parse().unwrap();
    let num_trees: usize = tokens.next().unwrap().parse().unwrap();
    let input_pruning = parse_pruning(tokens.next().unwrap()).expect("invalid pruning mode");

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

    WorkloadCase {
        name,
        num_nodes,
        num_edges,
        num_queries,
        warmups,
        samples,
        root,
        num_trees,
        input_pruning,
        endpoints,
        costs,
        prize_vectors,
    }
}

fn format_sorted_ids(ids: &[usize]) -> String {
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    let mut out = String::new();
    for (i, id) in sorted.into_iter().enumerate() {
        if i > 0 {
            out.push(';');
        }
        use std::fmt::Write as _;
        let _ = write!(out, "{id}");
    }
    out
}

fn format_multi_query_ids(all_ids: &[Vec<usize>]) -> String {
    let mut out = String::new();
    for (q, ids) in all_ids.iter().enumerate() {
        if q > 0 {
            out.push('|');
        }
        out.push_str(&format_sorted_ids(ids));
    }
    out
}

fn solve_with_workspace(
    solver: &mut Solver,
    dense_prizes: &[f64],
    sparse_prizes: Option<&[(usize, f64)]>,
    root: isize,
    num_trees: usize,
    pruning: Pruning,
) -> (Forest, f64) {
    let required_node = if root >= 0 { Some(root as usize) } else { None };
    let sol = match (sparse_prizes, required_node, num_trees) {
        (Some(sp), Some(req), _) => solver
            .prize_collecting_tree_sparse(sp, Some(req), pruning)
            .unwrap(),
        (Some(sp), None, 1) => solver
            .prize_collecting_tree_sparse(sp, None, pruning)
            .unwrap(),
        (Some(sp), None, k) => solver
            .prize_collecting_forest_sparse(sp, k, pruning)
            .unwrap(),
        (None, Some(req), _) => solver
            .prize_collecting_tree(dense_prizes, Some(req), pruning)
            .unwrap(),
        (None, None, 1) => solver
            .prize_collecting_tree(dense_prizes, None, pruning)
            .unwrap(),
        (None, None, k) => solver
            .prize_collecting_forest(dense_prizes, k, pruning)
            .unwrap(),
    };
    let objective = sol.objective();
    (sol.into_forest(), objective)
}

fn extract_sparse_if_sparse(prizes: &[f64]) -> Option<Vec<(usize, f64)>> {
    let limit = prizes.len() / 4;
    let mut out = Vec::new();
    for (node, &p) in prizes.iter().enumerate() {
        if p > 0.0 {
            if out.len() >= limit {
                return None;
            }
            out.push((node, p));
        }
    }
    Some(out)
}

fn run_case(
    case: WorkloadCase,
    cli_pruning: Option<Pruning>,
    cold_samples: usize,
    emit_ids: bool,
    use_solver: bool,
) {
    let WorkloadCase {
        name,
        num_nodes,
        num_edges,
        num_queries,
        warmups,
        samples,
        root,
        num_trees,
        input_pruning,
        endpoints,
        costs,
        prize_vectors,
    } = case;
    let pruning = cli_pruning.unwrap_or(input_pruning);
    let sparse_vectors: Vec<Option<Vec<(usize, f64)>>> = if use_solver {
        prize_vectors
            .iter()
            .map(|pz| extract_sparse_if_sparse(pz))
            .collect()
    } else {
        Vec::new()
    };

    // Measure Graph::new prep time, first solve (including lazy CSR construction
    // and Solver workspace init when `--solver` is enabled), cold single-solve
    // latency, and actual end-to-end fresh batch latency when requested.
    let (graph_prep_ns, first_solve_ns, cold_median_ns, batch_end_to_end_ns) = if cold_samples > 0 {
        let mut prep_times = Vec::with_capacity(cold_samples);
        let mut first_solve_times = Vec::with_capacity(cold_samples);
        let mut cold_times = Vec::with_capacity(cold_samples);
        for _ in 0..cold_samples {
            let ep = endpoints.clone();
            let cs = costs.clone();
            let t_start = Instant::now();
            let g = Arc::new(black_box(Graph::new(num_nodes, ep, cs).unwrap()));
            let t_prep = t_start.elapsed().as_nanos() as u64;
            let t_solve_start = Instant::now();
            if use_solver {
                let mut solver = Solver::new(Arc::clone(&g));
                let out = black_box(solve_with_workspace(
                    &mut solver,
                    &prize_vectors[0],
                    sparse_vectors[0].as_deref(),
                    root,
                    num_trees,
                    pruning,
                ));
                drop(out);
            } else {
                let pz = prize_vectors[0].clone();
                let out = black_box(solve_once(Arc::clone(&g), pz, root, num_trees, pruning));
                drop(out);
            }
            let t_first = t_solve_start.elapsed().as_nanos() as u64;
            drop(g);
            let t_cold = t_start.elapsed().as_nanos() as u64;
            prep_times.push(t_prep);
            first_solve_times.push(t_first);
            cold_times.push(t_cold);
        }
        prep_times.sort_unstable();
        first_solve_times.sort_unstable();
        cold_times.sort_unstable();

        // Actual end-to-end fresh batch: Graph::new (+ Solver::new) + solving all
        // `samples` queries from scratch (query 0 pays lazy CSR build).
        let ep = endpoints.clone();
        let cs = costs.clone();
        let batch_ns = if use_solver {
            let t_batch = Instant::now();
            {
                let g = Arc::new(black_box(Graph::new(num_nodes, ep, cs).unwrap()));
                let mut solver = Solver::new(g);
                for i in 0..samples {
                    let q = i % num_queries;
                    let out = black_box(solve_with_workspace(
                        &mut solver,
                        &prize_vectors[q],
                        sparse_vectors[q].as_deref(),
                        root,
                        num_trees,
                        pruning,
                    ));
                    drop(out);
                }
            }
            t_batch.elapsed().as_nanos() as u64
        } else {
            let batch_prizes: Vec<Vec<f64>> = (0..samples)
                .map(|i| prize_vectors[i % num_queries].clone())
                .collect();
            let t_batch = Instant::now();
            {
                let g = Arc::new(black_box(Graph::new(num_nodes, ep, cs).unwrap()));
                for pz in batch_prizes {
                    let out = black_box(solve_once(Arc::clone(&g), pz, root, num_trees, pruning));
                    drop(out);
                }
            }
            t_batch.elapsed().as_nanos() as u64
        };

        (
            prep_times[cold_samples / 2],
            first_solve_times[cold_samples / 2],
            cold_times[cold_samples / 2],
            batch_ns,
        )
    } else {
        (0u64, 0u64, 0u64, 0u64)
    };

    // Build shared Arc<Graph> (and reusable Solver if requested) once and measure warm solves.
    let graph = Arc::new(Graph::new(num_nodes, endpoints, costs).unwrap());
    let mut reusable_solver = use_solver.then(|| Solver::new(Arc::clone(&graph)));
    let mut timings_ns = Vec::with_capacity(samples);
    let mut total_ns: u128 = 0;
    let mut q0_result: Option<(Forest, f64)> = None;
    let mut all_query_ids: Vec<Option<(Vec<usize>, Vec<usize>)>> = if emit_ids {
        vec![None; num_queries]
    } else {
        Vec::new()
    };

    for iter in 0..(warmups + samples) {
        let q = iter % num_queries;
        let save_q0 = iter >= warmups && q == 0 && q0_result.is_none();
        let save_ids = emit_ids && iter >= warmups && all_query_ids[q].is_none();
        let result = if let Some(solver) = reusable_solver.as_mut() {
            let start = Instant::now();
            let result = black_box(solve_with_workspace(
                solver,
                &prize_vectors[q],
                sparse_vectors[q].as_deref(),
                root,
                num_trees,
                pruning,
            ));
            if !save_q0 && !save_ids {
                drop(result);
                let elapsed = start.elapsed().as_nanos();
                if iter >= warmups {
                    timings_ns.push(elapsed as u64);
                    total_ns += elapsed;
                }
                continue;
            }
            let elapsed = start.elapsed().as_nanos();
            timings_ns.push(elapsed as u64);
            total_ns += elapsed;
            result
        } else {
            let prizes = prize_vectors[q].clone();
            let g = Arc::clone(&graph);
            let start = Instant::now();
            let result = black_box(solve_once(g, prizes, root, num_trees, pruning));
            if !save_q0 && !save_ids {
                drop(result);
                let elapsed = start.elapsed().as_nanos();
                if iter >= warmups {
                    timings_ns.push(elapsed as u64);
                    total_ns += elapsed;
                }
                continue;
            }
            let elapsed = start.elapsed().as_nanos();
            timings_ns.push(elapsed as u64);
            total_ns += elapsed;
            result
        };
        if save_ids {
            all_query_ids[q] = Some((
                result.0.node_indices().to_vec(),
                result.0.edge_indices().to_vec(),
            ));
        }
        if save_q0 {
            q0_result = Some(result);
        }
    }

    if emit_ids {
        for (q, slot) in all_query_ids.iter_mut().enumerate() {
            if slot.is_none() {
                let (forest, obj) = if let Some(solver) = reusable_solver.as_mut() {
                    solve_with_workspace(
                        solver,
                        &prize_vectors[q],
                        sparse_vectors[q].as_deref(),
                        root,
                        num_trees,
                        pruning,
                    )
                } else {
                    solve_once(
                        Arc::clone(&graph),
                        prize_vectors[q].clone(),
                        root,
                        num_trees,
                        pruning,
                    )
                };
                *slot = Some((
                    forest.node_indices().to_vec(),
                    forest.edge_indices().to_vec(),
                ));
                if q == 0 && q0_result.is_none() {
                    q0_result = Some((forest, obj));
                }
            }
        }
    }

    let (feas_forest, objective) = q0_result.unwrap_or_else(|| {
        if let Some(solver) = reusable_solver.as_mut() {
            solve_with_workspace(
                solver,
                &prize_vectors[0],
                sparse_vectors[0].as_deref(),
                root,
                num_trees,
                pruning,
            )
        } else {
            solve_once(
                Arc::clone(&graph),
                prize_vectors[0].clone(),
                root,
                num_trees,
                pruning,
            )
        }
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

    if emit_ids {
        let mut all_nodes = Vec::with_capacity(num_queries);
        let mut all_edges = Vec::with_capacity(num_queries);
        for slot in all_query_ids {
            let (n_ids, e_ids) = slot.expect("all queries must be captured when --emit-ids is set");
            all_nodes.push(n_ids);
            all_edges.push(e_ids);
        }
        let node_ids = format_multi_query_ids(&all_nodes);
        let edge_ids = format_multi_query_ids(&all_edges);
        println!(
            "{name},{},{num_nodes},{num_edges},{num_queries},{root},{num_trees},{warmups},{samples},\
             {graph_prep_ns},{first_solve_ns},{cold_median_ns},{batch_end_to_end_ns},\
             {median_ns},{p95_ns},{throughput_qps:.10},\
             {peak_rss_kb},{node_count},{edge_count},{component_count},{has_required_node},{objective},\
             {node_ids},{edge_ids}",
            pruning_as_str(pruning)
        );
    } else {
        println!(
            "{name},{},{num_nodes},{num_edges},{num_queries},{root},{num_trees},{warmups},{samples},\
             {graph_prep_ns},{first_solve_ns},{cold_median_ns},{batch_end_to_end_ns},\
             {median_ns},{p95_ns},{throughput_qps:.10},\
             {peak_rss_kb},{node_count},{edge_count},{component_count},{has_required_node},{objective}",
            pruning_as_str(pruning)
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if !args.iter().any(|a| a == "--bench") {
        return;
    }

    let mut cli_pruning: Option<Pruning> = None;
    let mut input_bin: Option<String> = None;
    let mut cold_samples: usize = 5;
    let mut emit_ids = false;
    let mut use_solver = false;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--pruning" {
            i += 1;
            let val = args.get(i).expect("missing value for --pruning");
            cli_pruning = Some(parse_pruning(val).expect("unsupported pruning mode"));
        } else if args[i] == "--input-bin" {
            i += 1;
            let val = args.get(i).expect("missing value for --input-bin");
            input_bin = Some(val.clone());
        } else if args[i] == "--cold-samples" {
            i += 1;
            let val = args.get(i).expect("missing value for --cold-samples");
            cold_samples = val.parse().expect("invalid --cold-samples value");
        } else if args[i] == "--emit-ids" {
            emit_ids = true;
        } else if args[i] == "--solver" {
            use_solver = true;
        }
        i += 1;
    }

    if emit_ids {
        println!(
            "workload,pruning,nodes,edges,prize_vectors,root,num_trees,warmups,samples,\
             graph_prep_ns,first_solve_ns,cold_median_ns,batch_end_to_end_ns,\
             median_ns,p95_ns,repeated_throughput_qps,\
             peak_rss_kb,node_count,edge_count,component_count,has_required_node,objective,\
             node_ids,edge_ids"
        );
    } else {
        println!(
            "workload,pruning,nodes,edges,prize_vectors,root,num_trees,warmups,samples,\
             graph_prep_ns,first_solve_ns,cold_median_ns,batch_end_to_end_ns,\
             median_ns,p95_ns,repeated_throughput_qps,\
             peak_rss_kb,node_count,edge_count,component_count,has_required_node,objective"
        );
    }

    if let Some(path) = input_bin {
        let file = File::open(&path).expect("failed to open binary fixture");
        let mut reader = BufReader::new(file);
        let mut magic = [0u8; 8];
        reader
            .read_exact(&mut magic)
            .expect("failed to read binary magic");
        assert_eq!(&magic, b"SXBENCH1", "invalid binary fixture magic");
        let num_cases = read_u32_le(&mut reader) as usize;
        for c in 0..num_cases {
            let case = read_case_binary(&mut reader);
            if c + 1 == num_cases {
                drop(reader);
                run_case(case, cli_pruning, cold_samples, emit_ids, use_solver);
                return;
            }
            run_case(case, cli_pruning, cold_samples, emit_ids, use_solver);
        }
    } else {
        let mut input = String::new();
        io::stdin().read_to_string(&mut input).unwrap();
        let mut tokens = input.split_whitespace();
        let num_cases: usize = tokens
            .next()
            .expect("missing num_cases")
            .parse()
            .expect("invalid num_cases");
        for _ in 0..num_cases {
            let case = read_case_text(&mut tokens);
            run_case(case, cli_pruning, cold_samples, emit_ids, use_solver);
        }
    }
}
