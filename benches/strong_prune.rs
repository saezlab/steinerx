use std::{
    hint::black_box,
    io::{self, BufWriter, Write},
    sync::Arc,
    time::Instant,
};

use steinerx::experimental::{Problem, score, strong_prune};
use steinerx::{Forest, Graph};

const GRAPH_NODES: usize = 65_536;
const WARMUPS: usize = 5;
const SAMPLES: usize = 31;
const CANDIDATES: [(&str, usize); 2] = [("small_candidate", 256), ("full_candidate", GRAPH_NODES)];

fn main() {
    let emit_workload = std::env::args_os().any(|arg| arg == "--emit-workload");
    // Cargo supplies this flag to a custom harness when measuring benchmarks.
    if !emit_workload && !std::env::args_os().any(|arg| arg == "--bench") {
        return;
    }

    let endpoints = (1..GRAPH_NODES)
        .map(|child| [(child - 1) / 2, child])
        .collect();
    let costs = (0..GRAPH_NODES - 1)
        .map(|edge| (1 + edge % 7) as f64)
        .collect();
    let graph = Arc::new(Graph::new(GRAPH_NODES, endpoints, costs).unwrap());
    let prizes: Vec<_> = (0..GRAPH_NODES)
        .map(|node| {
            if node % 29 == 0 {
                (15 + node % 13) as f64
            } else {
                0.0
            }
        })
        .collect();
    if emit_workload {
        write_workload(&graph, &prizes, BufWriter::new(io::stdout().lock())).unwrap();
        return;
    }

    let problem = Problem::tree(Arc::clone(&graph), prizes, None).unwrap();

    println!(
        "workload,graph_nodes,candidate_nodes,candidate_edges,warmups,samples,median_ns,p95_ns,objective"
    );
    for (name, num_nodes) in CANDIDATES {
        let candidate = Forest::new(
            Arc::clone(&graph),
            (0..num_nodes).collect(),
            (0..num_nodes - 1).collect(),
        )
        .unwrap();
        measure(name, &candidate, &problem);
    }
}

fn write_workload(graph: &Graph, prizes: &[f64], mut output: impl Write) -> io::Result<()> {
    writeln!(
        output,
        "{} {} {WARMUPS} {SAMPLES} {}",
        graph.num_nodes(),
        graph.endpoints().len(),
        CANDIDATES.len(),
    )?;
    for (&[u, v], &cost) in graph.endpoints().iter().zip(graph.edge_costs()) {
        writeln!(output, "{u} {v} {cost}")?;
    }
    for &prize in prizes {
        writeln!(output, "{prize}")?;
    }
    for (name, num_nodes) in CANDIDATES {
        writeln!(output, "{name} {num_nodes} {}", num_nodes - 1)?;
        for node in 0..num_nodes {
            writeln!(output, "{node}")?;
        }
        for edge in 0..num_nodes - 1 {
            writeln!(output, "{edge}")?;
        }
    }
    output.flush()
}

fn measure(name: &str, candidate: &Forest, problem: &Problem) {
    let mut times = Vec::with_capacity(SAMPLES);
    for sample in 0..WARMUPS + SAMPLES {
        let start = Instant::now();
        let result = black_box(strong_prune(black_box(candidate), black_box(problem)).unwrap());
        let elapsed = start.elapsed().as_nanos();
        drop(result);
        if sample >= WARMUPS {
            times.push(elapsed);
        }
    }

    times.sort_unstable();
    let median = times[SAMPLES / 2];
    let p95 = times[(95 * SAMPLES).div_ceil(100) - 1];
    let objective = score(&strong_prune(candidate, problem).unwrap(), problem).unwrap();
    println!(
        "{name},{},{},{},{WARMUPS},{SAMPLES},{median},{p95},{objective}",
        candidate.graph().num_nodes(),
        candidate.node_indices().len(),
        candidate.edge_indices().len(),
    );
}
