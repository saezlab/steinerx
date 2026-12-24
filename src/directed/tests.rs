use std::sync::Arc;

use super::{
    Arborescence, ArborescenceError, DirectedProblem, DirectedProblemError, DirectedPruneError,
    DirectedScoreError, RootSpec, directed_strong_prune, score_directed,
};
use crate::{
    DiGraph, Graph, Orientation, ShortestPathError, directed_multi_source_distances,
    forest::NonnegExactSum, multi_source_distances,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn reverse_digraph(graph: &DiGraph) -> Arc<DiGraph> {
    let rev_endpoints: Vec<[usize; 2]> = graph.endpoints().iter().map(|&[u, v]| [v, u]).collect();
    Arc::new(
        DiGraph::new(
            graph.num_nodes(),
            rev_endpoints,
            graph.edge_costs().to_vec(),
        )
        .unwrap(),
    )
}

fn exact_objective_sum(
    graph: &DiGraph,
    prizes: &[f64],
    node_mask: u32,
    edge_indices: &[usize],
) -> NonnegExactSum {
    let mut sum = NonnegExactSum::new();
    for (v, &prize) in prizes.iter().enumerate() {
        if (node_mask & (1u32 << v)) == 0 {
            sum.add(prize);
        }
    }
    for &arc in edge_indices {
        sum.add(graph.edge_cost(arc));
    }
    sum
}

/// Brute-force oracle over all feasible sub-arborescences of `candidate` ($|V_H| \le 12$).
/// Returns `None` iff no feasible sub-arborescence exists (e.g. `NoValidRoot`).
fn brute_force_best_sub_arborescence(
    candidate: &Arborescence,
    problem: &DirectedProblem,
) -> Option<(NonnegExactSum, usize)> {
    let nodes = candidate.node_indices();
    let edges = candidate.edge_indices();
    let k = nodes.len();
    assert!(k <= 12, "brute-force oracle expects small candidate trees");

    let graph = candidate.graph();
    let orientation = candidate.orientation();

    // Precompute local (parent, child, arc_id) for each edge of `candidate`.
    let mut tree_edges: Vec<(usize, usize, usize)> = Vec::with_capacity(edges.len());
    for &arc in edges {
        let [u, v] = graph.edge_endpoints(arc);
        let lu = nodes.binary_search(&u).unwrap();
        let lv = nodes.binary_search(&v).unwrap();
        let (p, c) = match orientation {
            Orientation::Out => (lu, lv),
            Orientation::In => (lv, lu),
        };
        tree_edges.push((p, c, arc));
    }

    let mut req_local_mask = 0u32;
    for &t in problem.required_terminals() {
        let lt = nodes.binary_search(&t).ok()?;
        req_local_mask |= 1u32 << lt;
    }

    let mut best: Option<(NonnegExactSum, usize)> = None;
    let total_subsets = 1usize << tree_edges.len();

    for root_local in 0..k {
        let global_root = nodes[root_local];
        if !problem.root_contains(global_root) {
            continue;
        }
        // Build adjacency list from each subset of edges and test whether it forms
        // a connected sub-arborescence rooted at `root_local`.
        for mask in 0..total_subsets {
            let mut visited = 1u32 << root_local;
            let mut chosen_arcs = Vec::new();
            let mut edge_count = 0usize;
            let mut valid = true;

            // Iteratively expand reachable vertices from `root_local` along chosen edges.
            loop {
                let mut progressed = false;
                for (i, &(p, c, arc)) in tree_edges.iter().enumerate() {
                    if (mask & (1usize << i)) != 0
                        && (visited & (1u32 << p)) != 0
                        && (visited & (1u32 << c)) == 0
                    {
                        visited |= 1u32 << c;
                        chosen_arcs.push(arc);
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
            }
            for i in 0..tree_edges.len() {
                if (mask & (1usize << i)) != 0 {
                    edge_count += 1;
                }
            }
            // Every chosen edge must be reachable from `root_local` (connected sub-arborescence).
            if chosen_arcs.len() != edge_count {
                valid = false;
            }
            if !valid || (visited & req_local_mask) != req_local_mask {
                continue;
            }

            let mut global_mask = 0u32;
            for (local_i, &global_node) in nodes.iter().enumerate() {
                if (visited & (1u32 << local_i)) != 0 {
                    global_mask |= 1u32 << global_node;
                }
            }
            let obj = exact_objective_sum(graph, problem.prizes(), global_mask, &chosen_arcs);
            let better = match &best {
                None => true,
                Some((best_obj, best_root)) => match obj.cmp_exact(best_obj) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Equal => global_root < *best_root,
                    std::cmp::Ordering::Greater => false,
                },
            };
            if better {
                best = Some((obj, global_root));
            }
        }
    }
    best
}

#[test]
fn arborescence_validation_covers_all_invariants_and_errors() {
    let g = Arc::new(
        DiGraph::new(
            4,
            vec![
                [0, 1], // 0
                [1, 2], // 1
                [2, 1], // 2 (forms cycle with 1)
                [0, 2], // 3
                [1, 1], // 4 (self-loop)
                [1, 0], // 5 (enters 0)
                [0, 1], // 6 (parallel arc)
            ],
            vec![1.0, 2.0, 1.5, 3.0, 0.0, 1.0, 0.5],
        )
        .unwrap(),
    );

    // Valid Out arborescence with unsorted nodes & parallel arc 6.
    let arb = Arborescence::new(
        Arc::clone(&g),
        0,
        Orientation::Out,
        vec![2, 0, 1],
        vec![1, 6],
    )
    .unwrap();
    assert_eq!(arb.root(), 0);
    assert_eq!(arb.orientation(), Orientation::Out);
    assert_eq!(arb.node_indices(), &[0, 1, 2]);
    assert_eq!(arb.edge_indices(), &[1, 6]);

    // Valid In arborescence: 0 -> 1, 2 -> 1 rooted at 1.
    let in_arb = Arborescence::new(
        Arc::clone(&g),
        1,
        Orientation::In,
        vec![0, 1, 2],
        vec![0, 2],
    )
    .unwrap();
    assert_eq!(in_arb.root(), 1);
    assert_eq!(in_arb.orientation(), Orientation::In);

    // Valid singleton arborescence.
    let single = Arborescence::new(Arc::clone(&g), 3, Orientation::Out, vec![3], vec![]).unwrap();
    assert_eq!(single.node_indices(), &[3]);
    assert!(single.edge_indices().is_empty());

    // Error variants.
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 4, Orientation::Out, vec![0], vec![]).unwrap_err(),
        ArborescenceError::UnknownNode(4)
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::Out, vec![0, 5], vec![]).unwrap_err(),
        ArborescenceError::UnknownNode(5)
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::Out, vec![0, 0], vec![]).unwrap_err(),
        ArborescenceError::DuplicateNode(0)
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::Out, vec![1], vec![]).unwrap_err(),
        ArborescenceError::MissingRoot(0)
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::Out, vec![0, 1], vec![99]).unwrap_err(),
        ArborescenceError::UnknownEdge(99)
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::Out, vec![0, 1], vec![0, 0]).unwrap_err(),
        ArborescenceError::DuplicateEdge(0)
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 1, Orientation::Out, vec![1], vec![4]).unwrap_err(),
        ArborescenceError::SelfLoop {
            edge_index: 4,
            node: 1
        }
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::Out, vec![0, 1], vec![1]).unwrap_err(),
        ArborescenceError::MissingEndpoint {
            edge_index: 1,
            endpoint: 2
        }
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::Out, vec![0, 1], vec![5]).unwrap_err(),
        ArborescenceError::InvalidRootDegree {
            root: 0,
            edge_index: 5
        }
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::In, vec![0, 1], vec![0]).unwrap_err(),
        ArborescenceError::InvalidRootDegree {
            root: 0,
            edge_index: 0
        }
    );
    assert_eq!(
        Arborescence::new(
            Arc::clone(&g),
            0,
            Orientation::Out,
            vec![0, 1, 2],
            vec![0, 6]
        )
        .unwrap_err(),
        ArborescenceError::MultipleParents {
            node: 1,
            edge_index: 6
        }
    );
    assert_eq!(
        Arborescence::new(Arc::clone(&g), 0, Orientation::Out, vec![0, 1, 2], vec![0]).unwrap_err(),
        ArborescenceError::InvalidEdgeCount {
            num_nodes: 3,
            num_edges: 1
        }
    );
    // Disconnected cycle: root=0 isolated, 1->2 and 2->1 (every non-root has in-degree 1!).
    assert!(matches!(
        Arborescence::new(
            Arc::clone(&g),
            0,
            Orientation::Out,
            vec![0, 1, 2],
            vec![1, 2]
        ),
        Err(ArborescenceError::Cycle { node: 1 | 2 })
    ));
}

#[test]
fn directed_problem_validation_and_canonicalization() {
    let empty = Arc::new(DiGraph::new(0, vec![], vec![]).unwrap());
    assert_eq!(
        DirectedProblem::new(empty, vec![], vec![], RootSpec::Any, Orientation::Out).unwrap_err(),
        DirectedProblemError::EmptyGraph
    );

    let g = Arc::new(DiGraph::new(3, vec![[0, 1], [1, 2]], vec![1.0, 2.0]).unwrap());
    assert_eq!(
        DirectedProblem::new(
            Arc::clone(&g),
            vec![1.0, 2.0],
            vec![],
            RootSpec::Any,
            Orientation::Out
        )
        .unwrap_err(),
        DirectedProblemError::PrizeLengthMismatch {
            expected: 3,
            actual: 2
        }
    );
    assert!(matches!(
        DirectedProblem::new(
            Arc::clone(&g),
            vec![0.0, -0.5, 1.0],
            vec![],
            RootSpec::Any,
            Orientation::Out
        ),
        Err(DirectedProblemError::InvalidPrize { node: 1, .. })
    ));
    assert_eq!(
        DirectedProblem::new(
            Arc::clone(&g),
            vec![0.0, 0.0, 0.0],
            vec![3],
            RootSpec::Any,
            Orientation::Out
        )
        .unwrap_err(),
        DirectedProblemError::TerminalOutOfRange {
            node: 3,
            num_nodes: 3
        }
    );
    assert_eq!(
        DirectedProblem::new(
            Arc::clone(&g),
            vec![0.0, 0.0, 0.0],
            vec![],
            RootSpec::Fixed(3),
            Orientation::Out
        )
        .unwrap_err(),
        DirectedProblemError::RootOutOfRange {
            node: 3,
            num_nodes: 3
        }
    );
    assert_eq!(
        DirectedProblem::new(
            Arc::clone(&g),
            vec![0.0, 0.0, 0.0],
            vec![],
            RootSpec::Candidates(vec![]),
            Orientation::Out
        )
        .unwrap_err(),
        DirectedProblemError::EmptyCandidateRoots
    );

    let prob = DirectedProblem::new(
        Arc::clone(&g),
        vec![-0.0, 2.0, 0.0],
        vec![2, 1, 2],
        RootSpec::Candidates(vec![2, 0, 2]),
        Orientation::In,
    )
    .unwrap();
    assert!(prob.prizes()[0].is_sign_positive());
    assert_eq!(prob.required_terminals(), &[1, 2]);
    assert_eq!(prob.root(), &RootSpec::Candidates(vec![0, 2]));
    assert_eq!(prob.orientation(), Orientation::In);
}

#[test]
fn directed_multi_source_distances_asymmetry_symmetry_and_undirected_parity() {
    let g = DiGraph::new(
        5,
        vec![[0, 1], [1, 2], [2, 3], [0, 3], [3, 1], [4, 2]],
        vec![1.0, 2.0, 1.5, 6.0, 0.5, 3.0],
    )
    .unwrap();

    // Forward distances from 0: 0->1 (1), 0->1->2 (3), 0->1->2->3 (4.5), 4 unreachable.
    let out = directed_multi_source_distances(&g, &[0], None, None, Orientation::Out).unwrap();
    assert_eq!(out.distances(), &[0.0, 1.0, 3.0, 4.5, f64::INFINITY]);
    assert_eq!(out.nearest_source(3), Some(0));
    assert_eq!(out.nearest_source(4), None);

    // Reverse distances to sink 2: 2 (0), 1->2 (2), 3->1->2 (2.5), 0->1->2 (3), 4->2 (3).
    let rev = directed_multi_source_distances(&g, &[2], None, None, Orientation::In).unwrap();
    assert_eq!(rev.distances(), &[3.0, 2.0, 0.0, 2.5, 3.0]);
    assert_eq!(rev.nearest_source(0), Some(2));
    assert_eq!(rev.nearest_source(4), Some(2));

    // Symmetry: In on D equals Out on D^rev.
    let g_rev = reverse_digraph(&g);
    let rev_as_out =
        directed_multi_source_distances(&g_rev, &[2], None, None, Orientation::Out).unwrap();
    assert_eq!(rev.distances(), rev_as_out.distances());
    assert_eq!(rev.nearest_sources_raw(), rev_as_out.nearest_sources_raw());

    // Multi-source Voronoi tie-break + targets + cutoff.
    let multi =
        directed_multi_source_distances(&g, &[4, 0], Some(&[2, 1, 2]), Some(3.0), Orientation::Out)
            .unwrap();
    assert_eq!(multi.distances(), &[3.0, 1.0, 3.0]);
    // Vertex 2 is distance 3.0 from both 0 and 4; smaller source ID (0) wins.
    assert_eq!(multi.nearest_source(0), Some(0));
    assert_eq!(multi.nearest_source(1), Some(0));

    // Parity with undirected Graph via DiGraph::from_undirected.
    let ug = Graph::new(
        5,
        vec![[0, 1], [1, 2], [2, 3], [0, 3], [2, 4]],
        vec![1.0, 2.0, 1.5, 6.0, 3.0],
    )
    .unwrap();
    let (dg, _) = DiGraph::from_undirected(&ug);
    let u_dist = multi_source_distances(&ug, &[0, 4], None, None).unwrap();
    let d_out =
        directed_multi_source_distances(&dg, &[0, 4], None, None, Orientation::Out).unwrap();
    let d_in = directed_multi_source_distances(&dg, &[0, 4], None, None, Orientation::In).unwrap();
    assert_eq!(u_dist.distances(), d_out.distances());
    assert_eq!(u_dist.nearest_sources_raw(), d_out.nearest_sources_raw());
    assert_eq!(u_dist.distances(), d_in.distances());
    assert_eq!(u_dist.nearest_sources_raw(), d_in.nearest_sources_raw());

    // Overflow detection on directed path.
    let ov = DiGraph::new(3, vec![[0, 1], [1, 2]], vec![f64::MAX, f64::MAX]).unwrap();
    assert!(matches!(
        directed_multi_source_distances(&ov, &[0], Some(&[2]), None, Orientation::Out),
        Err(ShortestPathError::DistanceOverflow {
            node: 2,
            edge_index: 1
        })
    ));
}

#[test]
fn score_directed_checks_errors_and_exact_summation() {
    let g1 = Arc::new(DiGraph::new(3, vec![[0, 1], [1, 2]], vec![1.0, 1e-16]).unwrap());
    let g2 = Arc::new(DiGraph::new(3, vec![[0, 1], [1, 2]], vec![1.0, 1e-16]).unwrap());
    let arb = Arborescence::new(Arc::clone(&g1), 0, Orientation::Out, vec![0, 1], vec![0]).unwrap();

    let prob_g2 = DirectedProblem::new(
        g2,
        vec![0.0, 0.0, 0.0],
        vec![],
        RootSpec::Any,
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(
        score_directed(&arb, &prob_g2).unwrap_err(),
        DirectedScoreError::GraphMismatch
    );

    let prob_in = DirectedProblem::new(
        Arc::clone(&g1),
        vec![0.0, 0.0, 0.0],
        vec![],
        RootSpec::Any,
        Orientation::In,
    )
    .unwrap();
    assert_eq!(
        score_directed(&arb, &prob_in).unwrap_err(),
        DirectedScoreError::OrientationMismatch {
            expected: Orientation::In,
            actual: Orientation::Out
        }
    );

    let prob_bad_root = DirectedProblem::new(
        Arc::clone(&g1),
        vec![0.0, 0.0, 0.0],
        vec![],
        RootSpec::Candidates(vec![1, 2]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(
        score_directed(&arb, &prob_bad_root).unwrap_err(),
        DirectedScoreError::InvalidRoot(0)
    );

    let prob_missing_t = DirectedProblem::new(
        Arc::clone(&g1),
        vec![0.0, 0.0, 0.0],
        vec![2],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(
        score_directed(&arb, &prob_missing_t).unwrap_err(),
        DirectedScoreError::MissingRequiredTerminal(2)
    );

    // Overflow detection.
    let prob_ov = DirectedProblem::new(
        Arc::clone(&g1),
        vec![0.0, 0.0, f64::MAX],
        vec![],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    // Selected cost 1.0 + omitted prize f64::MAX still rounds to f64::MAX!
    assert_eq!(score_directed(&arb, &prob_ov).unwrap(), f64::MAX);

    let g_ov = Arc::new(DiGraph::new(2, vec![[0, 1]], vec![f64::MAX]).unwrap());
    let arb_ov =
        Arborescence::new(Arc::clone(&g_ov), 0, Orientation::Out, vec![0, 1], vec![0]).unwrap();
    let prob_ov2 = DirectedProblem::new(
        Arc::clone(&g_ov),
        vec![0.0, f64::MAX],
        vec![],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(score_directed(&arb_ov, &prob_ov2).unwrap(), f64::MAX);

    let g_ov3 = Arc::new(DiGraph::new(3, vec![[0, 1], [1, 2]], vec![f64::MAX, f64::MAX]).unwrap());
    let arb_ov3 = Arborescence::new(
        Arc::clone(&g_ov3),
        0,
        Orientation::Out,
        vec![0, 1, 2],
        vec![0, 1],
    )
    .unwrap();
    let prob_ov3 = DirectedProblem::new(
        Arc::clone(&g_ov3),
        vec![0.0, 0.0, 0.0],
        vec![],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(
        score_directed(&arb_ov3, &prob_ov3).unwrap_err(),
        DirectedScoreError::ObjectiveOverflow
    );
}

#[test]
fn directed_strong_prune_handles_extreme_scales_no_valid_root_and_pinned_overflow() {
    // 1. Extreme scale on spine: 0 -> 1 -> 2, T = {2}.
    // Spine costs c(0->1) = 1e16, c(1->2) = 0.0, prize(0) = 1e16, prize(1) = 1.0.
    // Side branch 0->3 has cost 1.0, prize 1.0 + 1e-12 (gain = +1e-12 > 0).
    // Sliding 0 -> 1 saves 1e16 + 1.0 and loses 1e16 + 1.0 + 1e-12, so root MUST stay at 0!
    let g = Arc::new(DiGraph::new(4, vec![[0, 1], [1, 2], [0, 3]], vec![1e16, 0.0, 1.0]).unwrap());
    let cand = Arborescence::new(
        Arc::clone(&g),
        0,
        Orientation::Out,
        vec![0, 1, 2, 3],
        vec![0, 1, 2],
    )
    .unwrap();
    let prob = DirectedProblem::new(
        Arc::clone(&g),
        vec![1e16, 1.0, 0.0, 1.0 + 1e-12],
        vec![2],
        RootSpec::Any,
        Orientation::Out,
    )
    .unwrap();
    let pruned = directed_strong_prune(&cand, &prob).unwrap();
    assert_eq!(pruned.root(), 0);
    assert_eq!(pruned.node_indices(), &[0, 1, 2, 3]);

    // Now set c(1->2) = 1.0 and prize(1) = 0.0 with c(0->1) = 1e16:
    // Root 1 loses to root 0 by 1e-12, but sliding all the way to root 2 saves the extra
    // c(1->2) = 1.0 and beats root 0 by 1.0 - 1e-12!
    let g_slide =
        Arc::new(DiGraph::new(4, vec![[0, 1], [1, 2], [0, 3]], vec![1e16, 1.0, 1.0]).unwrap());
    let cand_slide = Arborescence::new(
        Arc::clone(&g_slide),
        0,
        Orientation::Out,
        vec![0, 1, 2, 3],
        vec![0, 1, 2],
    )
    .unwrap();
    let prob_slide = DirectedProblem::new(
        Arc::clone(&g_slide),
        vec![1e16, 0.0, 0.0, 1.0 + 1e-12],
        vec![2],
        RootSpec::Any,
        Orientation::Out,
    )
    .unwrap();
    let pruned_slide = directed_strong_prune(&cand_slide, &prob_slide).unwrap();
    assert_eq!(pruned_slide.root(), 2);
    assert_eq!(pruned_slide.node_indices(), &[2]);
    assert!(pruned_slide.edge_indices().is_empty());

    // 2. Direct experimental call where candidate.root() is NOT in R,
    //    and no spine vertex is in R -> NoValidRoot.
    let prob_no_root_t = DirectedProblem::new(
        Arc::clone(&g),
        vec![0.0; 4],
        vec![2],
        RootSpec::Candidates(vec![3]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(
        directed_strong_prune(&cand, &prob_no_root_t).unwrap_err(),
        DirectedPruneError::NoValidRoot
    );

    // When candidate.root() is NOT in R, but vertex 1 on the spine IS in R -> slides to 1.
    let prob_mid_root = DirectedProblem::new(
        Arc::clone(&g),
        vec![1e16, 0.0, 0.0, 0.0],
        vec![2],
        RootSpec::Candidates(vec![1]),
        Orientation::Out,
    )
    .unwrap();
    let pruned_mid = directed_strong_prune(&cand, &prob_mid_root).unwrap();
    assert_eq!(pruned_mid.root(), 1);
    assert_eq!(pruned_mid.node_indices(), &[1, 2]);
    assert_eq!(pruned_mid.edge_indices(), &[1]);

    // 3. NoValidRoot when T is empty and V_H ∩ R is empty.
    let g_big = Arc::new(DiGraph::new(5, vec![[0, 1]], vec![1.0]).unwrap());
    let cand_small =
        Arborescence::new(Arc::clone(&g_big), 0, Orientation::Out, vec![0, 1], vec![0]).unwrap();
    let prob_disjoint = DirectedProblem::new(
        Arc::clone(&g_big),
        vec![1.0; 5],
        vec![],
        RootSpec::Candidates(vec![3, 4]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(
        directed_strong_prune(&cand_small, &prob_disjoint).unwrap_err(),
        DirectedPruneError::NoValidRoot
    );

    // 4. Pinned root with two huge non-pinned children (each 0.6 * f64::MAX)
    //    must NOT trigger spurious PayoffOverflow!
    let g_huge =
        Arc::new(DiGraph::new(4, vec![[0, 1], [0, 2], [0, 3]], vec![1.0, 1.0, 1.0]).unwrap());
    let cand_huge = Arborescence::new(
        Arc::clone(&g_huge),
        0,
        Orientation::Out,
        vec![0, 1, 2, 3],
        vec![0, 1, 2],
    )
    .unwrap();
    let prob_huge = DirectedProblem::new(
        Arc::clone(&g_huge),
        vec![0.0, 0.6 * f64::MAX, 0.6 * f64::MAX, 0.0],
        vec![3],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    let pruned_huge = directed_strong_prune(&cand_huge, &prob_huge).unwrap();
    assert_eq!(pruned_huge.node_indices(), &[0, 1, 2, 3]);

    // 5. Transitive tie-breaking along spine: 5 -> 7 -> 2 (T = {2}).
    // c(5->7) = 1.0, prize(5) = 1.0 (tied: 5 < 7, keep 5).
    // c(7->2) = 1.0, prize(7) = 1.0 (tied with 5: 2 < 5, slide to 2!).
    let g_tie = Arc::new(DiGraph::new(8, vec![[5, 7], [7, 2]], vec![1.0, 1.0]).unwrap());
    let cand_tie = Arborescence::new(
        Arc::clone(&g_tie),
        5,
        Orientation::Out,
        vec![2, 5, 7],
        vec![0, 1],
    )
    .unwrap();
    let prob_tie = DirectedProblem::new(
        Arc::clone(&g_tie),
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        vec![2],
        RootSpec::Any,
        Orientation::Out,
    )
    .unwrap();
    let pruned_tie = directed_strong_prune(&cand_tie, &prob_tie).unwrap();
    assert_eq!(pruned_tie.root(), 2);
    assert_eq!(pruned_tie.node_indices(), &[2]);
}

#[test]
fn directed_strong_prune_matches_brute_force_oracle_on_random_small_digraphs() {
    let mut rng = SplitMix64::new(0x57E1_4E20_D12E_C7ED);
    let weights = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0];

    for trial in 0..160 {
        let n = 1 + rng.gen_range(8); // 1..=8
        let orientation = if trial % 2 == 0 {
            Orientation::Out
        } else {
            Orientation::In
        };

        // Pick a random nonempty subset of vertices and build a random arborescence on them.
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.gen_range(i + 1);
            perm.swap(i, j);
        }
        let k = 1 + rng.gen_range(n);
        let tree_nodes = &perm[..k];
        let cand_root = tree_nodes[0];

        let mut endpoints = Vec::new();
        let mut costs = Vec::new();
        let mut tree_edge_ids = Vec::new();

        // Add tree arcs.
        for i in 1..k {
            let p = tree_nodes[rng.gen_range(i)];
            let c = tree_nodes[i];
            let arc = match orientation {
                Orientation::Out => [p, c],
                Orientation::In => [c, p],
            };
            tree_edge_ids.push(endpoints.len());
            endpoints.push(arc);
            costs.push(weights[rng.gen_range(weights.len())]);
        }

        // Add extra random noise arcs (parallel arcs, reverse cycles, self-loops, disconnected arcs).
        let extra = rng.gen_range(n * 2 + 1);
        for _ in 0..extra {
            let u = rng.gen_range(n);
            let v = rng.gen_range(n);
            endpoints.push([u, v]);
            costs.push(weights[rng.gen_range(weights.len())]);
        }

        let graph = Arc::new(DiGraph::new(n, endpoints, costs).unwrap());
        let candidate = Arborescence::new(
            Arc::clone(&graph),
            cand_root,
            orientation,
            tree_nodes.to_vec(),
            tree_edge_ids,
        )
        .unwrap();

        let prizes: Vec<f64> = (0..n)
            .map(|_| {
                if rng.gen_range(3) == 0 {
                    0.0
                } else {
                    weights[rng.gen_range(weights.len())]
                }
            })
            .collect();

        // Random subset of mandatory terminals inside `candidate` (0..=min(3, k)).
        let num_req = rng.gen_range(k.min(3) + 1);
        let mut required = Vec::with_capacity(num_req);
        for _ in 0..num_req {
            required.push(tree_nodes[rng.gen_range(k)]);
        }

        // Test all three RootSpecs: Fixed(cand_root), Any, and random Candidates (which may exclude cand_root!).
        let mut cand_roots = Vec::new();
        for v in 0..n {
            if rng.gen_range(2) == 0 {
                cand_roots.push(v);
            }
        }
        if cand_roots.is_empty() {
            cand_roots.push(rng.gen_range(n));
        }

        let specs = [
            RootSpec::Fixed(cand_root),
            RootSpec::Any,
            RootSpec::Candidates(cand_roots),
        ];

        for spec in specs {
            let problem = DirectedProblem::new(
                Arc::clone(&graph),
                prizes.clone(),
                required.clone(),
                spec.clone(),
                orientation,
            )
            .unwrap();

            let oracle = brute_force_best_sub_arborescence(&candidate, &problem);
            let actual = directed_strong_prune(&candidate, &problem);

            match oracle {
                None => {
                    assert_eq!(
                        actual.unwrap_err(),
                        DirectedPruneError::NoValidRoot,
                        "trial {trial}, spec {spec:?}"
                    );
                }
                Some((opt_sum, opt_root)) => {
                    let pruned = actual.expect("oracle found feasible sub-arborescence");
                    // Validate returned Arborescence strictly via public constructor.
                    let revalidated = Arborescence::new(
                        Arc::clone(&graph),
                        pruned.root(),
                        pruned.orientation(),
                        pruned.node_indices().to_vec(),
                        pruned.edge_indices().to_vec(),
                    )
                    .expect("pruned arborescence must pass full validation");
                    assert_eq!(revalidated.node_indices(), pruned.node_indices());

                    let obj = score_directed(&pruned, &problem).unwrap();
                    let opt_f64 = opt_sum.finish().unwrap();
                    assert_eq!(
                        obj, opt_f64,
                        "objective mismatch on trial {trial}, spec {spec:?}"
                    );
                    assert_eq!(
                        pruned.root(),
                        opt_root,
                        "root tie-break mismatch on trial {trial}, spec {spec:?}"
                    );

                    // Verify Out <-> In orientation symmetry on reversed digraph.
                    let rev_g = reverse_digraph(&graph);
                    let rev_cand = Arborescence::new(
                        Arc::clone(&rev_g),
                        candidate.root(),
                        orientation.reversed(),
                        candidate.node_indices().to_vec(),
                        candidate.edge_indices().to_vec(),
                    )
                    .unwrap();
                    let rev_prob = DirectedProblem::new(
                        Arc::clone(&rev_g),
                        prizes.clone(),
                        required.clone(),
                        spec.clone(),
                        orientation.reversed(),
                    )
                    .unwrap();
                    let rev_pruned = directed_strong_prune(&rev_cand, &rev_prob).unwrap();
                    assert_eq!(rev_pruned.root(), pruned.root());
                    assert_eq!(rev_pruned.node_indices(), pruned.node_indices());
                    assert_eq!(rev_pruned.edge_indices(), pruned.edge_indices());
                    assert_eq!(score_directed(&rev_pruned, &rev_prob).unwrap(), obj);
                }
            }
        }
    }
}

use super::{
    DirectedSolveError, DualAscentError, Extractor, dual_ascent, extract_arborescence,
    prize_collecting_arborescence, solve_directed, solve_directed_with_extractor,
    steiner_arborescence,
};

/// Exact brute-force solver over ALL valid fixed-root arborescences on a small
/// digraph (`n <= 7`). Returns `None` iff no feasible arborescence exists, else
/// `(exact_opt_sum, opt_arc_sets)` where `opt_arc_sets` lists the arc sets of
/// optimal arborescences (so tests can verify MIP reduced-cost arc fixing never
/// falsely prunes an optimal solution!).
fn brute_force_fixed_root_arborescence(
    graph: &DiGraph,
    root: usize,
    orientation: Orientation,
    prizes: &[f64],
    required_terminals: &[usize],
) -> Option<(NonnegExactSum, Vec<Vec<usize>>)> {
    let n = graph.num_nodes();
    assert!(n <= 7, "brute-force full digraph oracle expects n <= 7");

    // For each non-root vertex v, collect its candidate parent arcs (skipping self-loops),
    // deduplicating parallel arcs to the same parent by keeping all minimum-cost parallel arcs.
    let mut parent_choices: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (v, choices) in parent_choices.iter_mut().enumerate() {
        if v == root {
            continue;
        }
        graph.for_each_backward(orientation, v, |arc_id, u| {
            choices.push((u, arc_id));
        });
    }

    let mut req_mask = 0u32;
    for &t in required_terminals {
        req_mask |= 1u32 << t;
    }

    let mut best_sum: Option<NonnegExactSum> = None;
    let mut best_solutions: Vec<Vec<usize>> = Vec::new();

    // Enumerate every vertex subset S containing `root` and all `required_terminals`.
    let total_masks = 1u32 << n;
    for mask in 0..total_masks {
        if (mask & (1u32 << root)) == 0 || (mask & req_mask) != req_mask {
            continue;
        }
        let non_root_nodes: Vec<usize> = (0..n)
            .filter(|&v| v != root && (mask & (1u32 << v)) != 0)
            .collect();

        // Filter parent choices to vertices in `mask`, keeping only minimum-cost
        // parallel arc(s) per (parent, v) pair so the search stays small.
        let mut filtered: Vec<Vec<(usize, usize)>> = Vec::with_capacity(non_root_nodes.len());
        let mut possible = true;
        for &v in &non_root_nodes {
            let mut choices: Vec<(usize, usize)> = parent_choices[v]
                .iter()
                .copied()
                .filter(|&(u, _)| (mask & (1u32 << u)) != 0)
                .collect();
            if choices.is_empty() {
                possible = false;
                break;
            }
            // Keep one cheapest arc per parent `u` (sufficient for exact OPT; if parallel
            // equal-cost arcs exist, keep all equal-minimum arcs per parent `u`).
            choices.sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| graph.edge_cost(a.1).total_cmp(&graph.edge_cost(b.1)))
                    .then_with(|| a.1.cmp(&b.1))
            });
            let mut pruned_choices = Vec::new();
            let mut i = 0;
            while i < choices.len() {
                let u = choices[i].0;
                let min_c = graph.edge_cost(choices[i].1);
                while i < choices.len() && choices[i].0 == u {
                    if graph.edge_cost(choices[i].1) == min_c {
                        pruned_choices.push(choices[i]);
                    }
                    i += 1;
                }
            }
            filtered.push(pruned_choices);
        }
        if !possible {
            continue;
        }

        // Backtrack choosing one parent arc for each vertex in `non_root_nodes`.
        let mut chosen_parent = vec![usize::MAX; n];
        let mut chosen_arcs = Vec::with_capacity(non_root_nodes.len());

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            idx: usize,
            root: usize,
            mask: u32,
            non_root_nodes: &[usize],
            filtered: &[Vec<(usize, usize)>],
            graph: &DiGraph,
            prizes: &[f64],
            chosen_parent: &mut [usize],
            chosen_arcs: &mut Vec<usize>,
            best_sum: &mut Option<NonnegExactSum>,
            best_solutions: &mut Vec<Vec<usize>>,
        ) {
            if idx == non_root_nodes.len() {
                // Verify acyclicity (every vertex in `mask` reaches `root` via `chosen_parent`).
                let n = graph.num_nodes();
                let mut state = [0u8; 8];
                state[root] = 2;
                for &v in non_root_nodes {
                    if state[v] != 0 {
                        continue;
                    }
                    let mut cur = v;
                    let mut stack = [0usize; 8];
                    let mut len = 0;
                    while state[cur] == 0 {
                        state[cur] = 1;
                        stack[len] = cur;
                        len += 1;
                        cur = chosen_parent[cur];
                    }
                    if state[cur] == 1 {
                        return;
                    }
                    for &node in &stack[..len] {
                        state[node] = 2;
                    }
                }
                let _ = n;
                let obj = exact_objective_sum(graph, prizes, mask, chosen_arcs);
                match best_sum {
                    None => {
                        *best_sum = Some(obj);
                        best_solutions.clear();
                        best_solutions.push(chosen_arcs.clone());
                    }
                    Some(cur) => match obj.cmp_exact(cur) {
                        std::cmp::Ordering::Less => {
                            *best_sum = Some(obj);
                            best_solutions.clear();
                            best_solutions.push(chosen_arcs.clone());
                        }
                        std::cmp::Ordering::Equal => {
                            if best_solutions.len() < 16 {
                                best_solutions.push(chosen_arcs.clone());
                            }
                        }
                        std::cmp::Ordering::Greater => {}
                    },
                }
                return;
            }
            let v = non_root_nodes[idx];
            for &(u, arc_id) in &filtered[idx] {
                chosen_parent[v] = u;
                chosen_arcs.push(arc_id);
                dfs(
                    idx + 1,
                    root,
                    mask,
                    non_root_nodes,
                    filtered,
                    graph,
                    prizes,
                    chosen_parent,
                    chosen_arcs,
                    best_sum,
                    best_solutions,
                );
                chosen_arcs.pop();
            }
        }

        dfs(
            0,
            root,
            mask,
            &non_root_nodes,
            &filtered,
            graph,
            prizes,
            &mut chosen_parent,
            &mut chosen_arcs,
            &mut best_sum,
            &mut best_solutions,
        );
    }

    best_sum.map(|s| (s, best_solutions))
}

#[test]
fn shared_hub_four_arc_regression_recovers_exact_optimum() {
    // 1. Original 4-arc shared-hub graph:
    // r=0 -> t1=2 (1.0), r=0 -> u=1 (1.1), u=1 -> t1=2 (0.0), u=1 -> t2=3 (0.0), T = {2, 3}.
    // Min-cut heap pops t2=3 (in_deg=1) before t1=2 (in_deg=2), tightening 0->1 directly to 1.1.
    let g4 = Arc::new(
        DiGraph::new(
            4,
            vec![[0, 2], [0, 1], [1, 2], [1, 3]],
            vec![1.0, 1.1, 0.0, 0.0],
        )
        .unwrap(),
    );
    let prob4 = DirectedProblem::new(
        Arc::clone(&g4),
        vec![0.0; 4],
        vec![2, 3],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    let dual4 = dual_ascent(&prob4).unwrap();
    assert_eq!(dual4.dual_bound(), 1.1);
    for extractor in [Extractor::ReverseSph, Extractor::Edmonds] {
        let cand = extract_arborescence(&dual4, &prob4, extractor).unwrap();
        let pruned = directed_strong_prune(&cand, &prob4).unwrap();
        assert_eq!(score_directed(&pruned, &prob4).unwrap(), 1.1);
    }

    // 2. Adding a high-cost arc 0->3 (5.0) equalizes in_deg(2) == in_deg(3) == 2 so t1=2
    // pops first (tie-break by vertex ID), tightening 0->2 (Δ=1.0) BEFORE 0->1 (Δ=0.1).
    // All four core arcs now have reduced_cost == 0.0, triggering the plain-Dijkstra 2.1 trap
    // while ReverseSph and Edmonds both recover exact 1.1!
    let g5 = Arc::new(
        DiGraph::new(
            4,
            vec![[0, 2], [0, 1], [1, 2], [1, 3], [0, 3]],
            vec![1.0, 1.1, 0.0, 0.0, 5.0],
        )
        .unwrap(),
    );
    let prob5 = DirectedProblem::new(
        Arc::clone(&g5),
        vec![0.0; 4],
        vec![2, 3],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();

    let dual5 = dual_ascent(&prob5).unwrap();
    assert_eq!(dual5.dual_bound(), 1.1);
    assert_eq!(&dual5.reduced_costs()[..4], &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(dual5.satisfied_terminals(), &[2, 3]);

    for extractor in [Extractor::ReverseSph, Extractor::Edmonds] {
        let cand = extract_arborescence(&dual5, &prob5, extractor).unwrap();
        let pruned = directed_strong_prune(&cand, &prob5).unwrap();
        assert_eq!(score_directed(&pruned, &prob5).unwrap(), 1.1);
        assert_eq!(pruned.node_indices(), &[0, 1, 2, 3]);
    }

    // Plain lexicographic ShortestPath falls into the 2.1 trap here.
    let sp_cand = extract_arborescence(&dual5, &prob5, Extractor::ShortestPath).unwrap();
    let sp_pruned = directed_strong_prune(&sp_cand, &prob5).unwrap();
    assert_eq!(score_directed(&sp_pruned, &prob5).unwrap(), 2.1);
}

#[test]
fn shared_stem_sibling_deactivation_regression_recovers_exact_optimum() {
    // 3-arc shared-stem counterexample:
    // r=0 -> u=1 (5.0), u=1 -> v1=2 (1.0), u=1 -> v2=3 (2.0); prizes: v1=4.0, v2=5.0.
    // v1 deactivates before v2 finishes tightening 0->1; K_tight must recover v1 for exact 8.0!
    let g = Arc::new(DiGraph::new(4, vec![[0, 1], [1, 2], [1, 3]], vec![5.0, 1.0, 2.0]).unwrap());
    let prob = DirectedProblem::new(
        Arc::clone(&g),
        vec![0.0, 0.0, 4.0, 5.0],
        vec![],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();

    let dual = dual_ascent(&prob).unwrap();
    assert_eq!(dual.dual_bound(), 8.0);
    assert!(dual.deactivated_terminals().contains(&2));

    for extractor in [Extractor::ReverseSph, Extractor::Edmonds] {
        let sol = solve_directed_with_extractor(&prob, extractor).unwrap();
        assert_eq!(sol.objective(), 8.0);
        assert_eq!(sol.dual_bound(), Some(8.0));
        assert_eq!(sol.node_indices(), &[0, 1, 2, 3]);
    }
}

#[test]
fn fixed_root_exact_small_terminal_fast_paths_and_edge_cases() {
    // 1. Branching vertex v with d(r, v) > max(d(r, t1), d(r, t2)):
    // r=0 -> t1=1 (10), r=0 -> t2=2 (10), r=0 -> v=3 (12), v=3 -> t1=1 (1), v=3 -> t2=2 (1).
    let g = Arc::new(
        DiGraph::new(
            4,
            vec![[0, 1], [0, 2], [0, 3], [3, 1], [3, 2]],
            vec![10.0, 10.0, 12.0, 1.0, 1.0],
        )
        .unwrap(),
    );
    let sol = steiner_arborescence(
        Arc::clone(&g),
        vec![1, 2],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol.objective(), 14.0);
    assert_eq!(sol.dual_bound(), Some(14.0));
    assert_eq!(sol.node_indices(), &[0, 1, 2, 3]);

    // Also exact when root itself is included in `terminals` (T = {0, 1, 2}).
    let sol_with_root = steiner_arborescence(
        Arc::clone(&g),
        vec![0, 1, 2],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol_with_root.objective(), 14.0);
    assert_eq!(sol_with_root.dual_bound(), Some(14.0));

    // 2. |T| == 0 and |T| == 1 (including r == t and unreachable).
    let sol0 =
        steiner_arborescence(Arc::clone(&g), vec![], RootSpec::Fixed(0), Orientation::Out).unwrap();
    assert_eq!(sol0.node_indices(), &[0]);
    assert_eq!(sol0.objective(), 0.0);
    assert_eq!(sol0.dual_bound(), Some(0.0));

    let sol1 = steiner_arborescence(
        Arc::clone(&g),
        vec![1],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol1.objective(), 10.0);
    assert_eq!(sol1.dual_bound(), Some(10.0));

    assert_eq!(
        steiner_arborescence(
            Arc::clone(&g),
            vec![0],
            RootSpec::Fixed(1),
            Orientation::Out
        )
        .unwrap_err(),
        DirectedSolveError::Infeasible {
            root: Some(1),
            unreachable_terminal: 0
        }
    );

    // 3. Overflow guard in |T| == 2: d(0, 1) = f64::MAX, d(0, 2) = f64::MAX.
    // Must return ObjectiveOverflow (NOT Infeasible or InvalidCutoff).
    let g_ov = Arc::new(DiGraph::new(3, vec![[0, 1], [0, 2]], vec![f64::MAX, f64::MAX]).unwrap());
    assert_eq!(
        steiner_arborescence(g_ov, vec![1, 2], RootSpec::Fixed(0), Orientation::Out).unwrap_err(),
        DirectedSolveError::ObjectiveOverflow
    );

    // 4. Zero-cost cycles & shared vertices between P_0, P_1, P_2 must still produce
    //    a valid Arborescence with exact optimum.
    let g_zero = Arc::new(
        DiGraph::new(
            5,
            vec![
                [0, 1], // 0: 1.0
                [1, 2], // 1: 0.0
                [2, 1], // 2: 0.0 (cycle!)
                [2, 3], // 3: 0.0
                [1, 4], // 4: 0.0
                [3, 4], // 5: 0.0
                [4, 3], // 6: 0.0 (cycle!)
            ],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap(),
    );
    let sol_zero = steiner_arborescence(
        Arc::clone(&g_zero),
        vec![3, 4],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol_zero.objective(), 1.0);
    assert_eq!(sol_zero.dual_bound(), Some(1.0));
    Arborescence::new(
        Arc::clone(&g_zero),
        sol_zero.root(),
        sol_zero.orientation(),
        sol_zero.node_indices().to_vec(),
        sol_zero.edge_indices().to_vec(),
    )
    .unwrap();
}

#[test]
fn edmonds_extractor_handles_nested_cycles_and_parallel_arcs() {
    // Construct a 6-node digraph where all arcs are tight (zero-prize? No, give large
    // prizes so dual ascent tightens cycles, or force tight cycles via zero-cost arcs
    // and varying original costs). Actually: make a graph where dual ascent tightens
    // arcs forming nested cycles 1<->2 inside {1,2,3} cycle plus parallel arcs!
    // Simple: set prizes large on {1,2,3,4,5}, all arcs in cycles cost small, entry arcs
    // cost slightly more so nested cycle contractions trigger in Chu-Liu-Edmonds!
    let g = Arc::new(
        DiGraph::new(
            5,
            vec![
                [0, 1], // 0: 10.0 (parallel cheaper)
                [0, 1], // 1: 12.0 (parallel pricier)
                [0, 3], // 2: 11.0
                [1, 2], // 3: 1.0
                [2, 1], // 4: 1.0 (inner cycle 1<->2)
                [2, 3], // 5: 2.0
                [3, 4], // 6: 1.0
                [4, 2], // 7: 1.0 (outer cycle {1,2} -> 3 -> 4 -> {1,2})
                [0, 4], // 8: 9.0 (best global entry into the nested cycle!)
            ],
            vec![10.0, 12.0, 11.0, 1.0, 1.0, 2.0, 1.0, 1.0, 9.0],
        )
        .unwrap(),
    );
    // Test Edmonds directly on a zero-reduced-cost graph by giving huge prizes so
    // dual ascent tightens arcs, AND also test on all-zero duals via exact opt comparison.
    let prob = DirectedProblem::new(
        Arc::clone(&g),
        vec![0.0, 100.0, 100.0, 100.0, 100.0],
        vec![1, 2, 3, 4],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    let sol = solve_directed_with_extractor(&prob, Extractor::Edmonds).unwrap();
    let (opt_sum, _) =
        brute_force_fixed_root_arborescence(&g, 0, Orientation::Out, prob.prizes(), &[1, 2, 3, 4])
            .unwrap();
    // Exact spanning arborescence: 0->4 (9) + 4->2 (1) + 2->1 (1) + 2->3 (2) = 13.0!
    assert_eq!(opt_sum.finish().unwrap(), 13.0);
    assert!(sol.dual_bound().unwrap() <= 13.0);
    assert!(sol.objective() >= 13.0);
    assert_eq!(sol.node_indices(), &[0, 1, 2, 3, 4]);
}

#[test]
fn dual_ascent_preserves_strict_weak_duality_under_extreme_scales() {
    // Adversarial scales spanning subnormal, 1e-15, 1.0, 1e15, and 0.6 * f64::MAX.
    let g = Arc::new(
        DiGraph::new(
            5,
            vec![[0, 1], [1, 2], [0, 2], [1, 3], [2, 4], [3, 4]],
            vec![
                1e15,
                1e-15,
                1e15 + 1.0,
                f64::from_bits(1), // subnormal
                1.0,
                0.5,
            ],
        )
        .unwrap(),
    );
    let prizes = vec![0.0, 1e-15, 1e15 + 0.5, 1e-12, 10.0];
    let prob = DirectedProblem::new(
        Arc::clone(&g),
        prizes.clone(),
        vec![],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();

    let dual = dual_ascent(&prob).unwrap();
    assert!(dual.reduced_costs().iter().all(|&rc| rc >= 0.0));
    let sol = solve_directed(&prob).unwrap();
    let (opt_sum, opt_sols) =
        brute_force_fixed_root_arborescence(&g, 0, Orientation::Out, &prizes, &[]).unwrap();
    let opt_f64 = opt_sum.finish().unwrap();

    // Strict zero-epsilon weak duality!
    assert!(dual.dual_bound() <= opt_f64);
    assert!(opt_f64 <= sol.objective());

    // Certified gap_upper_bound must retain at least one full optimal arborescence!
    let gap_ub = dual.gap_upper_bound(sol.objective());
    assert!(
        opt_sols
            .iter()
            .any(|arcs| arcs.iter().all(|&a| dual.reduced_costs()[a] <= gap_ub)),
        "MIP reduced-cost filter pruned all optimal solutions!"
    );

    // Also check clamping dual_bound to f64::MAX when omitted unreachable prizes overflow f64::MAX.
    let g_disc = Arc::new(DiGraph::new(3, vec![], vec![]).unwrap());
    let prob_ov = DirectedProblem::new(
        Arc::clone(&g_disc),
        vec![0.0, 0.8 * f64::MAX, 0.8 * f64::MAX],
        vec![],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    let dual_ov = dual_ascent(&prob_ov).unwrap();
    assert_eq!(dual_ov.dual_bound(), f64::MAX);
    assert_eq!(
        solve_directed(&prob_ov).unwrap_err(),
        DirectedSolveError::ObjectiveOverflow
    );
}

#[test]
fn fixed_root_pipeline_matches_brute_force_oracle_and_symmetry_on_random_small_digraphs() {
    let mut rng = SplitMix64::new(0xD12E_C7ED_0202_0002);
    let weights = [0.0, 0.25, 0.5, 1.0, 2.0, 3.5, 6.0];

    for trial in 0..120 {
        let n = 1 + rng.gen_range(6); // 1..=6 (fast exhaustive enumeration)
        let orientation = if trial % 2 == 0 {
            Orientation::Out
        } else {
            Orientation::In
        };
        let root = rng.gen_range(n);

        let m = rng.gen_range(n * 3 + 2);
        let mut endpoints = Vec::with_capacity(m);
        let mut costs = Vec::with_capacity(m);
        for _ in 0..m {
            let u = rng.gen_range(n);
            let v = rng.gen_range(n);
            endpoints.push([u, v]);
            costs.push(weights[rng.gen_range(weights.len())]);
        }

        let graph = Arc::new(DiGraph::new(n, endpoints, costs).unwrap());

        // Mix pure mandatory-terminal (π ≡ 0, exercising exact |T|<=2 fast paths!)
        // and prize-collecting + mixed-mandatory problems.
        let pure_mandatory = trial % 3 == 0;
        let prizes: Vec<f64> = if pure_mandatory {
            vec![0.0; n]
        } else {
            (0..n)
                .map(|_| {
                    if rng.gen_range(3) == 0 {
                        0.0
                    } else {
                        weights[rng.gen_range(weights.len())]
                    }
                })
                .collect()
        };

        let num_req = rng.gen_range(n.min(4) + 1);
        let mut required = Vec::with_capacity(num_req);
        for _ in 0..num_req {
            required.push(rng.gen_range(n));
        }

        let problem = DirectedProblem::new(
            Arc::clone(&graph),
            prizes.clone(),
            required.clone(),
            RootSpec::Fixed(root),
            orientation,
        )
        .unwrap();

        let oracle = brute_force_fixed_root_arborescence(
            &graph,
            root,
            orientation,
            problem.prizes(),
            problem.required_terminals(),
        );

        let dual_res = dual_ascent(&problem);
        let sol_res = solve_directed(&problem);

        match oracle {
            None => {
                assert!(
                    matches!(dual_res, Err(DualAscentError::Infeasible { .. })),
                    "trial {trial}: expected dual_ascent Infeasible, got {dual_res:?}"
                );
                assert!(
                    matches!(sol_res, Err(DirectedSolveError::Infeasible { .. })),
                    "trial {trial}: expected solve_directed Infeasible, got {sol_res:?}"
                );
            }
            Some((opt_sum, opt_sols)) => {
                let opt_f64 = opt_sum.clone().finish().unwrap();
                let dual = dual_res.expect("feasible trial must succeed in dual_ascent");
                assert!(
                    dual.reduced_costs().iter().all(|&rc| rc >= 0.0),
                    "trial {trial}: negative reduced cost"
                );
                assert!(
                    dual.dual_bound() <= opt_f64,
                    "trial {trial}: dual_bound {} > exact opt {}",
                    dual.dual_bound(),
                    opt_f64
                );

                // Verify all three extractors produce valid solutions satisfying
                // dual_bound <= exact_opt <= sol.objective and MIP arc-fixing safety.
                for extractor in [
                    Extractor::ReverseSph,
                    Extractor::Edmonds,
                    Extractor::ShortestPath,
                    Extractor::Best,
                ] {
                    let sol = solve_directed_with_extractor(&problem, extractor)
                        .expect("feasible trial must solve");
                    Arborescence::new(
                        Arc::clone(&graph),
                        sol.root(),
                        sol.orientation(),
                        sol.node_indices().to_vec(),
                        sol.edge_indices().to_vec(),
                    )
                    .expect("returned arborescence must pass full validation");
                    assert_eq!(
                        score_directed(sol.arborescence(), &problem).unwrap(),
                        sol.objective()
                    );
                    assert!(
                        sol.dual_bound().unwrap() <= opt_f64,
                        "trial {trial} ({extractor:?}): dual_bound {} > opt {}",
                        sol.dual_bound().unwrap(),
                        opt_f64
                    );
                    assert!(
                        opt_f64 <= sol.objective(),
                        "trial {trial} ({extractor:?}): opt {} > obj {}",
                        opt_f64,
                        sol.objective()
                    );

                    // Certified MIP reduced-cost arc fixing: at least one optimal
                    // arborescence must survive `reduced_costs[a] <= gap_upper_bound`.
                    let gap_ub = dual.gap_upper_bound(sol.objective());
                    assert!(
                        opt_sols
                            .iter()
                            .any(|arcs| arcs.iter().all(|&a| dual.reduced_costs()[a] <= gap_ub)),
                        "trial {trial} ({extractor:?}): reduced-cost filter pruned all optimal arborescences"
                    );
                }

                // Pure mandatory-terminal exactness for |T \ {root}| <= 2.
                let non_root_req_count = problem
                    .required_terminals()
                    .iter()
                    .filter(|&&t| t != root)
                    .count();
                if pure_mandatory && non_root_req_count <= 2 {
                    let sol = sol_res.unwrap();
                    assert_eq!(
                        sol.objective(),
                        opt_f64,
                        "trial {trial}: exact |T|<=2 fast path missed exact opt"
                    );
                    assert_eq!(sol.dual_bound(), Some(opt_sum.finish_floor()));
                    assert_ne!(
                        NonnegExactSum::from_f64(sol.dual_bound().unwrap()).cmp_exact(&opt_sum),
                        std::cmp::Ordering::Greater
                    );
                }

                // Verify Out <-> In symmetry on reversed digraph.
                let rev_g = reverse_digraph(&graph);
                let rev_sol = prize_collecting_arborescence(
                    Arc::clone(&rev_g),
                    prizes.clone(),
                    required.clone(),
                    RootSpec::Fixed(root),
                    orientation.reversed(),
                )
                .unwrap();
                let fwd_sol = solve_directed(&problem).unwrap();
                assert_eq!(rev_sol.objective(), fwd_sol.objective());
                assert_eq!(rev_sol.dual_bound(), fwd_sol.dual_bound());
                assert_eq!(rev_sol.node_indices(), fwd_sol.node_indices());
                assert_eq!(rev_sol.edge_indices(), fwd_sol.edge_indices());
            }
        }
    }
}

use super::{
    DiBatchSolver, DiSolver, DirectedBatchError, DirectedSolveOptions, solve_directed_with_options,
};
use crate::{SparsePrizeBatch, TerminalBatch};

fn brute_force_unrooted_arborescence(
    graph: &DiGraph,
    root_spec: &RootSpec,
    orientation: Orientation,
    prizes: &[f64],
    required_terminals: &[usize],
) -> Option<(NonnegExactSum, usize)> {
    let n = graph.num_nodes();
    let roots: Vec<usize> = match root_spec {
        RootSpec::Fixed(r) => vec![*r],
        RootSpec::Candidates(rs) => rs.clone(),
        RootSpec::Any => (0..n).collect(),
    };

    // For all-zero-prize |T| == 1 when `t` is itself an allowed root, the solver
    // intentionally returns the parsimonious 0-arc singleton `[t]` in O(1) time
    // rather than scanning for redundant 0.0-cost upstream stems r ~> t (r < t).
    if prizes.iter().all(|&p| p == 0.0) {
        if let &[t] = required_terminals {
            if roots.contains(&t) {
                return Some((NonnegExactSum::new(), t));
            }
        }
    }

    let mut best: Option<(NonnegExactSum, usize)> = None;
    for r in roots {
        if let Some((opt_sum, _)) =
            brute_force_fixed_root_arborescence(graph, r, orientation, prizes, required_terminals)
        {
            let better = match &best {
                None => true,
                Some((cur_sum, cur_r)) => match opt_sum.cmp_exact(cur_sum) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Equal => r < *cur_r,
                    std::cmp::Ordering::Greater => false,
                },
            };
            if better {
                best = Some((opt_sum, r));
            }
        }
    }
    best
}

#[test]
fn unrooted_signaling_cascade_prefers_deepest_branching_lca_over_dag_source() {
    // Receptor(0) -(5)-> Kinase1(1) -(5)-> Kinase2(2) -(1)-> {TF1(3), TF2(4)}
    let g = Arc::new(
        DiGraph::new(
            5,
            vec![[0, 1], [1, 2], [2, 3], [2, 4]],
            vec![5.0, 5.0, 1.0, 1.0],
        )
        .unwrap(),
    );

    // 1. Mandatory terminals |T| == 2 exact unrooted fast paths:
    // Any picks unprized branching ancestor Kinase2(2) with exact cost 2.0!
    let sol_any =
        steiner_arborescence(Arc::clone(&g), vec![3, 4], RootSpec::Any, Orientation::Out).unwrap();
    assert_eq!(sol_any.root(), 2);
    assert_eq!(sol_any.objective(), 2.0);
    assert_eq!(sol_any.dual_bound(), Some(2.0));
    assert_eq!(sol_any.node_indices(), &[2, 3, 4]);

    // Candidates([0, 1]) picks Kinase1(1) with exact cost 7.0 (not Receptor 12.0).
    let sol_cand = steiner_arborescence(
        Arc::clone(&g),
        vec![3, 4],
        RootSpec::Candidates(vec![0, 1]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol_cand.root(), 1);
    assert_eq!(sol_cand.objective(), 7.0);
    assert_eq!(sol_cand.dual_bound(), Some(7.0));
    assert_eq!(sol_cand.node_indices(), &[1, 2, 3, 4]);

    // 2. Prize-collecting unrooted Any: prizes TF1=5.0, TF2=4.0.
    // Starting from Receptor(0) would starve {TF1, TF2} (cost 12 > 9),
    // whereas LCA screening + root-sliding selects Kinase2(2) with exact objective 2.0!
    let sol_pc = prize_collecting_arborescence(
        Arc::clone(&g),
        vec![0.0, 0.0, 0.0, 5.0, 4.0],
        vec![],
        RootSpec::Any,
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol_pc.root(), 2);
    assert_eq!(sol_pc.objective(), 2.0);
    assert_eq!(sol_pc.dual_bound(), Some(2.0));
    assert_eq!(sol_pc.node_indices(), &[2, 3, 4]);

    // Truncating `top_k_roots` below the 3 non-stem candidates drops the global bound.
    let prob_pc = DirectedProblem::new(
        Arc::clone(&g),
        vec![0.0, 0.0, 0.0, 5.0, 4.0],
        vec![],
        RootSpec::Any,
        Orientation::Out,
    )
    .unwrap();
    let sol_pc_trunc = solve_directed_with_options(
        &prob_pc,
        DirectedSolveOptions::default().with_top_k_roots(Some(1)),
    )
    .unwrap();
    assert_eq!(sol_pc_trunc.dual_bound(), None);
}

#[test]
fn unrooted_exact_small_terminal_edge_cases_and_deep_chain_tarjan() {
    // 1. |T| == 0 and |T| == 1 under Any and Candidates.
    let g = Arc::new(DiGraph::new(4, vec![[0, 1], [1, 2], [3, 2]], vec![2.0, 1.0, 3.0]).unwrap());
    let s0_any =
        steiner_arborescence(Arc::clone(&g), vec![], RootSpec::Any, Orientation::Out).unwrap();
    assert_eq!(s0_any.root(), 0);
    assert_eq!(s0_any.objective(), 0.0);
    assert_eq!(s0_any.dual_bound(), Some(0.0));

    let s0_cand = steiner_arborescence(
        Arc::clone(&g),
        vec![],
        RootSpec::Candidates(vec![3, 1]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(s0_cand.root(), 1);
    assert_eq!(s0_cand.objective(), 0.0);

    let s1_any =
        steiner_arborescence(Arc::clone(&g), vec![2], RootSpec::Any, Orientation::Out).unwrap();
    assert_eq!(s1_any.root(), 2);
    assert_eq!(s1_any.objective(), 0.0);
    assert_eq!(s1_any.dual_bound(), Some(0.0));

    // Candidates([0, 3]) to reach t=2: both 0->1->2 and 3->2 cost 3.0; smaller root 0 wins!
    let s1_cand = steiner_arborescence(
        Arc::clone(&g),
        vec![2],
        RootSpec::Candidates(vec![3, 0]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(s1_cand.root(), 0);
    assert_eq!(s1_cand.objective(), 3.0);
    assert_eq!(s1_cand.dual_bound(), Some(3.0));

    // Unreachable |T| == 2 under Any.
    assert!(matches!(
        steiner_arborescence(Arc::clone(&g), vec![0, 3], RootSpec::Any, Orientation::Out),
        Err(DirectedSolveError::Infeasible { root: None, .. })
    ));

    // Overflowing |T| == 2 under Any and Candidates must report ObjectiveOverflow (not Infeasible).
    let g_ov = Arc::new(
        DiGraph::new(
            4,
            vec![[0, 1], [1, 2], [1, 3]],
            vec![1.0, f64::MAX, f64::MAX],
        )
        .unwrap(),
    );
    assert_eq!(
        steiner_arborescence(
            Arc::clone(&g_ov),
            vec![2, 3],
            RootSpec::Any,
            Orientation::Out
        )
        .unwrap_err(),
        DirectedSolveError::ObjectiveOverflow
    );
    assert_eq!(
        steiner_arborescence(
            Arc::clone(&g_ov),
            vec![2, 3],
            RootSpec::Candidates(vec![0]),
            Orientation::Out,
        )
        .unwrap_err(),
        DirectedSolveError::ObjectiveOverflow
    );

    // Pure directed cycle with 3 mandatory terminals and zero prizes (exercises stem-pruning fallback).
    let g_cyc =
        Arc::new(DiGraph::new(3, vec![[0, 1], [1, 2], [2, 0]], vec![1.0, 2.0, 3.0]).unwrap());
    let sol_cyc = steiner_arborescence(
        Arc::clone(&g_cyc),
        vec![0, 1, 2],
        RootSpec::Any,
        Orientation::Out,
    )
    .unwrap();
    // Dropping the cost-3 arc 2->0 gives root 0 with cost 1 + 2 = 3.0!
    assert_eq!(sol_cyc.root(), 0);
    assert_eq!(sol_cyc.objective(), 3.0);

    // Deep 2,500-node chain exercises iterative Tarjan SCC screening without stack overflow.
    let deep_n = 2500usize;
    let deep_edges: Vec<[usize; 2]> = (0..deep_n - 1).map(|i| [i, i + 1]).collect();
    let deep_costs = vec![1.0; deep_n - 1];
    let g_deep = Arc::new(DiGraph::new(deep_n, deep_edges, deep_costs).unwrap());
    let mut deep_solver = DiSolver::new(g_deep);
    let deep_sol = deep_solver
        .prize_collecting_arborescence_sparse(
            &[(deep_n - 2, 10.0), (deep_n - 1, 10.0)],
            &[],
            RootSpec::Any,
            Orientation::Out,
        )
        .unwrap();
    assert_eq!(deep_sol.root(), deep_n - 2);
    assert_eq!(deep_sol.objective(), 1.0);
}

#[test]
fn unrooted_pipeline_matches_brute_force_oracle_and_worker_determinism() {
    let mut rng = SplitMix64::new(0x0003_D12E_C7ED_BEEF);
    let weights = [0.0, 0.5, 1.0, 2.0, 3.5, 5.0];

    for trial in 0..80 {
        let n = 1 + rng.gen_range(6); // 1..=6
        let orientation = if trial % 2 == 0 {
            Orientation::Out
        } else {
            Orientation::In
        };
        let m = rng.gen_range(n * 3 + 2);
        let mut endpoints = Vec::with_capacity(m);
        let mut costs = Vec::with_capacity(m);
        for _ in 0..m {
            endpoints.push([rng.gen_range(n), rng.gen_range(n)]);
            costs.push(weights[rng.gen_range(weights.len())]);
        }
        let graph = Arc::new(DiGraph::new(n, endpoints, costs).unwrap());

        let pure_mandatory = trial % 3 == 0;
        let prizes: Vec<f64> = if pure_mandatory {
            vec![0.0; n]
        } else {
            (0..n)
                .map(|_| {
                    if rng.gen_range(3) == 0 {
                        0.0
                    } else {
                        weights[rng.gen_range(weights.len())]
                    }
                })
                .collect()
        };

        let num_req = rng.gen_range(n.min(4) + 1);
        let mut required = Vec::with_capacity(num_req);
        for _ in 0..num_req {
            required.push(rng.gen_range(n));
        }

        let mut cand_roots = Vec::new();
        for v in 0..n {
            if rng.gen_range(2) == 0 {
                cand_roots.push(v);
            }
        }
        if cand_roots.is_empty() {
            cand_roots.push(rng.gen_range(n));
        }

        for spec in [RootSpec::Any, RootSpec::Candidates(cand_roots)] {
            let problem = DirectedProblem::new(
                Arc::clone(&graph),
                prizes.clone(),
                required.clone(),
                spec.clone(),
                orientation,
            )
            .unwrap();

            let oracle = brute_force_unrooted_arborescence(
                &graph,
                problem.root(),
                orientation,
                problem.prizes(),
                problem.required_terminals(),
            );

            // Evaluate with 1 worker and 4 workers (exhaustive top_k_roots=None on small oracle).
            let sol_w1 = solve_directed_with_options(
                &problem,
                DirectedSolveOptions::default()
                    .with_top_k_roots(None)
                    .with_workers(Some(1)),
            );
            let sol_w4 = solve_directed_with_options(
                &problem,
                DirectedSolveOptions::default()
                    .with_top_k_roots(None)
                    .with_workers(Some(4)),
            );

            match oracle {
                None => {
                    assert!(
                        matches!(
                            sol_w1,
                            Err(DirectedSolveError::Infeasible { root: None, .. })
                        ),
                        "trial {trial}, spec {spec:?}: expected Infeasible, got {sol_w1:?}"
                    );
                    assert_eq!(sol_w1.unwrap_err(), sol_w4.unwrap_err());
                }
                Some((opt_sum, opt_root)) => {
                    let opt_f64 = opt_sum.clone().finish().unwrap();
                    let s1 = sol_w1.expect("feasible unrooted trial must solve");
                    let s4 = sol_w4.expect("feasible unrooted trial must solve with 4 workers");

                    // Bit-for-bit determinism across worker counts.
                    assert_eq!(s1.root(), s4.root());
                    assert_eq!(s1.objective(), s4.objective());
                    assert_eq!(s1.dual_bound(), s4.dual_bound());
                    assert_eq!(s1.node_indices(), s4.node_indices());
                    assert_eq!(s1.edge_indices(), s4.edge_indices());

                    // Valid Arborescence & exact scoring.
                    Arborescence::new(
                        Arc::clone(&graph),
                        s1.root(),
                        s1.orientation(),
                        s1.node_indices().to_vec(),
                        s1.edge_indices().to_vec(),
                    )
                    .unwrap();
                    assert_eq!(
                        score_directed(s1.arborescence(), &problem).unwrap(),
                        s1.objective()
                    );
                    assert!(
                        opt_f64 <= s1.objective(),
                        "trial {trial}, spec {spec:?}: opt {opt_f64} > obj {}",
                        s1.objective()
                    );

                    // All-zero-prize |T| <= 2 must be 100% exact (including root tie-break!).
                    let all_zero_prizes = problem.prizes().iter().all(|&p| p == 0.0);
                    if all_zero_prizes && problem.required_terminals().len() <= 2 {
                        assert_eq!(s1.objective(), opt_f64);
                        assert_eq!(s1.root(), opt_root);
                        assert_eq!(s1.dual_bound(), Some(opt_sum.finish_floor()));
                        assert_ne!(
                            NonnegExactSum::from_f64(s1.dual_bound().unwrap()).cmp_exact(&opt_sum),
                            std::cmp::Ordering::Greater
                        );
                    } else {
                        let lb = s1
                            .dual_bound()
                            .expect("exhaustive unrooted sweep must emit certified dual_bound");
                        assert_ne!(
                            NonnegExactSum::from_f64(lb).cmp_exact(&opt_sum),
                            std::cmp::Ordering::Greater,
                            "trial {trial}, spec {spec:?}: dual_bound {lb} > exact opt {opt_f64}"
                        );
                        assert!(
                            lb <= s1.objective(),
                            "trial {trial}, spec {spec:?}: dual_bound {lb} > obj {}",
                            s1.objective()
                        );
                    }

                    // Orientation symmetry: Out on D equals In on D^rev.
                    let rev_g = reverse_digraph(&graph);
                    let rev_prob = DirectedProblem::new(
                        Arc::clone(&rev_g),
                        prizes.clone(),
                        required.clone(),
                        spec.clone(),
                        orientation.reversed(),
                    )
                    .unwrap();
                    let rev_s = solve_directed_with_options(
                        &rev_prob,
                        DirectedSolveOptions::default()
                            .with_top_k_roots(None)
                            .with_workers(Some(2)),
                    )
                    .unwrap();
                    assert_eq!(rev_s.root(), s1.root());
                    assert_eq!(rev_s.objective(), s1.objective());
                    assert_eq!(rev_s.node_indices(), s1.node_indices());
                    assert_eq!(rev_s.edge_indices(), s1.edge_indices());
                }
            }
        }
    }
}

#[test]
fn di_solver_reuses_workspace_cleanly_across_disjoint_queries_and_errors() {
    let g = Arc::new(
        DiGraph::new(
            10,
            vec![
                [0, 1],
                [1, 2],
                [0, 2],
                [2, 3],
                [5, 6],
                [6, 7],
                [6, 8],
                [8, 9],
            ],
            vec![1.0, 1.5, 4.0, 2.0, 1.0, 1.0, 1.2, 0.8],
        )
        .unwrap(),
    );

    let mut solver = DiSolver::new(Arc::clone(&g));

    // 1. Disjoint component 1 sparse fixed query.
    let q1 = solver
        .prize_collecting_arborescence_sparse(
            &[(0, 1.0), (2, 5.0), (3, 4.0)],
            &[],
            RootSpec::Fixed(0),
            Orientation::Out,
        )
        .unwrap();
    let fresh1 = prize_collecting_arborescence(
        Arc::clone(&g),
        vec![1.0, 0.0, 5.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(q1.objective(), fresh1.objective());
    assert_eq!(q1.node_indices(), fresh1.node_indices());
    assert_eq!(q1.edge_indices(), fresh1.edge_indices());

    // 2. Interleaved errors (duplicate prize node, out-of-range, infeasible) must not corrupt workspace.
    assert_eq!(
        solver
            .prize_collecting_arborescence_sparse(
                &[(1, 2.0), (1, 3.0)],
                &[],
                RootSpec::Any,
                Orientation::Out,
            )
            .unwrap_err(),
        DirectedSolveError::Problem(DirectedProblemError::DuplicatePrizeNode(1))
    );
    assert!(matches!(
        solver.steiner_arborescence(&[9], RootSpec::Fixed(0), Orientation::Out),
        Err(DirectedSolveError::Infeasible {
            root: Some(0),
            unreachable_terminal: 9
        })
    ));

    // 3. Disjoint component 2 sparse unrooted query + multi_source_distances.
    let q2 = solver
        .prize_collecting_arborescence_sparse(
            &[(7, 4.0), (9, 5.0)],
            &[],
            RootSpec::Any,
            Orientation::Out,
        )
        .unwrap();
    let fresh2 = prize_collecting_arborescence(
        Arc::clone(&g),
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 5.0],
        vec![],
        RootSpec::Any,
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(q2.root(), fresh2.root());
    assert_eq!(q2.objective(), fresh2.objective());
    assert_eq!(q2.node_indices(), fresh2.node_indices());
    assert_eq!(q2.edge_indices(), fresh2.edge_indices());

    let d_ws = solver
        .multi_source_distances(&[5], Some(&[7, 9, 0]), None, Orientation::Out)
        .unwrap();
    let d_fresh =
        directed_multi_source_distances(&g, &[5], Some(&[7, 9, 0]), None, Orientation::Out)
            .unwrap();
    assert_eq!(d_ws.distances(), d_fresh.distances());
    assert_eq!(d_ws.nearest_sources_raw(), d_fresh.nearest_sources_raw());

    // 4. Dense query on DiSolver matches fresh solve.
    let dense_prizes = vec![0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let q3 = solver
        .prize_collecting_arborescence(
            &dense_prizes,
            &[2],
            RootSpec::Candidates(vec![0, 1]),
            Orientation::Out,
        )
        .unwrap();
    let fresh3 = prize_collecting_arborescence(
        Arc::clone(&g),
        dense_prizes,
        vec![2],
        RootSpec::Candidates(vec![0, 1]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(q3.root(), fresh3.root());
    assert_eq!(q3.objective(), fresh3.objective());
    assert_eq!(q3.node_indices(), fresh3.node_indices());
}

#[test]
fn di_batch_solver_matches_serial_across_workers_and_reports_lowest_error() {
    let g = Arc::new(
        DiGraph::new(
            8,
            vec![
                [0, 1],
                [1, 2],
                [1, 3],
                [0, 4],
                [4, 5],
                [4, 6],
                [6, 7],
                [2, 5],
            ],
            vec![1.0, 1.5, 2.0, 1.2, 1.0, 0.8, 1.1, 2.5],
        )
        .unwrap(),
    );

    assert_eq!(
        DiBatchSolver::new(Arc::clone(&g), 0).unwrap_err(),
        DirectedBatchError::ZeroWorkers
    );

    // 6 sparse prize queries in CSR layout.
    let offsets = [0, 2, 4, 6, 8, 10, 12];
    let nodes = [2, 3, 5, 7, 1, 6, 0, 7, 2, 5, 3, 6];
    let prizes = [5.0, 4.0, 6.0, 5.0, 3.0, 4.0, 2.0, 7.0, 4.0, 4.0, 5.0, 5.0];
    let prize_batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes).unwrap();

    let mut serial = DiSolver::new(Arc::clone(&g));
    let expected_pc: Vec<_> = (0..6)
        .map(|q| {
            let pairs: Vec<(usize, f64)> = nodes[offsets[q]..offsets[q + 1]]
                .iter()
                .copied()
                .zip(prizes[offsets[q]..offsets[q + 1]].iter().copied())
                .collect();
            serial
                .prize_collecting_arborescence_sparse(&pairs, &[], RootSpec::Any, Orientation::Out)
                .unwrap()
        })
        .collect();

    for workers in [1, 2, 4] {
        let mut batch_solver = DiBatchSolver::new(Arc::clone(&g), workers).unwrap();
        let sols = batch_solver
            .prize_collecting_arborescences_sparse(
                prize_batch,
                &[],
                RootSpec::Any,
                Orientation::Out,
            )
            .unwrap();
        let summary = batch_solver
            .prize_collecting_arborescences_sparse_summary(
                prize_batch,
                &[],
                RootSpec::Any,
                Orientation::Out,
            )
            .unwrap();

        assert_eq!(sols.len(), expected_pc.len());
        assert_eq!(summary.len(), expected_pc.len());
        for (q, (got, exp)) in sols.iter().zip(expected_pc.iter()).enumerate() {
            assert_eq!(got.root(), exp.root(), "workers={workers}, q={q}");
            assert_eq!(got.objective(), exp.objective(), "workers={workers}, q={q}");
            assert_eq!(got.node_indices(), exp.node_indices());
            assert_eq!(got.edge_indices(), exp.edge_indices());
            assert_eq!(summary.objectives()[q], exp.objective());
            assert_eq!(summary.dual_bounds()[q], exp.dual_bound());
            assert_eq!(summary.roots()[q], exp.root());
            assert_eq!(summary.node_counts()[q], exp.node_indices().len());
            assert_eq!(summary.edge_counts()[q], exp.edge_indices().len());
        }
    }

    // TerminalBatch across workers.
    let t_offsets = [0, 2, 4, 7, 8];
    let t_nodes = [2, 3, 5, 7, 2, 3, 5, 7];
    let term_batch = TerminalBatch::new(&t_offsets, &t_nodes).unwrap();
    let expected_st: Vec<_> = (0..4)
        .map(|q| {
            serial
                .steiner_arborescence(
                    &t_nodes[t_offsets[q]..t_offsets[q + 1]],
                    RootSpec::Fixed(0),
                    Orientation::Out,
                )
                .unwrap()
        })
        .collect();

    for workers in [1, 2, 4] {
        let mut batch_solver = DiBatchSolver::new(Arc::clone(&g), workers).unwrap();
        let sols = batch_solver
            .steiner_arborescences(term_batch, RootSpec::Fixed(0), Orientation::Out)
            .unwrap();
        let summary = batch_solver
            .steiner_arborescences_summary(term_batch, RootSpec::Fixed(0), Orientation::Out)
            .unwrap();
        for (q, (got, exp)) in sols.iter().zip(expected_st.iter()).enumerate() {
            assert_eq!(got.objective(), exp.objective());
            assert_eq!(got.dual_bound(), exp.dual_bound());
            assert_eq!(got.node_indices(), exp.node_indices());
            assert_eq!(summary.objectives()[q], exp.objective());
            assert_eq!(summary.dual_bounds()[q], exp.dual_bound());
        }
    }

    // Deterministic lowest-index error reporting: queries 2 and 5 both fail (infeasible / duplicate).
    let bad_offsets = [0, 1, 2, 4, 5, 6, 8];
    let bad_nodes = [2, 3, 1, 1, 5, 7, 4, 4]; // q=2 has dup 1, q=5 has dup 4
    let bad_prizes = [1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0];
    let bad_batch = SparsePrizeBatch::new(&bad_offsets, &bad_nodes, &bad_prizes).unwrap();

    for workers in [1, 2, 4] {
        let mut batch_solver = DiBatchSolver::new(Arc::clone(&g), workers).unwrap();
        let err = batch_solver
            .prize_collecting_arborescences_sparse(
                bad_batch,
                &[],
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap_err();
        assert_eq!(
            err,
            DirectedBatchError::QueryFailed {
                query_index: 2,
                source: DirectedSolveError::Problem(DirectedProblemError::DuplicatePrizeNode(1)),
            },
            "workers={workers} must report lowest failing index 2"
        );
    }
}

#[test]
fn screening_safeguards_cap_diamond_dag_and_preserve_best_singleton() {
    // 1. Reconvergent L=1100 diamond DAG with 0-cost arcs above a single 2.0-prize node
    //    would double-count as 2.0 * 2^1100 (+inf) without capping scc_score at total_prize_cap.
    //    Place a disjoint 10.0-prize singleton vertex so capping ensures the 10.0-prize vertex
    //    is not drowned out by the inflated diamond!
    let layers = 1100usize;
    let mut endpoints = Vec::with_capacity(layers * 4 + 2);
    let mut costs = Vec::with_capacity(layers * 4 + 2);
    // Each layer l has 2 vertices: 2*l and 2*l + 1, connecting to 2*(l+1) and 2*(l+1) + 1.
    for l in 0..layers {
        let a = 2 * l;
        let b = 2 * l + 1;
        let c = 2 * (l + 1);
        let d = 2 * (l + 1) + 1;
        for u in [a, b] {
            for v in [c, d] {
                endpoints.push([u, v]);
                costs.push(0.0);
            }
        }
    }
    let sink = 2 * (layers + 1);
    endpoints.push([2 * layers, sink]);
    costs.push(0.0);
    endpoints.push([2 * layers + 1, sink]);
    costs.push(0.0);

    let big_singleton = sink + 1;
    let n = big_singleton + 1;
    let g = Arc::new(DiGraph::new(n, endpoints, costs).unwrap());

    let mut solver = DiSolver::new(Arc::clone(&g)).with_top_k_roots(Some(1));
    let sol = solver
        .prize_collecting_arborescence_sparse(
            &[(sink, 2.0), (big_singleton, 10.0)],
            &[],
            RootSpec::Any,
            Orientation::Out,
        )
        .unwrap();
    // Picking big_singleton (prize 10.0) omits only sink (prize 2.0) -> exact objective 2.0!
    assert_eq!(sol.root(), big_singleton);
    assert_eq!(sol.objective(), 2.0);
    assert_eq!(sol.node_indices(), &[big_singleton]);

    // 2. Explicit best_singleton preservation under top_k_roots = Some(1) even when another
    //    branching root has a higher heuristic DAG score (due to small discounted children
    //    that turn out unprofitable in exact solving).
    let g2 = Arc::new(DiGraph::new(5, vec![[0, 1], [0, 2], [0, 3]], vec![1.5, 1.5, 1.5]).unwrap());
    // Node 0 has discounted score (2-1.5)*3 = 1.5; singleton 4 has prize 1.2.
    // Now give node 4 prize 5.0 and test top_k_roots=Some(1) when 0 has 3 children of prize 4.0
    // with edge cost 2.0 (score 6.0 > 5.0, actually optimal 6.0 from 0): instead give 4 prize 10.0
    // and ensure 4 is preserved.
    let mut s2 = DiSolver::new(g2).with_top_k_roots(Some(1));
    let sol2 = s2
        .prize_collecting_arborescence_sparse(
            &[(1, 2.0), (2, 2.0), (3, 2.0), (4, 10.0)],
            &[],
            RootSpec::Any,
            Orientation::Out,
        )
        .unwrap();
    assert_eq!(sol2.root(), 4);
    assert_eq!(sol2.objective(), 6.0);
}

#[test]
fn di_batch_solver_supports_dense_prize_matrix_and_validates_length() {
    let g = Arc::new(
        DiGraph::new(
            4,
            vec![[0, 1], [1, 2], [2, 3], [0, 2]],
            vec![1.0, 1.5, 1.0, 4.0],
        )
        .unwrap(),
    );
    let mut batch_solver = DiBatchSolver::new(Arc::clone(&g), 2).unwrap();

    // Dense length mismatch.
    assert_eq!(
        batch_solver
            .prize_collecting_arborescences_dense(
                &[1.0, 2.0, 3.0],
                1,
                &[],
                RootSpec::Any,
                Orientation::Out
            )
            .unwrap_err(),
        DirectedBatchError::DenseLengthMismatch {
            num_values: 3,
            expected_values: 4,
        }
    );

    // 2 queries x 4 vertices row-major dense prize matrix.
    let dense = vec![
        5.0, 0.0, 4.0, 0.0, // q0
        0.0, 3.0, 0.0, 6.0, // q1
    ];
    let sols = batch_solver
        .prize_collecting_arborescences_dense(&dense, 2, &[], RootSpec::Any, Orientation::Out)
        .unwrap();
    let summary = batch_solver
        .prize_collecting_arborescences_dense_summary(
            &dense,
            2,
            &[],
            RootSpec::Any,
            Orientation::Out,
        )
        .unwrap();

    let mut serial = DiSolver::new(Arc::clone(&g));
    for (q, sol) in sols.iter().enumerate() {
        let row = &dense[q * 4..(q + 1) * 4];
        let exp = serial
            .prize_collecting_arborescence(row, &[], RootSpec::Any, Orientation::Out)
            .unwrap();
        assert_eq!(sol.root(), exp.root());
        assert_eq!(sol.objective(), exp.objective());
        assert_eq!(sol.node_indices(), exp.node_indices());
        assert_eq!(summary.objectives()[q], exp.objective());
        assert_eq!(summary.roots()[q], exp.root());
    }
}

#[test]
fn candidates_zero_cost_chain_one_and_two_terminals_no_panic_and_smallest_root() {
    // Audit Bug 1 (|T| == 1): candidate root 1 reaches candidate root 3 at cost 0.0.
    let g1 = Arc::new(DiGraph::new(4, vec![[1, 3], [3, 2]], vec![0.0, 1.0]).unwrap());
    let sol1 = steiner_arborescence(
        Arc::clone(&g1),
        vec![2],
        RootSpec::Candidates(vec![1, 3]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol1.root(), 1);
    assert_eq!(sol1.objective(), 1.0);
    assert_eq!(sol1.dual_bound(), Some(1.0));
    assert_eq!(sol1.node_indices(), &[1, 2, 3]);
    assert_eq!(sol1.edge_indices(), &[0, 1]);
    Arborescence::new(
        Arc::clone(&g1),
        sol1.root(),
        Orientation::Out,
        sol1.node_indices().to_vec(),
        sol1.edge_indices().to_vec(),
    )
    .unwrap();

    // Multi-hop zero-cost candidate chain + Orientation::In mirror.
    let g_chain =
        Arc::new(DiGraph::new(5, vec![[0, 2], [2, 4], [4, 3]], vec![0.0, 0.0, 1.5]).unwrap());
    let sol_chain = steiner_arborescence(
        Arc::clone(&g_chain),
        vec![3],
        RootSpec::Candidates(vec![4, 2, 0]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol_chain.root(), 0);
    assert_eq!(sol_chain.objective(), 1.5);
    assert_eq!(sol_chain.node_indices(), &[0, 2, 3, 4]);

    let g_chain_in = reverse_digraph(&g_chain);
    let sol_chain_in = steiner_arborescence(
        Arc::clone(&g_chain_in),
        vec![3],
        RootSpec::Candidates(vec![4, 2, 0]),
        Orientation::In,
    )
    .unwrap();
    assert_eq!(sol_chain_in.root(), 0);
    assert_eq!(sol_chain_in.objective(), 1.5);

    // Audit Bug 2 (|T| == 2): non-source branching vertex reached via zero-cost candidate chain.
    let g2 = Arc::new(
        DiGraph::new(
            6,
            vec![[1, 3], [3, 2], [2, 4], [2, 5]],
            vec![0.0, 1.0, 1.0, 1.0],
        )
        .unwrap(),
    );
    let sol2 = steiner_arborescence(
        Arc::clone(&g2),
        vec![4, 5],
        RootSpec::Candidates(vec![1, 3]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol2.root(), 1);
    assert_eq!(sol2.objective(), 3.0);
    assert_eq!(sol2.dual_bound(), Some(3.0));
    assert_eq!(sol2.node_indices(), &[1, 2, 3, 4, 5]);
    Arborescence::new(
        Arc::clone(&g2),
        sol2.root(),
        Orientation::Out,
        sol2.node_indices().to_vec(),
        sol2.edge_indices().to_vec(),
    )
    .unwrap();

    // Branching vertex `best_v = 3` is itself an original candidate root, reached at cost 0.0
    // from smaller candidate root `1`, plus an unrelated overflowing branch `(1 -> 0 -> 5_dead)`.
    let g3 = Arc::new(
        DiGraph::new(
            7,
            vec![[1, 3], [3, 4], [3, 5], [1, 0], [0, 6]],
            vec![0.0, 1.0, 1.0, f64::MAX, f64::MAX],
        )
        .unwrap(),
    );
    let sol3 = steiner_arborescence(
        Arc::clone(&g3),
        vec![4, 5],
        RootSpec::Candidates(vec![1, 3]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol3.root(), 1);
    assert_eq!(sol3.objective(), 2.0);
    assert_eq!(sol3.dual_bound(), Some(2.0));
    assert_eq!(sol3.node_indices(), &[1, 3, 4, 5]);
    Arborescence::new(
        Arc::clone(&g3),
        sol3.root(),
        Orientation::Out,
        sol3.node_indices().to_vec(),
        sol3.edge_indices().to_vec(),
    )
    .unwrap();
}

#[test]
fn exact_small_terminal_fast_paths_floor_dual_bound_below_exact_sum() {
    // 0.1_f64 + 0.2_f64 rounds UP to 0.30000000000000004 (strictly above exact binary sum),
    // so finish() = 0.30000000000000004 while certified finish_floor() = 0.3.
    let g1 = Arc::new(DiGraph::new(3, vec![[0, 1], [1, 2]], vec![0.1, 0.2]).unwrap());
    let mut exact_12 = NonnegExactSum::new();
    exact_12.add(0.1);
    exact_12.add(0.2);
    let expected_obj = exact_12.clone().finish().unwrap();
    let expected_lb = exact_12.finish_floor();
    assert!(expected_lb < expected_obj);
    assert_eq!(expected_obj, 0.1_f64 + 0.2_f64);
    assert_eq!(expected_lb, 0.3_f64);

    // 1. Fixed |T| == 1
    let s_fix1 = steiner_arborescence(
        Arc::clone(&g1),
        vec![2],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(s_fix1.objective(), expected_obj);
    assert_eq!(s_fix1.dual_bound(), Some(expected_lb));

    // 2. Candidates |T| == 1
    let s_cand1 = steiner_arborescence(
        Arc::clone(&g1),
        vec![2],
        RootSpec::Candidates(vec![0]),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(s_cand1.objective(), expected_obj);
    assert_eq!(s_cand1.dual_bound(), Some(expected_lb));

    // 3. Fixed |T| == 2, Any |T| == 2, Candidates |T| == 2 (0 -> 1: 0.1, 0 -> 2: 0.2)
    let g2 = Arc::new(DiGraph::new(3, vec![[0, 1], [0, 2]], vec![0.1, 0.2]).unwrap());
    for spec in [
        RootSpec::Fixed(0),
        RootSpec::Any,
        RootSpec::Candidates(vec![0]),
    ] {
        let s2 = steiner_arborescence(Arc::clone(&g2), vec![1, 2], spec, Orientation::Out).unwrap();
        assert_eq!(s2.objective(), expected_obj);
        assert_eq!(s2.dual_bound(), Some(expected_lb));
        assert_ne!(
            NonnegExactSum::from_f64(s2.dual_bound().unwrap()).cmp_exact(&exact_12),
            std::cmp::Ordering::Greater
        );
    }
}

#[test]
fn extractor_best_dominates_reverse_sph_and_edmonds_on_same_dual() {
    let mut rng = SplitMix64::new(0xB357_E172_A110_0001);
    for _ in 0..40 {
        let n = 6 + rng.gen_range(5);
        let m = 2 * n + rng.gen_range(2 * n);
        let mut endpoints = Vec::with_capacity(m);
        let mut costs = Vec::with_capacity(m);
        for v in 1..n {
            endpoints.push([rng.gen_range(v), v]);
            costs.push(1.0 + rng.gen_range(8) as f64);
        }
        for _ in 0..m {
            let u = rng.gen_range(n);
            let v = rng.gen_range(n);
            if u != v {
                endpoints.push([u, v]);
                costs.push(0.5 * (1 + rng.gen_range(12)) as f64);
            }
        }
        let g = Arc::new(DiGraph::new(n, endpoints, costs).unwrap());
        let prizes: Vec<f64> = (0..n)
            .map(|i| {
                if i == 0 || rng.gen_range(2) == 0 {
                    0.0
                } else {
                    1.0 + rng.gen_range(10) as f64
                }
            })
            .collect();
        let prob = DirectedProblem::new(
            Arc::clone(&g),
            prizes,
            vec![],
            RootSpec::Fixed(0),
            Orientation::Out,
        )
        .unwrap();

        let s_rev = solve_directed_with_extractor(&prob, Extractor::ReverseSph).unwrap();
        let s_edm = solve_directed_with_extractor(&prob, Extractor::Edmonds).unwrap();
        let s_best = solve_directed_with_extractor(&prob, Extractor::Best).unwrap();

        assert_eq!(s_best.dual_bound(), s_rev.dual_bound());
        assert!(s_best.objective() <= s_rev.objective());
        assert!(s_best.objective() <= s_edm.objective());
        assert_eq!(s_best.objective(), s_rev.objective().min(s_edm.objective()));

        // Standalone experimental::extract_arborescence with Extractor::Best
        let dual = dual_ascent(&prob).unwrap();
        let c_rev = extract_arborescence(&dual, &prob, Extractor::ReverseSph).unwrap();
        let c_edm = extract_arborescence(&dual, &prob, Extractor::Edmonds).unwrap();
        let c_best = extract_arborescence(&dual, &prob, Extractor::Best).unwrap();
        let o_rev = score_directed(&c_rev, &prob).unwrap();
        let o_edm = score_directed(&c_edm, &prob).unwrap();
        let o_best = score_directed(&c_best, &prob).unwrap();
        assert_eq!(o_best, o_rev.min(o_edm));
    }
}

#[test]
fn directed_edge_cost_overrides_and_masks_match_fresh_digraph_bit_for_bit() {
    use crate::{DirectedBatchError, EdgeCosts};

    let n = 8usize;
    let endpoints = vec![
        [0, 1],
        [0, 2],
        [1, 3],
        [2, 3],
        [2, 4],
        [3, 4],
        [3, 5],
        [4, 5],
        [5, 6],
        [4, 6],
        [6, 7],
        [5, 7],
    ];
    let m = endpoints.len();
    let default_costs = vec![10.0; m];
    let alt_costs = vec![1.0, 2.5, 0.5, 1.5, 0.5, 3.0, 1.0, 0.75, 2.0, 0.5, 0.5, 2.5];
    let mut neg_zero_costs = alt_costs.clone();
    neg_zero_costs[0] = -0.0;
    neg_zero_costs[4] = -0.0;
    let mut pos_zero_costs = alt_costs.clone();
    pos_zero_costs[0] = 0.0;
    pos_zero_costs[4] = 0.0;

    let base_g = Arc::new(DiGraph::new(n, endpoints.clone(), default_costs).unwrap());
    let alt_g = Arc::new(DiGraph::new(n, endpoints.clone(), alt_costs.clone()).unwrap());
    let zero_g = Arc::new(DiGraph::new(n, endpoints, pos_zero_costs).unwrap());

    let prizes = vec![0.0, 0.0, 1.0, 4.0, 3.0, 0.0, 5.0, 4.0];

    for extractor in [
        Extractor::ReverseSph,
        Extractor::Edmonds,
        Extractor::ShortestPath,
        Extractor::Best,
    ] {
        let mut base_solver = DiSolver::new(Arc::clone(&base_g)).with_extractor(extractor);
        let mut alt_solver = DiSolver::new(Arc::clone(&alt_g)).with_extractor(extractor);
        let mut zero_solver = DiSolver::new(Arc::clone(&zero_g)).with_extractor(extractor);

        for (override_costs, ref_solver) in [
            (alt_costs.as_slice(), &mut alt_solver),
            (neg_zero_costs.as_slice(), &mut zero_solver),
        ] {
            for orientation in [Orientation::Out, Orientation::In] {
                let root_specs = match orientation {
                    Orientation::Out => vec![
                        RootSpec::Fixed(0),
                        RootSpec::Candidates(vec![0, 2]),
                        RootSpec::Any,
                    ],
                    Orientation::In => vec![
                        RootSpec::Fixed(7),
                        RootSpec::Candidates(vec![6, 7]),
                        RootSpec::Any,
                    ],
                };
                for root_spec in root_specs {
                    let got = base_solver
                        .prize_collecting_arborescence_with_edge_costs(
                            &prizes,
                            Some(override_costs),
                            &[],
                            root_spec.clone(),
                            orientation,
                        )
                        .unwrap();
                    let exp = ref_solver
                        .prize_collecting_arborescence(&prizes, &[], root_spec.clone(), orientation)
                        .unwrap();
                    assert_eq!(got.root(), exp.root());
                    assert_eq!(got.node_indices(), exp.node_indices());
                    assert_eq!(got.edge_indices(), exp.edge_indices());
                    assert_eq!(got.objective().to_bits(), exp.objective().to_bits());
                    assert_eq!(got.dual_bound(), exp.dual_bound());
                }

                // Exact |T| <= 2 and heuristic |T| = 3 steiner_arborescence.
                let (r, t_small, t_many) = match orientation {
                    Orientation::Out => (RootSpec::Fixed(0), vec![5, 7], vec![3, 5, 7]),
                    Orientation::In => (RootSpec::Fixed(7), vec![0, 2], vec![0, 2, 3]),
                };
                for terms in [&t_small, &t_many] {
                    let got_st = base_solver
                        .steiner_arborescence_with_edge_costs(
                            terms,
                            Some(override_costs),
                            r.clone(),
                            orientation,
                        )
                        .unwrap();
                    let exp_st = ref_solver
                        .steiner_arborescence(terms, r.clone(), orientation)
                        .unwrap();
                    assert_eq!(got_st.node_indices(), exp_st.node_indices());
                    assert_eq!(got_st.edge_indices(), exp_st.edge_indices());
                    assert_eq!(got_st.objective().to_bits(), exp_st.objective().to_bits());
                    assert_eq!(got_st.dual_bound(), exp_st.dual_bound());
                }
            }
        }
    }

    // Directed multi_source_distances override parity.
    let mut ds_base = DiSolver::new(Arc::clone(&base_g));
    let mut ds_alt = DiSolver::new(Arc::clone(&alt_g));
    assert_eq!(
        ds_base
            .multi_source_distances_with_edge_costs(
                &[0],
                None,
                None,
                Orientation::Out,
                Some(&alt_costs)
            )
            .unwrap(),
        ds_alt
            .multi_source_distances(&[0], None, None, Orientation::Out)
            .unwrap()
    );

    // DiBatchSolver shared & per-query edge costs + DirectedBatchMasks parity across workers.
    let num_queries = 6usize;
    let mut dense_prizes = Vec::with_capacity(num_queries * n);
    let mut per_query_costs = Vec::with_capacity(num_queries * m);
    for q in 0..num_queries {
        for v in 0..n {
            dense_prizes.push(if (v + q) % 2 == 0 {
                0.0
            } else {
                3.0 + v as f64
            });
        }
        for &c in &alt_costs {
            per_query_costs.push(c * (1.0 + 0.1 * q as f64));
        }
    }

    for workers in [1, 2, 4] {
        let mut dbs = DiBatchSolver::new(Arc::clone(&base_g), workers).unwrap();
        let sols = dbs
            .prize_collecting_arborescences_dense_with_edge_costs(
                &dense_prizes,
                num_queries,
                EdgeCosts::PerQuery(&per_query_costs),
                &[],
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap();
        let masks = dbs
            .prize_collecting_arborescences_dense_masks(
                &dense_prizes,
                num_queries,
                EdgeCosts::PerQuery(&per_query_costs),
                &[],
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap();
        assert_eq!(masks.len(), num_queries);
        assert_eq!(masks.num_nodes(), n);
        assert_eq!(masks.num_edges(), m);
        for (q, sol) in sols.iter().enumerate() {
            assert_eq!(masks.objectives()[q].to_bits(), sol.objective().to_bits());
            assert_eq!(masks.dual_bounds()[q], sol.dual_bound());
            assert_eq!(masks.roots()[q], sol.root());
            let n_row = &masks.node_mask()[q * n..(q + 1) * n];
            let e_row = &masks.edge_mask()[q * m..(q + 1) * m];
            let got_nodes: Vec<usize> = n_row
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (b == 1).then_some(i))
                .collect();
            let mut got_edges: Vec<usize> = e_row
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (b == 1).then_some(i))
                .collect();
            let mut exp_edges = sol.edge_indices().to_vec();
            got_edges.sort_unstable();
            exp_edges.sort_unstable();
            assert_eq!(got_nodes, sol.node_indices());
            assert_eq!(got_edges, exp_edges);
        }

        // Lowest failing query index on invalid per-query arc costs.
        let mut bad_pq = per_query_costs.clone();
        bad_pq[2 * m] = -0.5;
        bad_pq[4 * m + 1] = f64::INFINITY;
        let err = dbs
            .prize_collecting_arborescences_dense_masks(
                &dense_prizes,
                num_queries,
                EdgeCosts::PerQuery(&bad_pq),
                &[],
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap_err();
        assert!(
            matches!(err, DirectedBatchError::QueryFailed { query_index: 2, .. }),
            "workers={workers} returned {err:?}"
        );

        // DirectedBatchCounts matches mask sums, objectives, dual_bounds, and roots.
        let counts_dn = dbs
            .prize_collecting_arborescences_dense_counts(
                &dense_prizes,
                num_queries,
                EdgeCosts::PerQuery(&per_query_costs),
                &[],
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap();
        let mut exp_nc = vec![0u32; n];
        let mut exp_ec = vec![0u32; m];
        for q in 0..num_queries {
            for (i, &b) in masks.node_mask()[q * n..(q + 1) * n].iter().enumerate() {
                exp_nc[i] += u32::from(b);
            }
            for (i, &b) in masks.edge_mask()[q * m..(q + 1) * m].iter().enumerate() {
                exp_ec[i] += u32::from(b);
            }
        }
        assert_eq!(counts_dn.len(), num_queries);
        assert_eq!(counts_dn.num_nodes(), n);
        assert_eq!(counts_dn.num_edges(), m);
        assert_eq!(counts_dn.node_counts(), exp_nc.as_slice());
        assert_eq!(counts_dn.edge_counts(), exp_ec.as_slice());
        assert_eq!(counts_dn.objectives(), masks.objectives());
        assert_eq!(counts_dn.dual_bounds(), masks.dual_bounds());
        assert_eq!(counts_dn.roots(), masks.roots());

        // Sparse prize counts and mandatory Steiner arborescence counts.
        let mut sp_offsets = vec![0usize];
        let mut sp_nodes = Vec::new();
        let mut sp_prizes = Vec::new();
        let mut term_offsets = vec![0usize];
        let mut terms = Vec::new();
        for q in 0..num_queries {
            for u in 0..n {
                let p = dense_prizes[q * n + u];
                if p > 0.0 {
                    sp_nodes.push(u);
                    sp_prizes.push(p);
                    terms.push(u);
                }
            }
            sp_offsets.push(sp_nodes.len());
            term_offsets.push(terms.len());
        }
        let sp_batch = SparsePrizeBatch::new(&sp_offsets, &sp_nodes, &sp_prizes).unwrap();
        let counts_sp = dbs
            .prize_collecting_arborescences_sparse_counts(
                sp_batch,
                EdgeCosts::PerQuery(&per_query_costs),
                &[],
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap();
        assert_eq!(counts_sp, counts_dn);

        let term_batch = TerminalBatch::new(&term_offsets, &terms).unwrap();
        let st_masks = dbs
            .steiner_arborescences_masks(
                term_batch,
                EdgeCosts::PerQuery(&per_query_costs),
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap();
        let st_counts = dbs
            .steiner_arborescences_counts(
                term_batch,
                EdgeCosts::PerQuery(&per_query_costs),
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap();
        let mut exp_st_nc = vec![0u32; n];
        let mut exp_st_ec = vec![0u32; m];
        for q in 0..num_queries {
            for (i, &b) in st_masks.node_mask()[q * n..(q + 1) * n].iter().enumerate() {
                exp_st_nc[i] += u32::from(b);
            }
            for (i, &b) in st_masks.edge_mask()[q * m..(q + 1) * m].iter().enumerate() {
                exp_st_ec[i] += u32::from(b);
            }
        }
        assert_eq!(st_counts.node_counts(), exp_st_nc.as_slice());
        assert_eq!(st_counts.edge_counts(), exp_st_ec.as_slice());
        assert_eq!(st_counts.objectives(), st_masks.objectives());
        assert_eq!(st_counts.dual_bounds(), st_masks.dual_bounds());
        assert_eq!(st_counts.roots(), st_masks.roots());

        // Empty batch returns zeroed node/edge count arrays.
        let empty_counts = dbs
            .prize_collecting_arborescences_dense_counts(
                &[],
                0,
                EdgeCosts::Default,
                &[],
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap();
        assert!(empty_counts.is_empty());
        assert_eq!(empty_counts.node_counts(), vec![0u32; n].as_slice());
        assert_eq!(empty_counts.edge_counts(), vec![0u32; m].as_slice());

        // Deterministic lowest failing query index for counts.
        let err_c = dbs
            .prize_collecting_arborescences_dense_counts(
                &dense_prizes,
                num_queries,
                EdgeCosts::PerQuery(&bad_pq),
                &[],
                RootSpec::Fixed(0),
                Orientation::Out,
            )
            .unwrap_err();
        assert!(
            matches!(
                err_c,
                DirectedBatchError::QueryFailed { query_index: 2, .. }
            ),
            "workers={workers} returned {err_c:?}"
        );
    }
}

#[test]
fn reverse_sph_fallback_zero_cost_preserves_seeded_tree_vertices() {
    // 65-vertex zero-cost graph that triggers the ReverseSph work-budget fallback
    // with seeded tree vertices interconnected by zero-cost arcs.
    let r = 32usize;
    let n = 65usize;
    let ts: Vec<usize> = (r + 1..n).collect();
    let mut es: Vec<[usize; 2]> = ts.iter().map(|&t| [r, t]).collect();
    es.push([r, 0]);
    es.extend((0..r - 1).map(|x| [x, x + 1]));
    es.extend(ts.iter().map(|&t| [r - 1, t]));
    let dg = Arc::new(DiGraph::new(n, es.clone(), vec![0.0; es.len()]).unwrap());

    let sol = steiner_arborescence(dg, ts.clone(), RootSpec::Fixed(r), Orientation::Out).unwrap();
    assert_eq!(sol.objective(), 0.0);
    assert!(ts.iter().all(|v| sol.node_indices().contains(v)));
}

#[test]
fn best_extractor_allows_rerooting_below_fixed_root_dual_bound() {
    // When pruning can re-root (`RootSpec::Any` / `RootSpec::Candidates`), the
    // fixed-root dual lower bound does not certify ReverseSph optimality over Edmonds.
    let g = Arc::new(
        DiGraph::new(
            5,
            vec![[0, 1], [1, 3], [2, 0], [2, 3], [3, 4]],
            vec![3.0, 0.0, 4.0, 3.0, 1.0],
        )
        .unwrap(),
    );
    for root_spec in [RootSpec::Any, RootSpec::Candidates(vec![0, 1, 2, 3, 4])] {
        let p = DirectedProblem::new(
            Arc::clone(&g),
            vec![0.0, 4.0, 6.0, 2.0, 3.0],
            vec![],
            root_spec,
            Orientation::Out,
        )
        .unwrap();
        let obj = |ext| {
            solve_directed_with_options(
                &p,
                DirectedSolveOptions::new()
                    .with_top_k_roots(Some(1))
                    .with_extractor(ext),
            )
            .unwrap()
            .objective()
        };
        let rev = obj(Extractor::ReverseSph);
        let edm = obj(Extractor::Edmonds);
        let best = obj(Extractor::Best);
        assert_eq!(best, rev.min(edm));
        assert_eq!(best, 7.0);
    }
}

#[test]
fn dual_ascent_long_chain_maintains_exact_forward_reachability_and_optimum() {
    for weight in [0.0, 1.0] {
        let n = 512usize;
        let edges: Vec<[usize; 2]> = (0..n).map(|i| [i + 1, i]).collect();
        let g = Arc::new(DiGraph::new(n + 1, edges, vec![weight; n]).unwrap());
        let terminals: Vec<usize> = (0..n).collect();
        let mut solver = DiSolver::new(g);
        let sol = solver
            .steiner_arborescence(&terminals, RootSpec::Fixed(n), Orientation::Out)
            .unwrap();
        assert_eq!(sol.objective(), weight * n as f64);
        assert_eq!(sol.dual_bound(), Some(weight * n as f64));
        assert_eq!(sol.node_indices().len(), n + 1);
    }
}

#[test]
fn automatic_root_screening_blocked_bitset_handles_over_256_required_sccs() {
    // 300 distinct required SCCs spanning two 256-bit blocks (0..256 and 256..300):
    // - root 0 reaches intermediate hub 1 (reaches 2..258) and hub 2 (reaches 258..302),
    //   so hub 1 fails block 1 (after passing block 0), hub 2 fails block 0 (even though
    //   it bridges root 0 to block 1!), and ONLY root 0 reaches all 300 required SCCs.
    let num_req = 300usize;
    let n = 3 + num_req;
    let mut edges = vec![[0, 1], [0, 2]];
    let mut terminals = Vec::with_capacity(num_req);
    for i in 0..num_req {
        let v = 3 + i;
        terminals.push(v);
        if i < 200 {
            edges.push([1, v]);
        } else {
            edges.push([2, v]);
        }
    }
    let costs = vec![1.0; edges.len()];
    let dg = Arc::new(DiGraph::new(n, edges.clone(), costs.clone()).unwrap());
    let sol = steiner_arborescence(dg, terminals.clone(), RootSpec::Any, Orientation::Out).unwrap();
    assert_eq!(sol.root(), 0);
    assert_eq!(sol.objective(), (2 + num_req) as f64);

    // Removing [0, 2] makes block 1 unreachable from any common ancestor -> Infeasible.
    let infeasible_edges: Vec<[usize; 2]> = edges.into_iter().filter(|&e| e != [0, 2]).collect();
    let infeasible_dg = Arc::new(
        DiGraph::new(
            n,
            infeasible_edges.clone(),
            vec![1.0; infeasible_edges.len()],
        )
        .unwrap(),
    );
    let err = steiner_arborescence(infeasible_dg, terminals, RootSpec::Any, Orientation::Out)
        .unwrap_err();
    assert!(matches!(
        err,
        DirectedSolveError::Infeasible { root: None, .. }
    ));
}

#[test]
fn edmonds_handles_deep_nested_cycles_iteratively_and_exactly() {
    // 2000 nested 2-cycles around vertex 0, anchored by root = n -> 0.
    // Recursive Edmonds would recurse ~2000 levels and run in O(n^2) time.
    let n = 2000usize;
    let mut edges = Vec::with_capacity(2 * n);
    let mut costs = Vec::with_capacity(2 * n);
    for i in 1..n {
        edges.push([0, i]);
        costs.push(0.0);
        edges.push([i, 0]);
        costs.push(0.0);
    }
    edges.push([n, 0]);
    costs.push(0.0);
    let g = Arc::new(DiGraph::new(n + 1, edges, costs).unwrap());
    let mut solver = DiSolver::new(g).with_extractor(Extractor::Edmonds);
    let sol = solver
        .steiner_arborescence(&[1, 2, n - 1], RootSpec::Fixed(n), Orientation::Out)
        .unwrap();
    assert_eq!(sol.objective(), 0.0);
    assert_eq!(sol.root(), n);
}

#[test]
fn edmonds_contraction_preserves_exact_cost_order_across_extreme_scales() {
    // 1. Two-scale counterexample where naive f64 subtraction rounds both M - 1 and M - 2 to M.
    let m = 2.0_f64.powi(56);
    let g = Arc::new(
        DiGraph::new(
            4,
            vec![[0, 2], [0, 1], [1, 2], [2, 1], [0, 3], [0, 1], [0, 2]],
            vec![m, m, 1.0, 2.0, 7.0, m * 2.0, m * 2.0],
        )
        .unwrap(),
    );
    let p = DirectedProblem::new(
        g,
        vec![0.0; 4],
        vec![1, 2, 3],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    let dual = dual_ascent(&p).unwrap();
    assert_eq!(&dual.reduced_costs()[..5], &[0.0; 5]);
    let arb = extract_arborescence(&dual, &p, Extractor::Edmonds).unwrap();
    // Arcs 1, 2, 4 cost M + 8 (rounds to M); arcs 0, 3, 4 cost M + 9 (rounds to M + 16).
    assert_eq!(score_directed(&arb, &p).unwrap(), m);

    // 2. Three-scale nested contraction (2^150, 2^80, 1.0) requiring >2 expansion limbs.
    let big = 2.0_f64.powi(150);
    let mid = 2.0_f64.powi(80);
    // Inner cycle {1, 2} with costs 1.0 (1->2) and 2.0 (2->1).
    // Outer cycle {{1, 2}, 3}: 3->1 (mid), 3->2 (mid), 1->3 (mid).
    // Entry from root 0: 0->2 (big) vs 0->1 (big), where 0->1 saves 2.0 instead of 1.0.
    let g3 = Arc::new(
        DiGraph::new(
            4,
            vec![[0, 2], [0, 1], [1, 2], [2, 1], [3, 1], [1, 3]],
            vec![big, big, 1.0, 2.0, mid, mid],
        )
        .unwrap(),
    );
    let p3 = DirectedProblem::new(
        g3,
        vec![0.0; 4],
        vec![1, 2, 3],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    // Force all arcs tight by passing zero reduced costs directly via a zero-cost dual?
    // Or test via extract_arborescence on a problem where dual_ascent makes all arcs tight
    // or check directly that Edmonds picks 0->1 (arc 1) + 1->2 (arc 2) + 1->3 (arc 5).
    let dual3 = dual_ascent(&p3).unwrap();
    let arb3 = extract_arborescence(&dual3, &p3, Extractor::Edmonds).unwrap();
    assert!(
        arb3.edge_indices().contains(&1),
        "expected cheaper entry arc 0->1"
    );
    assert!(
        arb3.edge_indices().contains(&2),
        "expected inner cycle arc 1->2"
    );
}

#[test]
fn original_cost_spt_safeguard_fixes_tight_chain_shortcut_for_all_extractors() {
    // 3 mandatory terminals on a DAG where Wong dual ascent tightens the entire
    // unit-cost chain (cost n) while leaving the direct shortcut [0, z] at rc = delta.
    // The original-cost SPT uses 0 -> v(1) -> 1 (cost 1.0) and 0 -> z -> w (cost 1 + delta),
    // bounding the objective at 2 + delta (< k * OPT = 3 * (1 + delta)) for any chain length n.
    for n in [50usize, 200usize] {
        let delta = 0.001_f64;
        let v = |i: usize| 2 * i;
        let z = v(n);
        let w = z + 1;

        let mut edges = vec![[0, v(1)], [0, z], [z, w], [w, 1]];
        let mut costs = vec![1.0, 1.0 + delta, 0.0, 0.0];
        for i in 1..n {
            let u = v(i) + 1;
            edges.extend([[v(i), u], [u, v(i + 1)], [v(i), 1], [v(i), z], [v(i), w]]);
            costs.extend([0.0, 1.0, 0.0, n as f64 + 10.0, n as f64 + 10.0]);
        }
        let g = Arc::new(DiGraph::new(w + 1, edges, costs).unwrap());
        let p = DirectedProblem::new(
            g,
            vec![0.0; w + 1],
            vec![1, z, w],
            RootSpec::Fixed(0),
            Orientation::Out,
        )
        .unwrap();

        let dual = dual_ascent(&p).unwrap();
        assert_eq!(dual.dual_bound(), 1.0);
        assert!(dual.reduced_costs()[1] > 0.0);

        let expected_spt = 2.0 + delta;
        for ext in [
            Extractor::ReverseSph,
            Extractor::Edmonds,
            Extractor::ShortestPath,
            Extractor::Best,
        ] {
            let sol = solve_directed_with_extractor(&p, ext).unwrap();
            assert_eq!(sol.dual_bound(), Some(1.0));
            assert!(
                (sol.objective() - expected_spt).abs() <= 1e-12,
                "n={n}, {ext:?} objective {} expected {expected_spt}",
                sol.objective(),
            );
            assert!(sol.objective() <= 3.0 * (1.0 + delta));
        }
    }
}

#[test]
fn original_cost_spt_safeguard_prunes_unprofitable_prize_collecting_branches() {
    // Same chain-vs-shortcut structure with optional prized terminals (pi = 100.0)
    // plus an extra unprofitable priced leaf (cost 50.0, prize 2.0) that strong pruning
    // on the SPT must discard.
    let n = 20usize;
    let delta = 0.01_f64;
    let v = |i: usize| 2 * i;
    let z = v(n);
    let w = z + 1;
    let decoy = w + 1;

    let mut edges = vec![[0, v(1)], [0, z], [z, w], [w, 1], [0, decoy]];
    let mut costs = vec![1.0, 1.0 + delta, 0.0, 0.0, 50.0];
    for i in 1..n {
        let u = v(i) + 1;
        edges.extend([[v(i), u], [u, v(i + 1)], [v(i), 1], [v(i), z], [v(i), w]]);
        costs.extend([0.0, 1.0, 0.0, n as f64 + 10.0, n as f64 + 10.0]);
    }
    let mut prizes = vec![0.0; decoy + 1];
    prizes[1] = 100.0;
    prizes[z] = 100.0;
    prizes[w] = 100.0;
    prizes[decoy] = 2.0;

    let g = Arc::new(DiGraph::new(decoy + 1, edges, costs).unwrap());
    let p = DirectedProblem::new(g, prizes, vec![], RootSpec::Fixed(0), Orientation::Out).unwrap();
    let sol = solve_directed(&p).unwrap();

    // Pruned SPT takes 0 -> v(1) -> 1 (1.0) + 0 -> z -> w (1 + delta) and omits decoy (+2.0),
    // instead of the 20-edge chain (20.0 + 2.0).
    let expected = 2.0 + delta + 2.0;
    assert!((sol.objective() - expected).abs() <= 1e-12);
    assert!(!sol.node_indices().contains(&decoy));
    assert!(sol.dual_bound().unwrap() <= sol.objective());
}

#[test]
fn unrooted_screening_handles_all_terminals_up_to_32_and_includes_trailing_endpoint() {
    // Test both 9 terminals (all sampled exactly) and 40 terminals (> 32, where
    // endpoint-inclusive sampling must still include the last terminal index 39).
    for num_terminals in [9usize, 40usize] {
        let num_roots = 65usize;
        let penalty = 1_000_000.0;
        let n = num_roots + num_terminals;
        let last_t = n - 1;

        let mut edges = Vec::with_capacity(num_roots * num_terminals);
        let mut costs = Vec::with_capacity(num_roots * num_terminals);
        for r in 0..num_roots {
            for t in num_roots..n {
                let c = if r == num_roots - 1 {
                    1.0
                } else if t == last_t {
                    penalty
                } else {
                    0.0
                };
                edges.push([r, t]);
                costs.push(c);
            }
        }
        let g = Arc::new(DiGraph::new(n, edges, costs).unwrap());
        let p = DirectedProblem::new(
            g,
            vec![0.0; n],
            (num_roots..n).collect(),
            RootSpec::Any,
            Orientation::Out,
        )
        .unwrap();

        // Default top_k_roots = 64 truncates 65 -> 64, so dual_bound must be None,
        // yet the optimal root 64 must be ranked first and selected.
        let sol_default =
            solve_directed_with_options(&p, DirectedSolveOptions::default().with_workers(Some(1)))
                .unwrap();
        assert_eq!(sol_default.root(), num_roots - 1);
        assert_eq!(sol_default.objective(), num_terminals as f64);
        assert_eq!(sol_default.dual_bound(), None);

        // Exhaustive top_k_roots = None certifies a valid global dual bound.
        let sol_all_w1 = solve_directed_with_options(
            &p,
            DirectedSolveOptions::default()
                .with_top_k_roots(None)
                .with_workers(Some(1)),
        )
        .unwrap();
        let sol_all_w4 = solve_directed_with_options(
            &p,
            DirectedSolveOptions::default()
                .with_top_k_roots(None)
                .with_workers(Some(4)),
        )
        .unwrap();
        assert_eq!(sol_all_w1.root(), num_roots - 1);
        assert_eq!(sol_all_w1.objective(), num_terminals as f64);
        assert_eq!(sol_all_w1.dual_bound(), Some(num_terminals as f64));
        assert_eq!(sol_all_w1.root(), sol_all_w4.root());
        assert_eq!(sol_all_w1.objective(), sol_all_w4.objective());
        assert_eq!(sol_all_w1.dual_bound(), sol_all_w4.dual_bound());
    }
}

#[test]
fn exhaustive_unrooted_dual_bound_and_root_sliding_determinism() {
    // 1. Root-sliding graph where starting from root 1 (fixed-root LB 21.25) slides to
    //    root 2 with objective 1.25, while exhaustive evaluation certifies min_r L_r = 1.00.
    let g = Arc::new(
        DiGraph::new(
            8,
            vec![
                [2, 4],
                [2, 6],
                [6, 7],
                [7, 3],
                [0, 6],
                [1, 2],
                [1, 3],
                [4, 5],
                [5, 6],
                [4, 3],
                [4, 6],
                [4, 7],
            ],
            vec![
                1.0, 1.25, 0.0, 0.0, 1.75, 20.0, 100.0, 0.0, 1.0, 0.0, 100.0, 100.0,
            ],
        )
        .unwrap(),
    );
    let p = DirectedProblem::new(
        Arc::clone(&g),
        vec![0.0; 8],
        vec![3, 6, 7],
        RootSpec::Candidates(vec![0, 1, 2]),
        Orientation::Out,
    )
    .unwrap();
    let s1 =
        solve_directed_with_options(&p, DirectedSolveOptions::new().with_workers(Some(1))).unwrap();
    let s4 =
        solve_directed_with_options(&p, DirectedSolveOptions::new().with_workers(Some(4))).unwrap();
    assert_eq!(s1.objective(), 1.25);
    assert_eq!(s1.root(), 2);
    assert_eq!(s1.dual_bound(), Some(1.0));
    assert_eq!(s1.objective(), s4.objective());
    assert_eq!(s1.root(), s4.root());
    assert_eq!(s1.dual_bound(), s4.dual_bound());

    // 2. If a candidate root errors with ObjectiveOverflow while another candidate succeeds,
    //    the global dual bound must remain None (not all feasible roots were certified).
    let g_ov = Arc::new(
        DiGraph::new(
            5,
            vec![[0, 2], [0, 3], [0, 4], [1, 2], [1, 3], [1, 4]],
            vec![1.0, 1.0, 1.0, f64::MAX, f64::MAX, f64::MAX],
        )
        .unwrap(),
    );
    let p_ov = DirectedProblem::new(
        g_ov,
        vec![0.0; 5],
        vec![2, 3, 4],
        RootSpec::Candidates(vec![0, 1]),
        Orientation::Out,
    )
    .unwrap();
    let sol_ov = solve_directed(&p_ov).unwrap();
    assert_eq!(sol_ov.root(), 0);
    assert_eq!(sol_ov.objective(), 3.0);
    assert_eq!(sol_ov.dual_bound(), None);
}

#[test]
fn spt_safeguard_survives_f64_max_sibling_payoff_overflow_and_mixed_scale_rounding() {
    // 1. Two free optional leaves carrying f64::MAX prizes under a shared vertex 2
    //    cause PayoffOverflow in exact strong pruning of the SPT; the overflow-free
    //    direct SPT fallback must still enforce the p-approximation bound.
    for n in [10usize, 40usize, 200usize] {
        let z = 2 * n + 4;
        let w = z + 1;
        let v = |i: usize| 2 * i + 4;
        let opt = 1.001_f64;

        let mut arcs = vec![
            ([0, 2], 0.0),
            ([2, 3], 0.0),
            ([2, 4], 0.0),
            ([0, 3], 0.0),
            ([0, 4], 0.0),
            ([0, v(1)], 1.0),
            ([0, z], opt),
            ([z, w], 0.0),
            ([w, 1], 0.0),
        ];
        for i in 1..n {
            let u = v(i) + 1;
            arcs.extend([
                ([v(i), u], 0.0),
                ([u, v(i + 1)], 1.0),
                ([v(i), 1], 0.0),
                ([v(i), z], 1000.0),
                ([v(i), w], 1000.0),
            ]);
        }
        let (edges, costs) = arcs.into_iter().unzip();
        let g = Arc::new(DiGraph::new(w + 1, edges, costs).unwrap());
        let mut prizes = vec![0.0; w + 1];
        prizes[3] = f64::MAX;
        prizes[4] = f64::MAX;
        let p = DirectedProblem::new(
            g,
            prizes,
            vec![1, z, w],
            RootSpec::Fixed(0),
            Orientation::Out,
        )
        .unwrap();

        for ext in [
            Extractor::ReverseSph,
            Extractor::Edmonds,
            Extractor::ShortestPath,
            Extractor::Best,
        ] {
            let sol = solve_directed_with_extractor(&p, ext).unwrap();
            assert!(
                sol.objective() <= 5.0 * opt,
                "n={n} {ext:?} objective {} exceeded 5 * opt = {}",
                sol.objective(),
                5.0 * opt
            );
            assert!((sol.objective() - (2.0 + 0.001)).abs() <= 1e-12);
        }
    }

    // 2. Mixed-scale sub-ULP edge costs (1.5 + 8 * 0.5 * f64::EPSILON vs direct 1.5 + f64::EPSILON):
    //    exact double-double Dijkstra inside V_cone must distinguish them and stay strictly <= 3 * OPT.
    let n = 40usize;
    let z = 2 * n + 20;
    let w = z + 1;
    let v = |i: usize| 2 * i + 20;
    let m = 1.5_f64;
    let opt = m + f64::EPSILON;

    let mut arcs = Vec::new();
    for (a, t) in [(2usize, z), (12usize, w)] {
        arcs.push(([0, a], m));
        for i in a..a + 8 {
            arcs.push(([i, i + 1], f64::EPSILON * 0.5));
        }
        arcs.push(([a + 8, t], 0.0));
    }
    arcs.extend([([0, v(1)], m), ([0, z], opt), ([z, w], 0.0), ([w, 1], 0.0)]);
    for i in 1..n {
        let u = v(i) + 1;
        arcs.extend([
            ([v(i), u], 0.0),
            ([u, v(i + 1)], m),
            ([v(i), 1], 0.0),
            ([v(i), z], 100.0),
            ([v(i), w], 100.0),
        ]);
    }
    for _ in 0..4 {
        arcs.extend([([v(1), z], 200.0), ([v(1), w], 200.0)]);
    }
    let (edges, costs) = arcs.into_iter().unzip();
    let g = Arc::new(DiGraph::new(w + 1, edges, costs).unwrap());
    let p = DirectedProblem::new(
        g,
        vec![0.0; w + 1],
        vec![1, z, w],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();

    for ext in [
        Extractor::ReverseSph,
        Extractor::Edmonds,
        Extractor::ShortestPath,
        Extractor::Best,
    ] {
        let sol = solve_directed_with_extractor(&p, ext).unwrap();
        assert!(
            sol.objective() <= 3.0 * opt,
            "{ext:?} objective {} exceeded 3 * opt = {}",
            sol.objective(),
            3.0 * opt
        );
    }
}

#[test]
fn spt_safeguard_not_disabled_by_extra_zero_cost_terminals_inflating_target_count() {
    // Adding 8 zero-cost terminals directly off the root inflates cone_target_count
    // from 3 to 11 without changing OPT = 1.001 or LB = 1.0. The 1% certified relative
    // gap cap ensures the SPT safeguard still runs and keeps objective at 2.001 (not 10.0).
    let n = 10usize;
    let delta = 0.001_f64;
    let v = |i: usize| 2 * i;
    let z = v(n);
    let w = z + 1;

    for extra in [0usize, 8usize] {
        let mut arcs = vec![
            ([0, v(1)], 1.0),
            ([0, z], 1.0 + delta),
            ([z, w], 0.0),
            ([w, 1], 0.0),
        ];
        for i in 1..n {
            let u = v(i) + 1;
            arcs.extend([
                ([v(i), u], 0.0),
                ([u, v(i + 1)], 1.0),
                ([v(i), 1], 0.0),
                ([v(i), z], n as f64 + 10.0),
                ([v(i), w], n as f64 + 10.0),
            ]);
        }
        for j in 1..=extra {
            arcs.push(([0, w + j], 0.0));
        }
        let (edges, costs) = arcs.into_iter().unzip();
        let num_nodes = w + 1 + extra;
        let g = Arc::new(DiGraph::new(num_nodes, edges, costs).unwrap());
        let terminals: Vec<usize> = [1, z, w].into_iter().chain((w + 1)..=(w + extra)).collect();
        let p = DirectedProblem::new(
            g,
            vec![0.0; num_nodes],
            terminals,
            RootSpec::Fixed(0),
            Orientation::Out,
        )
        .unwrap();

        for ext in [
            Extractor::ReverseSph,
            Extractor::Edmonds,
            Extractor::ShortestPath,
            Extractor::Best,
        ] {
            let sol = solve_directed_with_extractor(&p, ext).unwrap();
            assert_eq!(sol.dual_bound(), Some(1.0));
            assert!(
                (sol.objective() - (2.0 + delta)).abs() <= 1e-12,
                "extra={extra} {ext:?} objective {} expected {}",
                sol.objective(),
                2.0 + delta
            );
        }
    }
}
