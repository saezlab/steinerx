use std::sync::Arc;

use steinerx::experimental::{Problem, grow_moats, gw_prune, score, solve, strong_prune};
use steinerx::{
    BatchError, BatchSolver, BatchSummary, Forest, ForestError, Graph, GraphError, Pruning,
    ShortestPathError, Solution, Solver, SparsePrizeBatch, SteinerTreeError, TerminalBatch,
    multi_source_distances, prize_collecting_forest, prize_collecting_tree, steiner_tree,
};

fn sample_graph() -> Arc<Graph> {
    // 0 --(1.0)-- 1 --(1.0)-- 2 --(1.0)-- 3 --(1.0)-- 4
    //  \_________(5.0)________/
    // 5 is an isolated vertex.
    Arc::new(
        Graph::new(
            6,
            vec![[0, 1], [1, 2], [2, 3], [3, 4], [0, 2]],
            vec![1.0, 1.0, 1.0, 1.0, 5.0],
        )
        .expect("valid graph"),
    )
}

fn assert_summary_matches_solutions(summary: &BatchSummary, solutions: &[Solution]) {
    assert_eq!(summary.len(), solutions.len());
    assert_eq!(summary.is_empty(), solutions.is_empty());
    for (idx, sol) in solutions.iter().enumerate() {
        assert_eq!(summary.objectives()[idx], sol.objective());
        assert_eq!(summary.node_counts()[idx], sol.node_indices().len());
        assert_eq!(summary.edge_counts()[idx], sol.edge_indices().len());
        assert_eq!(summary.component_counts()[idx], sol.num_components());
    }
}

#[test]
fn graph_and_forest_public_validation_and_accessors() {
    let graph = sample_graph();
    assert_eq!(graph.num_nodes(), 6);
    assert_eq!(graph.num_edges(), 5);
    assert_eq!(graph.endpoints().len(), 5);
    assert_eq!(graph.edge_costs().len(), 5);

    assert!(matches!(
        Graph::new(2, vec![[0, 1]], vec![]),
        Err(GraphError::LengthMismatch {
            num_edges: 1,
            num_costs: 0
        })
    ));
    assert!(matches!(
        Graph::new(2, vec![[0, 2]], vec![1.0]),
        Err(GraphError::EndpointOutOfRange {
            edge_index: 0,
            endpoint: 2,
            num_nodes: 2
        })
    ));
    assert!(matches!(
        Graph::new(2, vec![[0, 1]], vec![-0.5]),
        Err(GraphError::InvalidCost { edge_index: 0, .. })
    ));

    let forest = Forest::new(Arc::clone(&graph), vec![5, 2, 1, 0], vec![0, 1]).unwrap();
    assert_eq!(forest.graph().num_nodes(), 6);
    assert!(Arc::ptr_eq(forest.graph_arc(), &graph));
    assert_eq!(forest.node_indices(), &[0, 1, 2, 5]);
    assert_eq!(forest.edge_indices(), &[0, 1]);
    assert_eq!(forest.num_components(), 2);

    assert_eq!(
        Forest::new(Arc::clone(&graph), vec![0, 1, 2], vec![0, 1, 4]).unwrap_err(),
        ForestError::Cycle { edge_index: 4 }
    );
}

#[test]
fn one_shot_prize_collecting_tree_forest_and_stages() {
    let graph = sample_graph();
    let prizes = vec![4.0, 0.0, 4.0, 0.0, 0.5, 0.0];

    let tree = prize_collecting_tree(Arc::clone(&graph), prizes.clone(), None).unwrap();
    assert_eq!(tree.node_indices(), &[0, 1, 2]);
    assert_eq!(tree.edge_indices(), &[0, 1]);
    assert_eq!(tree.num_components(), 1);
    assert_eq!(tree.objective(), 2.5);
    assert_eq!(tree.forest().node_indices(), &[0, 1, 2]);
    let forest = tree.into_forest();
    assert_eq!(forest.edge_indices(), &[0, 1]);

    // Rooted tree must include required_node = 4 even with small prize.
    let rooted = prize_collecting_tree(Arc::clone(&graph), prizes.clone(), Some(4)).unwrap();
    assert!(rooted.node_indices().contains(&4));
    assert_eq!(rooted.num_components(), 1);

    // Two-component forest separates {0, 1, 2} and {4} (or {3, 4}).
    let forest_sol =
        prize_collecting_forest(Arc::clone(&graph), vec![5.0, 0.0, 5.0, 0.0, 5.0, 0.0], 2).unwrap();
    assert_eq!(forest_sol.num_components(), 2);
    assert!(forest_sol.node_indices().contains(&0));
    assert!(forest_sol.node_indices().contains(&2));
    assert!(forest_sol.node_indices().contains(&4));

    // Low-level composable stages agree with high-level solve.
    let problem = Problem::tree(Arc::clone(&graph), prizes, None).unwrap();
    let growth = grow_moats(&problem).unwrap();
    let strong_f = strong_prune(growth.candidate(), &problem).unwrap();
    let strong_obj = score(&strong_f, &problem).unwrap();
    let gw_f = gw_prune(&growth).unwrap();
    let gw_obj = score(&gw_f, &problem).unwrap();
    assert!(strong_obj <= gw_obj);

    let via_solve = solve(&problem, Pruning::Strong).unwrap();
    assert_eq!(via_solve.objective(), strong_obj);
    assert_eq!(via_solve.node_indices(), strong_f.node_indices());
}

#[test]
fn one_shot_steiner_tree_and_multi_source_distances() {
    let graph = sample_graph();

    let st2 = steiner_tree(Arc::clone(&graph), &[0, 2]).unwrap();
    assert_eq!(st2.node_indices(), &[0, 1, 2]);
    let mut st2_edges = st2.edge_indices().to_vec();
    st2_edges.sort_unstable();
    assert_eq!(st2_edges, vec![0, 1]);
    assert_eq!(st2.objective(), 2.0);
    assert_eq!(st2.num_components(), 1);

    let st3 = steiner_tree(Arc::clone(&graph), &[0, 2, 4]).unwrap();
    assert_eq!(st3.node_indices(), &[0, 1, 2, 3, 4]);
    assert_eq!(st3.edge_indices().len(), 4);
    assert_eq!(st3.objective(), 4.0);

    assert_eq!(
        steiner_tree(Arc::clone(&graph), &[0, 5]).unwrap_err(),
        SteinerTreeError::DisconnectedTerminals
    );
    assert_eq!(
        steiner_tree(Arc::clone(&graph), &[]).unwrap_err(),
        SteinerTreeError::EmptyTerminals
    );

    let dense = multi_source_distances(&graph, &[0, 4], None, None).unwrap();
    assert_eq!(dense.len(), 6);
    assert!(!dense.is_empty());
    assert_eq!(dense.distances()[0], 0.0);
    assert_eq!(dense.distances()[1], 1.0);
    assert_eq!(dense.distances()[3], 1.0);
    assert_eq!(dense.distances()[4], 0.0);
    assert!(dense.distances()[5].is_infinite());
    assert_eq!(dense.nearest_source(0), Some(0));
    assert_eq!(dense.nearest_source(4), Some(4));
    assert_eq!(dense.nearest_source(5), None);
    assert_eq!(dense.nearest_sources_raw()[5], usize::MAX);

    let targeted = multi_source_distances(&graph, &[0], Some(&[2, 4, 5]), Some(2.5)).unwrap();
    assert_eq!(targeted.len(), 3);
    assert_eq!(targeted.distances()[0], 2.0);
    assert!(targeted.distances()[1].is_infinite());
    assert!(targeted.distances()[2].is_infinite());
    assert_eq!(targeted.nearest_source(0), Some(0));
    assert_eq!(targeted.nearest_source(1), None);

    assert!(matches!(
        multi_source_distances(&graph, &[0], None, Some(-1.0)),
        Err(ShortestPathError::InvalidCutoff { .. })
    ));
}

#[test]
fn reusable_solver_matches_one_shot_across_disjoint_queries() {
    let graph = sample_graph();
    let mut solver = Solver::new(Arc::clone(&graph));
    assert_eq!(solver.graph().num_nodes(), 6);
    assert!(Arc::ptr_eq(solver.graph_arc(), &graph));

    let s1 = solver
        .prize_collecting_tree(&[4.0, 0.0, 4.0, 0.0, 0.0, 0.0], None, Pruning::Strong)
        .unwrap();
    let s1_sparse = solver
        .prize_collecting_tree_sparse(&[(0, 4.0), (2, 4.0)], None, Pruning::Strong)
        .unwrap();
    assert_eq!(s1.node_indices(), s1_sparse.node_indices());
    assert_eq!(s1.edge_indices(), s1_sparse.edge_indices());
    assert_eq!(s1.objective(), s1_sparse.objective());

    // Disjoint second query on nodes {3, 4} verifies clean workspace reset.
    let s2 = solver
        .prize_collecting_tree_sparse(&[(3, 5.0), (4, 5.0)], None, Pruning::Strong)
        .unwrap();
    assert_eq!(s2.node_indices(), &[3, 4]);
    assert_eq!(s2.edge_indices(), &[3]);
    assert_eq!(s2.objective(), 1.0);

    let f_dense = solver
        .prize_collecting_forest(&[5.0, 0.0, 0.0, 0.0, 5.0, 0.0], 2, Pruning::Strong)
        .unwrap();
    let f_sparse = solver
        .prize_collecting_forest_sparse(&[(0, 5.0), (4, 5.0)], 2, Pruning::Strong)
        .unwrap();
    assert_eq!(f_dense.node_indices(), f_sparse.node_indices());
    assert_eq!(f_dense.objective(), f_sparse.objective());
    assert_eq!(f_dense.num_components(), 2);

    let st = solver.steiner_tree(&[1, 4]).unwrap();
    let st_ref = steiner_tree(Arc::clone(&graph), &[1, 4]).unwrap();
    assert_eq!(st.node_indices(), st_ref.node_indices());
    assert_eq!(st.objective(), st_ref.objective());

    let dists = solver
        .multi_source_distances(&[1], Some(&[0, 3, 5]), None)
        .unwrap();
    let dists_ref = multi_source_distances(&graph, &[1], Some(&[0, 3, 5]), None).unwrap();
    assert_eq!(dists, dists_ref);
}

#[test]
fn batch_solver_serial_parallel_and_summaries_match() {
    let graph = sample_graph();

    assert!(matches!(
        BatchSolver::new(Arc::clone(&graph), 0),
        Err(BatchError::ZeroWorkers)
    ));

    let mut serial = BatchSolver::new(Arc::clone(&graph), 1).unwrap();
    let mut parallel = BatchSolver::new(Arc::clone(&graph), 3).unwrap();
    assert_eq!(serial.workers(), 1);
    assert_eq!(parallel.workers(), 3);
    assert_eq!(parallel.graph().num_nodes(), 6);
    assert!(Arc::ptr_eq(parallel.graph_arc(), &graph));

    // Sparse prize batch (3 queries)
    let offsets = [0, 2, 4, 6];
    let nodes = [0, 2, 3, 4, 0, 4];
    let prizes = [4.0, 4.0, 5.0, 5.0, 6.0, 6.0];
    let sparse_batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes).unwrap();
    assert_eq!(sparse_batch.num_queries(), 3);

    let s_trees = serial
        .prize_collecting_trees_sparse(sparse_batch, None, Pruning::Strong)
        .unwrap();
    let p_trees = parallel
        .prize_collecting_trees_sparse(sparse_batch, None, Pruning::Strong)
        .unwrap();
    let p_tree_sum = parallel
        .summarize_trees_sparse(sparse_batch, None, Pruning::Strong)
        .unwrap();
    for (a, b) in s_trees.iter().zip(&p_trees) {
        assert_eq!(a.node_indices(), b.node_indices());
        assert_eq!(a.edge_indices(), b.edge_indices());
        assert_eq!(a.objective(), b.objective());
    }
    assert_summary_matches_solutions(&p_tree_sum, &p_trees);

    let s_forests = serial
        .prize_collecting_forests_sparse(sparse_batch, 2, Pruning::Gw)
        .unwrap();
    let p_forests = parallel
        .prize_collecting_forests_sparse(sparse_batch, 2, Pruning::Gw)
        .unwrap();
    let p_forest_sum = parallel
        .summarize_forests_sparse(sparse_batch, 2, Pruning::Gw)
        .unwrap();
    for (a, b) in s_forests.iter().zip(&p_forests) {
        assert_eq!(a.node_indices(), b.node_indices());
        assert_eq!(a.objective(), b.objective());
    }
    assert_summary_matches_solutions(&p_forest_sum, &p_forests);

    // Dense prize batch (2 queries x 6 nodes)
    let dense_prizes = [
        4.0, 0.0, 4.0, 0.0, 0.0, 0.0, // query 0
        0.0, 0.0, 0.0, 5.0, 5.0, 0.0, // query 1
    ];
    let d_trees = parallel
        .prize_collecting_trees_dense(&dense_prizes, 2, None, Pruning::Strong)
        .unwrap();
    let d_tree_sum = parallel
        .summarize_trees_dense(&dense_prizes, 2, None, Pruning::Strong)
        .unwrap();
    assert_summary_matches_solutions(&d_tree_sum, &d_trees);

    let d_forests = parallel
        .prize_collecting_forests_dense(&dense_prizes, 2, 2, Pruning::Strong)
        .unwrap();
    let d_forest_sum = parallel
        .summarize_forests_dense(&dense_prizes, 2, 2, Pruning::Strong)
        .unwrap();
    assert_summary_matches_solutions(&d_forest_sum, &d_forests);

    // Terminal batch (3 queries)
    let t_offsets = [0, 2, 4, 7];
    let t_nodes = [0, 2, 1, 4, 0, 2, 4];
    let t_batch = TerminalBatch::new(&t_offsets, &t_nodes).unwrap();
    assert_eq!(t_batch.num_queries(), 3);

    let s_st = serial.steiner_trees(t_batch).unwrap();
    let p_st = parallel.steiner_trees(t_batch).unwrap();
    let p_st_sum = parallel.summarize_steiner_trees(t_batch).unwrap();
    for (a, b) in s_st.iter().zip(&p_st) {
        assert_eq!(a.node_indices(), b.node_indices());
        assert_eq!(a.edge_indices(), b.edge_indices());
        assert_eq!(a.objective(), b.objective());
    }
    assert_summary_matches_solutions(&p_st_sum, &p_st);
}
