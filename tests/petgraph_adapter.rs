#![cfg(feature = "petgraph")]

use std::sync::Arc;

use petgraph::{
    graph::{NodeIndex, UnGraph},
    stable_graph::StableUnGraph,
};
use steinerx::{
    Forest, GraphError, PetgraphMapError, PetgraphSnapshot, Pruning, Solver, prize_collecting_tree,
    steiner_tree,
};

#[test]
fn ungraph_converts_isolates_parallel_edges_self_loops_and_maps_solutions() {
    let mut g = UnGraph::<&str, f64>::new_undirected();
    let a = g.add_node("A");
    let b = g.add_node("B");
    let c = g.add_node("C");
    let iso = g.add_node("ISO");

    let e_ab_expensive = g.add_edge(a, b, 5.0);
    let e_ab_cheap = g.add_edge(a, b, 1.0); // parallel edge
    let e_bc = g.add_edge(b, c, 1.5);
    let e_loop = g.add_edge(a, a, 0.25); // self-loop

    let snap = PetgraphSnapshot::from_graph(&g, |&w| w).expect("valid graph");
    assert_eq!(snap.graph().num_nodes(), 4);
    assert_eq!(snap.graph().num_edges(), 4);
    assert_eq!(snap.node_indices(), &[a, b, c, iso]);
    assert_eq!(
        snap.edge_indices(),
        &[e_ab_expensive, e_ab_cheap, e_bc, e_loop]
    );
    assert_eq!(snap.dense_node(iso), Some(3));
    assert_eq!(snap.source_node(3), Some(iso));
    assert_eq!(snap.dense_node(NodeIndex::new(99)), None);
    assert_eq!(snap.source_edge(1), Some(e_ab_cheap));
    assert_eq!(snap.source_edge(99), None);

    // Steiner tree between A and C should pick the cheap parallel edge + (B, C).
    let terminals = snap.map_terminals([a, c]).expect("valid terminals");
    let st = steiner_tree(Arc::clone(snap.graph_arc()), &terminals).expect("connected");
    let (st_nodes, mut st_edges) = snap.map_solution(&st).expect("matching snapshot");
    st_edges.sort_unstable();
    assert_eq!(st_nodes, vec![a, b, c]);
    assert_eq!(st_edges, vec![e_ab_cheap, e_bc]);
    assert_eq!(st.objective(), 2.5);

    // Prize-collecting tree via reusable Solver with sparse prizes.
    let mut solver = Solver::new(Arc::clone(snap.graph_arc()));
    let sparse_prizes = snap
        .map_sparse_prizes([(a, 4.0), (c, 4.0), (iso, 0.5)])
        .expect("valid prize nodes");
    let pcst = solver
        .prize_collecting_tree_sparse(&sparse_prizes, None, Pruning::Strong)
        .expect("pcst solve");
    let (pcst_nodes, mut pcst_edges) = snap.map_solution(&pcst).expect("matching snapshot");
    pcst_edges.sort_unstable();
    assert_eq!(pcst_nodes, vec![a, b, c]);
    assert_eq!(pcst_edges, vec![e_ab_cheap, e_bc]);
    assert_eq!(pcst.objective(), 3.0); // 2.5 edge cost + 0.5 omitted isolate prize
}

#[test]
fn stable_ungraph_handles_deleted_node_and_edge_holes() {
    let mut g = StableUnGraph::<&str, (f64, &str)>::default();

    // Create a large hole of deleted nodes to verify sparse reverse lookup works
    // cleanly without assuming contiguous indices.
    let mut removed_nodes = Vec::new();
    for _ in 0..500 {
        removed_nodes.push(g.add_node("tmp"));
    }
    let a = g.add_node("A");
    let mid_removed = g.add_node("removed");
    let b = g.add_node("B");
    let c = g.add_node("C");
    let iso = g.add_node("ISO");

    let e_dead_1 = g.add_edge(a, mid_removed, (1.0, "dead1"));
    let e_ab_heavy = g.add_edge(a, b, 9.0.into_weight("heavy"));
    let e_dead_2 = g.add_edge(mid_removed, b, (1.0, "dead2"));
    let e_ab_light = g.add_edge(a, b, (1.25, "light"));
    let e_bc = g.add_edge(b, c, (0.75, "bc"));
    let e_self = g.add_edge(c, c, (0.5, "loop"));

    for n in removed_nodes {
        g.remove_node(n);
    }
    g.remove_edge(e_dead_1);
    g.remove_edge(e_dead_2);
    g.remove_node(mid_removed);

    let snap = PetgraphSnapshot::from_stable_graph(&g, |&(cost, _)| cost).expect("valid snapshot");
    assert_eq!(snap.graph().num_nodes(), 4);
    assert_eq!(snap.graph().num_edges(), 4);
    assert_eq!(snap.node_indices(), &[a, b, c, iso]);

    // Deleted nodes return None; surviving nodes map to 0..4.
    assert_eq!(snap.dense_node(mid_removed), None);
    assert_eq!(snap.dense_node(NodeIndex::new(0)), None);
    assert_eq!(snap.dense_node(a), Some(0));
    assert_eq!(snap.dense_node(b), Some(1));
    assert_eq!(snap.dense_node(c), Some(2));
    assert_eq!(snap.dense_node(iso), Some(3));
    assert_eq!(snap.map_terminals([a, mid_removed]), None);
    assert_eq!(snap.map_sparse_prizes([(mid_removed, 1.0)]), None);

    // Solve steiner_tree and map back to original StableGraph NodeIndex / EdgeIndex.
    let terminals = snap.map_terminals([a, c]).unwrap();
    let st = steiner_tree(Arc::clone(snap.graph_arc()), &terminals).unwrap();
    assert_eq!(snap.map_solution_nodes(&st).unwrap(), vec![a, b, c]);
    let mut mapped_edges = snap.map_solution_edges(&st).unwrap();
    mapped_edges.sort_unstable();
    assert_eq!(mapped_edges, vec![e_ab_light, e_bc]);
    assert_eq!(st.objective(), 2.0);
    assert!(snap.edge_indices().contains(&e_ab_heavy));
    assert!(snap.edge_indices().contains(&e_self));

    // Solve prize_collecting_tree and verify Forest mapping methods too.
    let pcst = prize_collecting_tree(Arc::clone(snap.graph_arc()), vec![5.0, 0.0, 5.0, 0.0], None)
        .unwrap();
    let (nodes, mut edges) = snap.map_forest(pcst.forest()).unwrap();
    edges.sort_unstable();
    assert_eq!(nodes, vec![a, b, c]);
    assert_eq!(edges, vec![e_ab_light, e_bc]);

    // Explicit Forest with singleton isolate maps back accurately.
    let custom = Forest::new(Arc::clone(snap.graph_arc()), vec![0, 3], vec![]).unwrap();
    assert_eq!(snap.map_forest_nodes(&custom).unwrap(), vec![a, iso]);
    assert!(snap.map_forest_edges(&custom).unwrap().is_empty());
}

#[test]
fn rejects_invalid_edge_costs_for_both_graph_and_stable_graph() {
    let mut g = UnGraph::<(), f64>::new_undirected();
    let a = g.add_node(());
    let b = g.add_node(());
    g.add_edge(a, b, 1.0);
    g.add_edge(a, b, -2.0);

    assert!(matches!(
        PetgraphSnapshot::from_graph(&g, |&w| w),
        Err(GraphError::InvalidCost {
            edge_index: 1,
            cost
        }) if cost == -2.0
    ));

    let mut sg = StableUnGraph::<(), f64>::default();
    let x = sg.add_node(());
    let y = sg.add_node(());
    sg.add_edge(x, y, f64::NAN);

    assert!(matches!(
        PetgraphSnapshot::from_stable_graph(&sg, |&w| w),
        Err(GraphError::InvalidCost {
            edge_index: 0,
            cost
        }) if cost.is_nan()
    ));

    let mut sg_inf = StableUnGraph::<(), f64>::default();
    let p = sg_inf.add_node(());
    let q = sg_inf.add_node(());
    sg_inf.add_edge(p, q, f64::INFINITY);

    assert!(matches!(
        PetgraphSnapshot::from_stable_graph(&sg_inf, |&w| w),
        Err(GraphError::InvalidCost {
            edge_index: 0,
            cost
        }) if cost.is_infinite()
    ));
}

trait PairWeight {
    fn into_weight(self, label: &'static str) -> (f64, &'static str);
}

impl PairWeight for f64 {
    fn into_weight(self, label: &'static str) -> (f64, &'static str) {
        (self, label)
    }
}

#[test]
fn empty_graphs_and_custom_index_types_work() {
    let empty_g = UnGraph::<(), f64>::new_undirected();
    let snap_g = PetgraphSnapshot::from_graph(&empty_g, |&w| w).unwrap();
    assert_eq!(snap_g.graph().num_nodes(), 0);
    assert_eq!(snap_g.graph().num_edges(), 0);
    assert_eq!(snap_g.dense_node(NodeIndex::new(0)), None);

    let mut sg_u16 =
        petgraph::stable_graph::StableGraph::<(), f64, petgraph::Undirected, u16>::default();
    let drop_n = sg_u16.add_node(());
    let n0 = sg_u16.add_node(());
    let n1 = sg_u16.add_node(());
    let e = sg_u16.add_edge(n0, n1, 2.5);
    sg_u16.remove_node(drop_n);

    let snap = PetgraphSnapshot::from_stable_graph(&sg_u16, |&w| w).unwrap();
    assert_eq!(snap.dense_node(drop_n), None);
    assert_eq!(snap.dense_node(n0), Some(0));
    assert_eq!(snap.dense_node(n1), Some(1));
    assert_eq!(snap.source_edge(0), Some(e));
}

#[test]
fn mapping_foreign_forest_or_solution_returns_graph_mismatch() {
    let mut g1 = UnGraph::<(), f64>::new_undirected();
    let a = g1.add_node(());
    let b = g1.add_node(());
    g1.add_edge(a, b, 1.0);
    let snap1 = PetgraphSnapshot::from_graph(&g1, |&w| w).unwrap();

    let mut g2 = UnGraph::<(), f64>::new_undirected();
    let x = g2.add_node(());
    let y = g2.add_node(());
    g2.add_edge(x, y, 2.0);
    let snap2 = PetgraphSnapshot::from_graph(&g2, |&w| w).unwrap();

    let foreign_forest = Forest::new(Arc::clone(snap2.graph_arc()), vec![0], vec![]).unwrap();
    let err = snap1.map_forest_nodes(&foreign_forest).unwrap_err();
    assert_eq!(err, PetgraphMapError::GraphMismatch);
    assert!(!err.to_string().is_empty());
    let _: &dyn std::error::Error = &err;

    assert_eq!(
        snap1.map_forest_edges(&foreign_forest),
        Err(PetgraphMapError::GraphMismatch)
    );
    assert_eq!(
        snap1.map_forest(&foreign_forest),
        Err(PetgraphMapError::GraphMismatch)
    );

    let foreign_sol = steiner_tree(Arc::clone(snap2.graph_arc()), &[0, 1]).unwrap();
    assert_eq!(
        snap1.map_solution_nodes(&foreign_sol),
        Err(PetgraphMapError::GraphMismatch)
    );
    assert_eq!(
        snap1.map_solution_edges(&foreign_sol),
        Err(PetgraphMapError::GraphMismatch)
    );
    assert_eq!(
        snap1.map_solution(&foreign_sol),
        Err(PetgraphMapError::GraphMismatch)
    );
}

#[test]
fn directed_stable_graph_snapshot_maps_arborescence_and_rejects_foreign() {
    use petgraph::graph::DiGraph as PetDiGraph;
    use petgraph::stable_graph::StableDiGraph;
    use steinerx::{
        Arborescence, Orientation, PetgraphDiSnapshot, RootSpec, prize_collecting_arborescence,
        steiner_arborescence,
    };

    let mut g = StableDiGraph::<&str, f64>::default();
    let removed = g.add_node("removed");
    let r = g.add_node("R");
    let u = g.add_node("U");
    let t1 = g.add_node("T1");
    let t2 = g.add_node("T2");
    let _iso = g.add_node("ISO");
    let e_ru = g.add_edge(r, u, 1.0);
    let _e_ru_expensive = g.add_edge(r, u, 9.0);
    let e_ut1 = g.add_edge(u, t1, 2.0);
    let e_ut2 = g.add_edge(u, t2, 1.5);
    g.remove_node(removed);

    let snap = PetgraphDiSnapshot::from_stable_graph(&g, |&w| w).unwrap();
    assert_eq!(snap.dense_node(removed), None);
    assert_eq!(snap.graph().num_nodes(), 5);

    let root = snap.dense_node(r).unwrap();
    let terms = snap.map_terminals([t1, t2]).unwrap();
    let sol = steiner_arborescence(
        Arc::clone(snap.graph_arc()),
        terms,
        RootSpec::Fixed(root),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(sol.objective(), 4.5);
    assert_eq!(snap.source_node(sol.root()), Some(r));

    let (nodes, mut edges) = snap.map_directed_solution(&sol).unwrap();
    edges.sort_unstable();
    assert_eq!(nodes, vec![r, u, t1, t2]);
    assert_eq!(edges, vec![e_ru, e_ut1, e_ut2]);

    // Also test PetgraphDiSnapshot::from_graph and GraphMismatch.
    let mut g2 = PetDiGraph::<(), f64>::new();
    let a = g2.add_node(());
    let b = g2.add_node(());
    g2.add_edge(a, b, 2.0);
    let snap2 = PetgraphDiSnapshot::from_graph(&g2, |&w| w).unwrap();
    let foreign_arb = Arborescence::new(
        Arc::clone(snap2.graph_arc()),
        0,
        Orientation::Out,
        vec![0],
        vec![],
    )
    .unwrap();
    assert_eq!(
        snap.map_arborescence(&foreign_arb),
        Err(PetgraphMapError::GraphMismatch)
    );
    let foreign_sol = prize_collecting_arborescence(
        Arc::clone(snap2.graph_arc()),
        vec![0.0, 5.0],
        vec![],
        RootSpec::Fixed(0),
        Orientation::Out,
    )
    .unwrap();
    assert_eq!(
        snap.map_directed_solution(&foreign_sol),
        Err(PetgraphMapError::GraphMismatch)
    );
}
