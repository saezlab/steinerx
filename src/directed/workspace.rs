use crate::{
    collections::IndexedMinHeap,
    shortest_path::{DijkstraWorkspace, ShortestPathError, validate_dijkstra_capacity},
    storage::{EpochArray, EpochSet},
};

/// Reusable per-solver / per-worker scratch workspace for directed Steiner
/// arborescence stages (causal-diamond filtering, Wong dual ascent, tight
/// primal extraction, and exact `|T| <= 2` shortest-path solves).
///
/// All dense arrays use zero-initialized generation-stamped storage (`EpochSet`
/// / `EpochArray`) so consecutive sparse queries reset in $O(1)$ without
/// faulting untouched pages.
#[derive(Debug)]
pub(crate) struct DirectedWorkspace {
    pub(crate) num_nodes: usize,
    pub(crate) num_edges: usize,
    pub(crate) anc_marks: EpochSet,
    pub(crate) cone_marks: EpochSet,
    pub(crate) cut_marks: EpochSet,
    pub(crate) mandatory_marks: EpochSet,
    pub(crate) active_flags: EpochArray<bool>,
    pub(crate) budgets: EpochArray<f64>,
    pub(crate) reduced_costs: EpochArray<f64>,
    pub(crate) active_heap: IndexedMinHeap,
    pub(crate) bfs_queue: Vec<usize>,
    pub(crate) cone_nodes: Vec<usize>,
    pub(crate) cone_arcs: Vec<usize>,
    pub(crate) cut_nodes: Vec<usize>,
    pub(crate) cut_arcs: Vec<(usize, usize, usize)>,
    pub(crate) tight_in_head: EpochArray<usize>,
    pub(crate) tight_in_pool: Vec<(usize, usize)>,
    pub(crate) newly_tight_tails: Vec<usize>,
    // Extraction scratch buffers
    pub(crate) fwd_tight_marks: EpochSet,
    pub(crate) useful_marks: EpochSet,
    pub(crate) tree_marks: EpochSet,
    pub(crate) target_marks: EpochSet,
    pub(crate) tree_parent: EpochArray<(usize, usize)>,
    pub(crate) local_dist: EpochArray<f64>,
    pub(crate) local_settled: EpochSet,
    pub(crate) local_next: EpochArray<(usize, usize)>,
    pub(crate) local_heap: IndexedMinHeap,
    pub(crate) node_to_local: EpochArray<usize>,
    pub(crate) bwd2_idx: EpochArray<usize>,
    pub(crate) sp_dist: EpochArray<(f64, f64)>,
    pub(crate) prize_table: EpochArray<f64>,
    pub(crate) score_marks: EpochSet,
    pub(crate) canonical_costs: Vec<f64>,
    pub(crate) dijkstra: DijkstraWorkspace,
}

impl DirectedWorkspace {
    pub(crate) fn try_new(num_nodes: usize, num_edges: usize) -> Result<Self, (usize, usize)> {
        if !IndexedMinHeap::check_capacity(num_nodes) {
            return Err((num_nodes, IndexedMinHeap::MAX_LEN));
        }
        if let Err(ShortestPathError::CapacityExceeded { requested, limit }) =
            validate_dijkstra_capacity(num_nodes)
        {
            return Err((requested, limit));
        }
        let dijkstra = DijkstraWorkspace::try_new(num_nodes).map_err(|err| match err {
            ShortestPathError::CapacityExceeded { requested, limit } => (requested, limit),
            _ => unreachable!("validate_dijkstra_capacity already checked"),
        })?;

        Ok(Self {
            num_nodes,
            num_edges,
            anc_marks: EpochSet::new(num_nodes),
            cone_marks: EpochSet::new(num_nodes),
            cut_marks: EpochSet::new(num_nodes),
            mandatory_marks: EpochSet::new(num_nodes),
            active_flags: EpochArray::new(num_nodes),
            budgets: EpochArray::new(num_nodes),
            reduced_costs: EpochArray::new(num_edges),
            active_heap: IndexedMinHeap::with_capacities(0, num_nodes),
            bfs_queue: Vec::new(),
            cone_nodes: Vec::new(),
            cone_arcs: Vec::new(),
            cut_nodes: Vec::new(),
            cut_arcs: Vec::new(),
            tight_in_head: EpochArray::new(num_nodes),
            tight_in_pool: Vec::new(),
            newly_tight_tails: Vec::new(),
            fwd_tight_marks: EpochSet::new(num_nodes),
            useful_marks: EpochSet::new(num_nodes),
            tree_marks: EpochSet::new(num_nodes),
            target_marks: EpochSet::new(num_nodes),
            tree_parent: EpochArray::new(num_nodes),
            local_dist: EpochArray::new(num_nodes),
            local_settled: EpochSet::new(num_nodes),
            local_next: EpochArray::new(num_nodes),
            local_heap: IndexedMinHeap::with_capacities(0, num_nodes),
            node_to_local: EpochArray::new(num_nodes),
            bwd2_idx: EpochArray::new(num_nodes),
            sp_dist: EpochArray::new(num_nodes),
            prize_table: EpochArray::new(num_nodes),
            score_marks: EpochSet::new(num_nodes),
            canonical_costs: Vec::new(),
            dijkstra,
        })
    }
}
