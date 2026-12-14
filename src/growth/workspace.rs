//! Reusable generation-stamped workspace for exploration-sensitive repeated solves.
//!
//! Composes the shared storage primitives (`SparseClusterStore`,
//! `PackedEdgePartTable`, `EpochArray`, `EpochSet`) and invokes the unified
//! adaptive GW [`GrowthEngine`] and pruning routines with zero per-query
//! $O(n + m)$ allocation or dense zeroing.

use std::sync::Arc;

use super::{
    InactiveMergeEvent,
    clusters::{Cluster, ClusterStore, SparseClusterStore},
    edge_parts::PackedEdgePartTable,
    engine::{GrowthEngine, NoopObserver, extract_candidate_forest},
    policy,
};
use crate::{
    Constraint, Forest, Graph, ProblemError, Pruning, ScoreError, Solution, SolveError,
    collections::{IndexedMinHeap, NONE, PairingHeapArena},
    forest::pruning::{NecessaryClusters, gw_prune_validated, strong_prune_validated},
    storage::{EpochArray, EpochSet},
};

struct WorkspaceNecessary<'a> {
    clusters: &'a SparseClusterStore,
    singletons: &'a mut EpochSet,
    merged: &'a mut [bool],
}

impl NecessaryClusters for WorkspaceNecessary<'_> {
    #[inline]
    fn is_necessary(&self, cluster_index: usize) -> bool {
        let num_nodes = self.clusters.num_nodes();
        if cluster_index < num_nodes {
            self.singletons.contains(cluster_index)
        } else {
            self.merged[cluster_index - num_nodes]
        }
    }

    fn mark_path_necessary(&mut self, start_node: usize) {
        let num_nodes = self.clusters.num_nodes();
        let mut cur = start_node;
        while !self.is_necessary(cur) {
            if cur < num_nodes {
                self.singletons.mark(cur);
            } else {
                self.merged[cur - num_nodes] = true;
            }
            let next = self.clusters.merged_into(cur);
            if next == NONE {
                return;
            }
            cur = next;
        }
    }
}

#[derive(Debug)]
pub(crate) struct GrowthWorkspace {
    num_nodes: usize,
    clusters: SparseClusterStore,
    edge_parts: PackedEdgePartTable,
    heap_arena: PairingHeapArena,
    clusters_deactivation: IndexedMinHeap,
    clusters_next_edge_event: IndexedMinHeap,
    prizes: EpochArray<f64>,
    node_marks: EpochSet,
    necessary_singletons: EpochSet,
    merged_necessary: Vec<bool>,
    sparse_prizes: Vec<(usize, f64)>,
    active_singletons: Vec<usize>,
    phase1_edges: Vec<(usize, usize)>,
    inactive_merge_events: Vec<InactiveMergeEvent>,
    path_visited: Vec<(usize, f64)>,
    queue: Vec<usize>,
    surviving_roots: Vec<usize>,
    candidate_nodes: Vec<usize>,
    candidate_edges: Vec<usize>,
    candidate_edge_inactive_merge: Vec<usize>,
}

impl GrowthWorkspace {
    pub(crate) fn new(graph: &Graph) -> Self {
        let num_nodes = graph.num_nodes();
        let num_edges = graph.num_edges();
        // Reserve `2 * num_edges` slots virtually (`Vec::with_capacity` does not
        // fault untouched pages) so large queries stay on the contiguous primary
        // slab without hitting `#[cold]` overflow indirection.
        Self {
            num_nodes,
            clusters: SparseClusterStore::new(num_nodes),
            edge_parts: PackedEdgePartTable::new(2 * num_edges),
            heap_arena: PairingHeapArena::with_capacity(2 * num_edges),
            clusters_deactivation: IndexedMinHeap::with_capacities(0, num_nodes),
            clusters_next_edge_event: IndexedMinHeap::with_capacities(0, num_nodes),
            prizes: EpochArray::new(num_nodes),
            node_marks: EpochSet::new(num_nodes),
            necessary_singletons: EpochSet::new(num_nodes),
            merged_necessary: Vec::new(),
            sparse_prizes: Vec::new(),
            active_singletons: Vec::new(),
            phase1_edges: Vec::new(),
            inactive_merge_events: Vec::new(),
            path_visited: Vec::new(),
            queue: Vec::new(),
            surviving_roots: Vec::new(),
            candidate_nodes: Vec::new(),
            candidate_edges: Vec::new(),
            candidate_edge_inactive_merge: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn force_generation_near_wrap(&mut self) {
        self.clusters.force_near_wrap();
        self.edge_parts.force_near_wrap();
        self.prizes.force_near_wrap();
        self.node_marks.force_near_wrap();
        self.necessary_singletons.force_near_wrap();
    }

    fn begin_query(&mut self) {
        self.clusters.reset();
        self.edge_parts.reset();
        self.heap_arena.clear();
        self.clusters_deactivation.clear();
        self.clusters_next_edge_event.clear();
        self.prizes.reset();
        self.sparse_prizes.clear();
        self.active_singletons.clear();
        self.phase1_edges.clear();
        self.inactive_merge_events.clear();
        self.path_visited.clear();
        self.queue.clear();
        self.surviving_roots.clear();
        self.candidate_nodes.clear();
        self.candidate_edges.clear();
        self.candidate_edge_inactive_merge.clear();
        self.merged_necessary.clear();
    }

    fn validate_constraint(num_nodes: usize, constraint: Constraint) -> Result<(), ProblemError> {
        if num_nodes == 0 {
            return Err(ProblemError::EmptyGraph);
        }
        match constraint {
            Constraint::Tree {
                required_node: Some(node),
            } if node >= num_nodes => Err(ProblemError::RequiredNodeOutOfRange { node, num_nodes }),
            Constraint::Forest { num_trees: 0 } => Err(ProblemError::ZeroTrees),
            Constraint::Forest { num_trees } if num_trees > num_nodes => {
                Err(ProblemError::TooManyTrees {
                    num_trees,
                    num_nodes,
                })
            }
            _ => Ok(()),
        }
    }

    fn ingest_sparse_iter(
        &mut self,
        entries: impl Iterator<Item = (usize, f64)>,
    ) -> Result<(), ProblemError> {
        let num_nodes = self.num_nodes;
        for (node, raw_prize) in entries {
            if node >= num_nodes {
                return Err(ProblemError::PrizeNodeOutOfRange {
                    node_index: node,
                    num_nodes,
                });
            }
            if !raw_prize.is_finite() || raw_prize < 0.0 {
                return Err(ProblemError::InvalidPrize {
                    node_index: node,
                    prize: raw_prize,
                });
            }
            let prize = if raw_prize == 0.0 { 0.0 } else { raw_prize };
            if !self.prizes.try_insert(node, prize) {
                return Err(ProblemError::DuplicatePrizeNode { node_index: node });
            }
            if prize > 0.0 {
                self.sparse_prizes.push((node, prize));
            }
        }
        self.sparse_prizes.sort_unstable_by_key(|&(node, _)| node);
        Ok(())
    }

    fn ingest_dense_prizes(&mut self, prizes: &[f64]) -> Result<(), ProblemError> {
        let num_nodes = self.num_nodes;
        if prizes.len() != num_nodes {
            return Err(ProblemError::PrizeLengthMismatch {
                num_nodes,
                num_prizes: prizes.len(),
            });
        }
        for (node, &raw_prize) in prizes.iter().enumerate() {
            if !raw_prize.is_finite() || raw_prize < 0.0 {
                return Err(ProblemError::InvalidPrize {
                    node_index: node,
                    prize: raw_prize,
                });
            }
            if raw_prize > 0.0 {
                self.prizes.set(node, raw_prize);
                self.sparse_prizes.push((node, raw_prize));
            }
        }
        Ok(())
    }

    pub(crate) fn solve_sparse_slices(
        &mut self,
        graph: &Arc<Graph>,
        nodes: &[usize],
        prizes: &[f64],
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        debug_assert_eq!(nodes.len(), prizes.len());
        Self::validate_constraint(self.num_nodes, constraint)?;
        self.begin_query();
        self.ingest_sparse_iter(nodes.iter().copied().zip(prizes.iter().copied()))?;
        self.solve_ingested(graph, constraint, pruning)
    }

    pub(crate) fn solve_sparse(
        &mut self,
        graph: &Arc<Graph>,
        prizes: &[(usize, f64)],
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        Self::validate_constraint(self.num_nodes, constraint)?;
        self.begin_query();
        self.ingest_sparse_iter(prizes.iter().copied())?;
        self.solve_ingested(graph, constraint, pruning)
    }

    pub(crate) fn solve_dense(
        &mut self,
        graph: &Arc<Graph>,
        prizes: &[f64],
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        Self::validate_constraint(self.num_nodes, constraint)?;
        self.begin_query();
        self.ingest_dense_prizes(prizes)?;
        self.solve_ingested(graph, constraint, pruning)
    }

    fn solve_ingested(
        &mut self,
        graph: &Arc<Graph>,
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let num_nodes = self.num_nodes;
        let num_edges = graph.num_edges();
        let required_node = match constraint {
            Constraint::Tree { required_node } => required_node,
            Constraint::Forest { .. } => None,
        };
        let target_active = match constraint {
            Constraint::Tree {
                required_node: Some(_),
            } => 0,
            Constraint::Tree {
                required_node: None,
            } => 1,
            Constraint::Forest { num_trees } => num_trees,
        };

        if let Some(root) = required_node {
            self.clusters.set_singleton(root, Cluster::root_singleton());
        }

        for &(node, prize) in &self.sparse_prizes {
            if required_node == Some(node) {
                continue;
            }
            self.clusters
                .set_singleton(node, Cluster::active_singleton(prize));
            self.active_singletons.push(node);
        }

        let num_active_clusters = self.active_singletons.len();

        // Fast exit: zero-prize pre-deactivation already satisfies target_active.
        if num_active_clusters <= target_active {
            let candidate_nodes = match required_node {
                Some(root) => vec![root],
                None => {
                    let mut need = target_active - num_active_clusters;
                    let mut v = num_nodes;
                    while need > 0 && v > 0 {
                        v -= 1;
                        if !self.clusters.is_singleton_materialized(v) {
                            self.active_singletons.push(v);
                            need -= 1;
                        }
                    }
                    self.active_singletons.sort_unstable();
                    self.active_singletons.clone()
                }
            };
            let forest = Forest::new_unchecked(Arc::clone(graph), candidate_nodes, Vec::new());
            let objective = self.score_sparse(&forest)?;
            return Ok(Solution::from_parts(forest, objective));
        }

        let use_lazy = policy::should_use_lazy_csr(num_nodes, num_edges, num_active_clusters);

        let mut observer = NoopObserver;
        let mut engine = GrowthEngine {
            graph,
            clusters: &mut self.clusters,
            edge_parts: &mut self.edge_parts,
            heap_arena: &mut self.heap_arena,
            clusters_deactivation: &mut self.clusters_deactivation,
            clusters_next_edge_event: &mut self.clusters_next_edge_event,
            phase1_edges: &mut self.phase1_edges,
            inactive_merge_events: &mut self.inactive_merge_events,
            path_visited: &mut self.path_visited,
            observer: &mut observer,
        };
        let _ = engine.run(&self.active_singletons, target_active, use_lazy)?;

        let candidate = extract_candidate_forest(
            graph,
            &self.clusters,
            &self.clusters_deactivation,
            required_node,
            &self.phase1_edges,
            &mut self.node_marks,
            &mut self.queue,
            &mut self.surviving_roots,
            &mut self.candidate_nodes,
            &mut self.candidate_edges,
            &mut self.candidate_edge_inactive_merge,
        );

        let forest = match pruning {
            Pruning::Strong => {
                let req_local = required_node.map(|node| {
                    candidate
                        .node_indices()
                        .binary_search(&node)
                        .expect("required node must belong to candidate forest")
                });
                let prizes = &self.prizes;
                strong_prune_validated(&candidate, req_local, |node| prizes.get_or_default(node))?
            }
            Pruning::Gw => {
                self.merged_necessary.clear();
                self.merged_necessary
                    .resize(self.clusters.merged_len(), false);
                self.necessary_singletons.reset();
                let mut necessary = WorkspaceNecessary {
                    clusters: &self.clusters,
                    singletons: &mut self.necessary_singletons,
                    merged: &mut self.merged_necessary,
                };
                gw_prune_validated(
                    &candidate,
                    &self.candidate_edge_inactive_merge,
                    &self.inactive_merge_events,
                    &mut self.queue,
                    &mut necessary,
                )
            }
        };

        let objective = self.score_sparse(&forest)?;
        Ok(Solution::from_parts(forest, objective))
    }

    fn score_sparse(&mut self, selection: &Forest) -> Result<f64, ScoreError> {
        self.node_marks.reset();
        for &node in selection.node_indices() {
            self.node_marks.mark(node);
        }
        let mut omitted_prizes = 0.0;
        for &(node, prize) in &self.sparse_prizes {
            if !self.node_marks.contains(node) {
                omitted_prizes += prize;
            }
        }
        let costs = selection.graph().edge_costs();
        let edge_cost: f64 = selection.edge_indices().iter().map(|&e| costs[e]).sum();
        let objective = edge_cost + omitted_prizes;
        if objective.is_finite() {
            Ok(objective)
        } else {
            Err(ScoreError::ObjectiveOverflow)
        }
    }
}
