//! Reusable generation-stamped workspace for exploration-sensitive repeated solves.
//!
//! Composes the shared storage primitives (`SparseClusterStore`,
//! `PackedEdgePartTable`, `EpochArray`, `EpochSet`) and invokes the unified
//! adaptive GW [`GrowthEngine`] and pruning routines with zero per-query
//! $O(n + m)$ allocation or dense zeroing.

use std::sync::Arc;

use super::{
    GrowthError, InactiveMergeEvent,
    clusters::{Cluster, ClusterStore, SparseClusterStore},
    edge_parts::PackedEdgePartTable,
    engine::{GrowthEngine, NoopObserver, extract_candidate_into_scratch},
    policy, validate_growth_capacities,
};
use crate::{
    Constraint, Forest, Graph, ProblemError, Pruning, ScoreError, Solution, SolveError,
    collections::{IndexedMinHeap, NONE, PairingHeapArena},
    forest::pruning::{NecessaryClusters, PruneScratch, gw_prune_into, strong_prune_into},
    graph::{CostSlice, EdgeCostError, validate_and_canonicalize_edge_costs},
    problem::{validate_and_canonicalize_prize, validate_dense_prize_len},
    storage::{EpochArray, EpochSet},
};

/// Crate-internal pruning mode extending [`Pruning`] with unpruned candidate
/// output (`None`) without breaking semver on the exhaustive public enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum InternalPruning {
    Strong,
    Gw,
    None,
}

impl From<Pruning> for InternalPruning {
    #[inline]
    fn from(pruning: Pruning) -> Self {
        match pruning {
            Pruning::Strong => Self::Strong,
            Pruning::Gw => Self::Gw,
        }
    }
}

/// Borrowed zero-allocation selection returned by workspace scratch solves.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawSelection<'a> {
    pub(crate) nodes: &'a [usize],
    pub(crate) edges: &'a [usize],
    pub(crate) num_components: usize,
    pub(crate) objective: f64,
}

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
    selected_nodes: Vec<usize>,
    selected_edges: Vec<usize>,
    prune_scratch: PruneScratch,
    canonical_costs: Vec<f64>,
}

impl GrowthWorkspace {
    pub(crate) fn try_new(graph: &Graph) -> Result<Self, GrowthError> {
        let num_nodes = graph.num_nodes();
        let num_edges = graph.num_edges();
        let num_parts = validate_growth_capacities(num_nodes, num_edges)?;
        Ok(Self {
            num_nodes,
            clusters: SparseClusterStore::new(num_nodes),
            edge_parts: PackedEdgePartTable::new(num_parts),
            heap_arena: PairingHeapArena::new(),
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
            selected_nodes: Vec::new(),
            selected_edges: Vec::new(),
            prune_scratch: PruneScratch::default(),
            canonical_costs: Vec::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn force_generation_near_wrap(&mut self) {
        self.clusters.force_near_wrap();
        self.edge_parts.force_near_wrap();
        self.prizes.force_near_wrap();
        self.node_marks.force_near_wrap();
        self.necessary_singletons.force_near_wrap();
    }

    /// Resets ingested prize storage before ingesting a new query's prizes.
    pub(crate) fn reset_prizes(&mut self) {
        self.prizes.reset();
        self.sparse_prizes.clear();
    }

    /// Resets per-run moat growth and pruning state while preserving ingested
    /// `prizes` and `sparse_prizes` for repeated scaled solves (e.g. bisection).
    pub(crate) fn reset_run_state(&mut self) {
        self.clusters.reset();
        self.edge_parts.reset();
        self.heap_arena.clear();
        self.clusters_deactivation.clear();
        self.clusters_next_edge_event.clear();
        self.active_singletons.clear();
        self.phase1_edges.clear();
        self.inactive_merge_events.clear();
        self.path_visited.clear();
        self.queue.clear();
        self.surviving_roots.clear();
        self.candidate_nodes.clear();
        self.candidate_edges.clear();
        self.candidate_edge_inactive_merge.clear();
        self.selected_nodes.clear();
        self.selected_edges.clear();
        self.merged_necessary.clear();
    }

    pub(crate) fn ingest_sparse_iter(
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
            let prize = validate_and_canonicalize_prize(node, raw_prize)?;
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

    pub(crate) fn ingest_dense_prizes(&mut self, prizes: &[f64]) -> Result<(), ProblemError> {
        validate_dense_prize_len(self.num_nodes, prizes.len())?;
        for (node, &raw_prize) in prizes.iter().enumerate() {
            let prize = validate_and_canonicalize_prize(node, raw_prize)?;
            if prize > 0.0 {
                self.prizes.set(node, prize);
                self.sparse_prizes.push((node, prize));
            }
        }
        Ok(())
    }

    #[inline]
    fn map_edge_cost_err(err: EdgeCostError) -> SolveError {
        match err {
            EdgeCostError::LengthMismatch {
                num_edges,
                num_costs,
            } => ProblemError::EdgeCostLengthMismatch {
                num_edges,
                num_costs,
            }
            .into(),
            EdgeCostError::InvalidCost { edge_index, cost } => {
                ProblemError::InvalidEdgeCost { edge_index, cost }.into()
            }
        }
    }

    pub(crate) fn solve_sparse_slices_to_scratch(
        &mut self,
        graph: &Graph,
        edge_costs: CostSlice<'_>,
        nodes: &[usize],
        prizes: &[f64],
        constraint: Constraint,
        pruning: InternalPruning,
    ) -> Result<RawSelection<'_>, SolveError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        debug_assert_eq!(nodes.len(), prizes.len());
        constraint.validate(self.num_nodes)?;
        self.reset_prizes();
        self.ingest_sparse_iter(nodes.iter().copied().zip(prizes.iter().copied()))?;
        self.solve_ingested_with_cost_slice(graph, edge_costs, 1.0, constraint, pruning)
    }

    pub(crate) fn solve_sparse_with_costs(
        &mut self,
        graph: &Arc<Graph>,
        edge_costs: CostSlice<'_>,
        prizes: &[(usize, f64)],
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        constraint.validate(self.num_nodes)?;
        self.reset_prizes();
        self.ingest_sparse_iter(prizes.iter().copied())?;
        let raw = self.solve_ingested_with_cost_slice(
            graph.as_ref(),
            edge_costs,
            1.0,
            constraint,
            pruning.into(),
        )?;
        let forest =
            Forest::new_unchecked(Arc::clone(graph), raw.nodes.to_vec(), raw.edges.to_vec());
        Ok(Solution::from_parts(forest, raw.objective))
    }

    pub(crate) fn solve_dense_with_costs(
        &mut self,
        graph: &Arc<Graph>,
        edge_costs: CostSlice<'_>,
        prizes: &[f64],
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let raw = self.solve_dense_to_scratch(
            graph.as_ref(),
            edge_costs,
            prizes,
            constraint,
            pruning.into(),
        )?;
        let forest =
            Forest::new_unchecked(Arc::clone(graph), raw.nodes.to_vec(), raw.edges.to_vec());
        Ok(Solution::from_parts(forest, raw.objective))
    }

    pub(crate) fn solve_dense_to_scratch(
        &mut self,
        graph: &Graph,
        edge_costs: CostSlice<'_>,
        prizes: &[f64],
        constraint: Constraint,
        pruning: InternalPruning,
    ) -> Result<RawSelection<'_>, SolveError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        constraint.validate(self.num_nodes)?;
        self.reset_prizes();
        self.ingest_dense_prizes(prizes)?;
        self.solve_ingested_with_cost_slice(graph, edge_costs, 1.0, constraint, pruning)
    }

    fn solve_ingested_with_cost_slice(
        &mut self,
        graph: &Graph,
        edge_costs: CostSlice<'_>,
        prize_scale: f64,
        constraint: Constraint,
        pruning: InternalPruning,
    ) -> Result<RawSelection<'_>, SolveError> {
        match edge_costs {
            CostSlice::Default => self.solve_ingested_to_scratch(
                graph,
                graph.edge_costs(),
                prize_scale,
                constraint,
                pruning,
            ),
            CostSlice::Validated(valid_costs) => {
                self.solve_ingested_to_scratch(graph, valid_costs, prize_scale, constraint, pruning)
            }
            CostSlice::Unvalidated(override_costs) => {
                // Validate and canonicalize into `canonical_costs` (only copied on `-0.0`).
                let mut scratch = std::mem::take(&mut self.canonical_costs);
                let result = match validate_and_canonicalize_edge_costs(
                    override_costs,
                    graph.num_edges(),
                    &mut scratch,
                ) {
                    Ok(costs) => {
                        let res = self.solve_ingested_to_scratch(
                            graph,
                            costs,
                            prize_scale,
                            constraint,
                            pruning,
                        );
                        res.map(|raw| (raw.num_components, raw.objective))
                    }
                    Err(err) => Err(Self::map_edge_cost_err(err)),
                };
                self.canonical_costs = scratch;
                let (num_components, objective) = result?;
                Ok(RawSelection {
                    nodes: &self.selected_nodes,
                    edges: &self.selected_edges,
                    num_components,
                    objective,
                })
            }
        }
    }

    /// Solves the already-ingested prize query against validated canonical
    /// `edge_costs` and `prize_scale`, writing the selected vertex/edge IDs into
    /// reusable workspace scratch buffers with zero inner-loop heap allocations.
    pub(crate) fn solve_ingested_to_scratch(
        &mut self,
        graph: &Graph,
        edge_costs: &[f64],
        prize_scale: f64,
        constraint: Constraint,
        pruning: InternalPruning,
    ) -> Result<RawSelection<'_>, SolveError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        debug_assert_eq!(edge_costs.len(), graph.num_edges());
        if !prize_scale.is_finite() || prize_scale < 0.0 {
            return Err(ProblemError::InvalidPrizeScale { scale: prize_scale }.into());
        }
        let prize_scale = if prize_scale == 0.0 { 0.0 } else { prize_scale };

        self.reset_run_state();

        let num_nodes = self.num_nodes;
        let num_edges = graph.num_edges();
        let required_node = constraint.required_node();
        let target_active = constraint.target_num_active_clusters();

        if let Some(root) = required_node {
            self.clusters.set_singleton(root, Cluster::root_singleton());
        }

        if prize_scale == 1.0 {
            for &(node, prize) in &self.sparse_prizes {
                if required_node == Some(node) {
                    continue;
                }
                self.clusters
                    .set_singleton(node, Cluster::active_singleton(prize));
                self.active_singletons.push(node);
            }
        } else {
            for &(node, prize) in &self.sparse_prizes {
                let scaled = prize * prize_scale;
                if !scaled.is_finite() {
                    return Err(ProblemError::InvalidPrizeScale { scale: prize_scale }.into());
                }
                if required_node == Some(node) || scaled == 0.0 {
                    continue;
                }
                self.clusters
                    .set_singleton(node, Cluster::active_singleton(scaled));
                self.active_singletons.push(node);
            }
        }

        let num_active_clusters = self.active_singletons.len();

        // Fast exit: zero-prize pre-deactivation already satisfies target_active.
        if num_active_clusters <= target_active {
            match required_node {
                Some(root) => {
                    self.selected_nodes.push(root);
                }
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
                    self.selected_nodes
                        .extend_from_slice(&self.active_singletons);
                }
            }
            let objective = self.score_selected(edge_costs, prize_scale)?;
            let num_components = self.selected_nodes.len();
            return Ok(RawSelection {
                nodes: &self.selected_nodes,
                edges: &self.selected_edges,
                num_components,
                objective,
            });
        }

        let use_lazy = policy::should_use_lazy_csr(num_nodes, num_edges, num_active_clusters);

        let mut observer = NoopObserver;
        let mut engine = GrowthEngine {
            graph,
            edge_costs,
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

        extract_candidate_into_scratch(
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

        match pruning {
            InternalPruning::Strong => {
                let req_local = required_node.map(|node| {
                    self.candidate_nodes
                        .binary_search(&node)
                        .expect("required node must belong to candidate forest")
                });
                let prizes = &self.prizes;
                if prize_scale == 1.0 {
                    strong_prune_into(
                        graph,
                        edge_costs,
                        &self.candidate_nodes,
                        &self.candidate_edges,
                        req_local,
                        |node| prizes.get_or_default(node),
                        &mut self.prune_scratch,
                        &mut self.selected_nodes,
                        &mut self.selected_edges,
                    )?;
                } else {
                    strong_prune_into(
                        graph,
                        edge_costs,
                        &self.candidate_nodes,
                        &self.candidate_edges,
                        req_local,
                        |node| {
                            let scaled = prizes.get_or_default(node) * prize_scale;
                            if scaled == 0.0 { 0.0 } else { scaled }
                        },
                        &mut self.prune_scratch,
                        &mut self.selected_nodes,
                        &mut self.selected_edges,
                    )?;
                }
            }
            InternalPruning::Gw => {
                self.merged_necessary.clear();
                self.merged_necessary
                    .resize(self.clusters.merged_len(), false);
                self.necessary_singletons.reset();
                let mut necessary = WorkspaceNecessary {
                    clusters: &self.clusters,
                    singletons: &mut self.necessary_singletons,
                    merged: &mut self.merged_necessary,
                };
                gw_prune_into(
                    graph,
                    &self.candidate_nodes,
                    &self.candidate_edges,
                    &self.candidate_edge_inactive_merge,
                    &self.inactive_merge_events,
                    &mut self.queue,
                    &mut necessary,
                    &mut self.prune_scratch,
                    &mut self.selected_nodes,
                    &mut self.selected_edges,
                );
            }
            InternalPruning::None => {
                self.selected_nodes.extend_from_slice(&self.candidate_nodes);
                self.selected_edges.extend_from_slice(&self.candidate_edges);
            }
        }

        let objective = self.score_selected(edge_costs, prize_scale)?;
        let num_components = self.selected_nodes.len() - self.selected_edges.len();
        Ok(RawSelection {
            nodes: &self.selected_nodes,
            edges: &self.selected_edges,
            num_components,
            objective,
        })
    }

    fn score_selected(&mut self, edge_costs: &[f64], prize_scale: f64) -> Result<f64, ScoreError> {
        crate::score::score_sparse_slices_with_costs(
            &self.selected_nodes,
            &self.selected_edges,
            edge_costs,
            &self.sparse_prizes,
            prize_scale,
            &mut self.node_marks,
        )
    }
}
