//! Adaptive Goemans-Williamson moat growth.
//!
//! Public entry point [`grow_moats`] and reusable workspace [`GrowthWorkspace`]
//! both execute the shared engine in `engine.rs` over static-dispatch cluster
//! and edge-part storage abstractions.

mod clusters;
mod edge_parts;
mod engine;
pub(crate) mod policy;
mod workspace;

pub(crate) use workspace::GrowthWorkspace;

use std::{fmt, sync::Arc};

use clusters::{Cluster, DenseClusterStore};
use edge_parts::OneShotEdgePartTable;
#[cfg(not(test))]
use engine::NoopObserver;
#[cfg(test)]
use engine::TraceObserver;
use engine::{GrowthEngine, extract_candidate_forest};

use crate::{
    Forest, ForestError, Problem,
    collections::{IndexedMinHeap, NONE, PairingHeapArena},
    storage::EpochSet,
};

/// Edge-part initialization strategy for adaptive GW growth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InitStrategy {
    /// Automatically choose lazy CSR heap construction on sparse-prize problems
    /// and eager edge scanning on dense problems.
    Auto,
    /// Build all non-root singleton edge-part heaps eagerly from the edge table.
    #[cfg(test)]
    Eager,
    /// Build only initially active singleton heaps via the graph's CSR index and
    /// materialize inactive zero-prize singletons lazily upon absorption.
    #[cfg(test)]
    Lazy,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct InactiveMergeEvent {
    pub(crate) inactive_cluster_index: usize,
    pub(crate) active_cluster_node: usize,
    pub(crate) inactive_cluster_node: usize,
}

/// Committed growth event recorded during adaptive GW growth (used by tests).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GrowthEvent {
    Merge(usize),
    Deactivate(usize),
}

/// Immutable output of adaptive Goemans-Williamson moat growth.
///
/// Holds the validated candidate forest inside the surviving components along
/// with the cluster merge and inactive-merge history needed by [`crate::gw_prune`].
/// This value can be borrowed repeatedly across pruning experiments.
#[derive(Debug)]
pub struct GrowthResult {
    candidate: Forest,
    pub(crate) merged_into: Vec<usize>,
    pub(crate) candidate_edge_inactive_merge: Vec<usize>,
    pub(crate) inactive_merge_events: Vec<InactiveMergeEvent>,
    #[cfg(test)]
    pub(crate) events: Vec<(f64, GrowthEvent)>,
    #[cfg(test)]
    pub(crate) moats: Vec<f64>,
    #[cfg(test)]
    pub(crate) remaining_budgets: Vec<f64>,
}

impl GrowthResult {
    /// Returns the candidate forest formed by the surviving GW components.
    pub fn candidate(&self) -> &Forest {
        &self.candidate
    }

    #[cfg(test)]
    pub(crate) fn events(&self) -> &[(f64, GrowthEvent)] {
        &self.events
    }

    #[cfg(test)]
    pub(crate) fn moats(&self) -> &[f64] {
        &self.moats
    }

    #[cfg(test)]
    pub(crate) fn remaining_budgets(&self) -> &[f64] {
        &self.remaining_budgets
    }
}

/// Failure during adaptive Goemans-Williamson growth.
#[derive(Debug)]
pub enum GrowthError {
    NonFinitePrizeSum { cluster_index: usize },
    NonFiniteMoat { cluster_index: usize },
    NonFiniteDeactivationTime { cluster_index: usize },
    NonFiniteEventTime { edge_index: usize },
    NoPendingEvent,
    CandidateForest(ForestError),
}

impl fmt::Display for GrowthError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinitePrizeSum { cluster_index } => write!(
                formatter,
                "cluster {cluster_index} prize sum exceeded the finite f64 range"
            ),
            Self::NonFiniteMoat { cluster_index } => write!(
                formatter,
                "cluster {cluster_index} moat exceeded the finite f64 range"
            ),
            Self::NonFiniteDeactivationTime { cluster_index } => write!(
                formatter,
                "cluster {cluster_index} deactivation time exceeded the finite f64 range"
            ),
            Self::NonFiniteEventTime { edge_index } => write!(
                formatter,
                "edge {edge_index} event time exceeded the finite f64 range"
            ),
            Self::NoPendingEvent => {
                write!(
                    formatter,
                    "growth stopped with no pending cluster or edge event"
                )
            }
            Self::CandidateForest(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for GrowthError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CandidateForest(error) => Some(error),
            _ => None,
        }
    }
}

/// Runs event-driven adaptive Goemans-Williamson moat growth for `problem`.
pub fn grow_moats(problem: &Problem) -> Result<GrowthResult, GrowthError> {
    grow_moats_with_strategy(problem, InitStrategy::Auto)
}

pub(crate) fn grow_moats_with_strategy(
    problem: &Problem,
    strategy: InitStrategy,
) -> Result<GrowthResult, GrowthError> {
    let graph = problem.graph();
    let num_nodes = graph.num_nodes();
    let num_edges = graph.num_edges();
    let prizes = problem.prizes();
    let required_node = problem.required_node();
    let target_active = problem.target_num_active_clusters();

    let mut clusters = DenseClusterStore::with_capacity(num_nodes);
    let mut active_singletons = Vec::new();
    #[cfg(test)]
    let mut observer = TraceObserver::new();
    #[cfg(not(test))]
    let mut observer = NoopObserver;

    let max_pre_deactivate = if required_node.is_some() {
        (num_nodes - 1).saturating_sub(target_active)
    } else {
        num_nodes.saturating_sub(target_active)
    };
    let mut pre_deactivated = 0usize;

    for (node, &prize) in prizes.iter().enumerate() {
        if required_node == Some(node) {
            clusters.push_singleton(Cluster::root_singleton());
        } else if prize == 0.0 && pre_deactivated < max_pre_deactivate {
            // At t = 0, deactivation wins ties with edge events and breaks ties
            // by smaller vertex ID, so zero-prize non-root singletons deactivate
            // immediately until either none remain or `target_active` is met.
            pre_deactivated += 1;
            clusters.push_singleton(Cluster::inactive_zero_prize(false));
            #[cfg(test)]
            observer.events.push((0.0, GrowthEvent::Deactivate(node)));
        } else {
            clusters.push_singleton(Cluster::active_singleton(prize));
            active_singletons.push(node);
        }
    }

    let num_active_clusters = active_singletons.len();

    // Fast exit: zero-prize pre-deactivation already reached the target cluster count.
    if num_active_clusters <= target_active {
        let candidate_nodes = match required_node {
            Some(root) => vec![root],
            None => active_singletons,
        };
        let candidate =
            Forest::new_unchecked(Arc::clone(problem.graph_arc()), candidate_nodes, Vec::new());
        let merged_into = vec![NONE; num_nodes];
        #[cfg(test)]
        let moats = vec![0.0; num_nodes];
        #[cfg(test)]
        let remaining_budgets = clusters.export_remaining_budgets(0.0);
        return Ok(GrowthResult {
            candidate,
            merged_into,
            candidate_edge_inactive_merge: Vec::new(),
            inactive_merge_events: Vec::new(),
            #[cfg(test)]
            events: observer.events,
            #[cfg(test)]
            moats,
            #[cfg(test)]
            remaining_budgets,
        });
    }

    let use_lazy = match strategy {
        #[cfg(test)]
        InitStrategy::Eager => false,
        #[cfg(test)]
        InitStrategy::Lazy => true,
        InitStrategy::Auto => {
            policy::should_use_lazy_csr(num_nodes, num_edges, num_active_clusters)
        }
    };

    let id_cap = if use_lazy { num_nodes } else { 2 * num_nodes };
    let mut clusters_deactivation = IndexedMinHeap::with_capacities(num_active_clusters, id_cap);
    let mut clusters_next_edge_event = IndexedMinHeap::with_capacities(num_active_clusters, id_cap);
    let mut heap_arena = PairingHeapArena::with_capacity(2 * num_edges);
    let mut edge_parts = OneShotEdgePartTable::new(2 * num_edges);
    let mut phase1_edges = if use_lazy {
        Vec::new()
    } else {
        Vec::with_capacity(num_nodes.saturating_sub(1))
    };
    let mut inactive_merge_events = Vec::new();
    let mut path_visited = Vec::new();

    let mut engine = GrowthEngine {
        graph,
        clusters: &mut clusters,
        edge_parts: &mut edge_parts,
        heap_arena: &mut heap_arena,
        clusters_deactivation: &mut clusters_deactivation,
        clusters_next_edge_event: &mut clusters_next_edge_event,
        phase1_edges: &mut phase1_edges,
        inactive_merge_events: &mut inactive_merge_events,
        path_visited: &mut path_visited,
        observer: &mut observer,
    };
    let current_time = engine.run(&active_singletons, target_active, use_lazy)?;

    let mut node_marks = EpochSet::new(num_nodes);
    let mut queue = Vec::new();
    let mut surviving_roots = Vec::new();
    let mut candidate_nodes = Vec::new();
    let mut candidate_edges = Vec::new();
    let mut candidate_edge_inactive_merge = Vec::new();

    let candidate = extract_candidate_forest(
        problem.graph_arc(),
        &clusters,
        &clusters_deactivation,
        required_node,
        &phase1_edges,
        &mut node_marks,
        &mut queue,
        &mut surviving_roots,
        &mut candidate_nodes,
        &mut candidate_edges,
        &mut candidate_edge_inactive_merge,
    );

    let merged_into = clusters.export_merged_into();
    #[cfg(test)]
    let moats = clusters.export_moats();
    #[cfg(test)]
    let remaining_budgets = clusters.export_remaining_budgets(current_time);
    #[cfg(not(test))]
    let _ = current_time;

    Ok(GrowthResult {
        candidate,
        merged_into,
        candidate_edge_inactive_merge,
        inactive_merge_events,
        #[cfg(test)]
        events: observer.events,
        #[cfg(test)]
        moats,
        #[cfg(test)]
        remaining_budgets,
    })
}
