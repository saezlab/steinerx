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

pub(crate) use workspace::{GrowthWorkspace, InternalPruning, RawSelection};

use std::{fmt, sync::Arc};

use clusters::{Cluster, DenseClusterStore};
use edge_parts::{OneShotEdgePartTable, PackedEdgePartTable};
#[cfg(not(test))]
use engine::NoopObserver;
#[cfg(test)]
use engine::TraceObserver;
use engine::{GrowthEngine, extract_candidate_forest};

use crate::{
    Forest, ForestError, Problem,
    collections::{IndexedMinHeap, NONE, PairingHeapArena},
    storage::{EpochSet, SparsePool},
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
/// with the cluster merge and inactive-merge history needed by `gw_prune`.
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

/// Failure during adaptive Goemans-Williamson moat growth.
///
/// Internal growth structures (`SparsePool`, `IndexedMinHeap`, and
/// `PairingHeapArena`) use `u32` indices; graphs whose vertex or half-edge
/// counts exceed those limits return [`GrowthError::CapacityExceeded`] before
/// allocating workspace buffers.
#[non_exhaustive]
#[derive(Debug)]
pub enum GrowthError {
    /// Combining remaining cluster budgets overflowed finite `f64` range.
    NonFinitePrizeSum {
        /// Cluster index whose combined budget overflowed.
        cluster_index: usize,
    },
    /// Advancing a cluster's moat value overflowed finite `f64` range.
    NonFiniteMoat {
        /// Cluster index whose moat overflowed.
        cluster_index: usize,
    },
    /// Computing a cluster's deactivation timestamp overflowed finite `f64` range.
    NonFiniteDeactivationTime {
        /// Cluster index whose deactivation timestamp overflowed.
        cluster_index: usize,
    },
    /// Computing an edge event timestamp overflowed finite `f64` range.
    NonFiniteEventTime {
        /// Edge index whose event timestamp overflowed.
        edge_index: usize,
    },
    /// Growth terminated without any pending edge or deactivation event while
    /// active clusters still exceeded the target count.
    NoPendingEvent,
    /// Candidate forest validation failed.
    CandidateForest(ForestError),
    /// Graph dimensions exceeded an internal `u32`-indexed collection limit.
    CapacityExceeded {
        /// Name of the internal collection whose limit was exceeded.
        component: &'static str,
        /// Requested capacity that exceeded `limit`.
        requested: usize,
        /// Maximum supported capacity for `component`.
        limit: usize,
    },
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
            Self::CapacityExceeded {
                component,
                requested,
                limit,
            } => write!(
                formatter,
                "{component} requested capacity {requested} exceeds supported limit {limit}"
            ),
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

/// Validates that graph dimensions fit within the `u32`-indexed internal
/// collections (`SparsePool`, `IndexedMinHeap`, `PairingHeapArena`) before
/// allocating workspace buffers. Returns `2 * num_edges` (`num_edge_parts`).
pub(crate) fn validate_growth_capacities(
    num_nodes: usize,
    num_edges: usize,
) -> Result<usize, GrowthError> {
    if !SparsePool::<()>::check_capacity(num_nodes) || num_nodes.checked_mul(2).is_none() {
        return Err(GrowthError::CapacityExceeded {
            component: "sparse pool",
            requested: num_nodes,
            limit: SparsePool::<()>::MAX_LEN,
        });
    }
    if !IndexedMinHeap::check_capacity(num_nodes) {
        return Err(GrowthError::CapacityExceeded {
            component: "indexed heap",
            requested: num_nodes,
            limit: IndexedMinHeap::MAX_LEN,
        });
    }
    let Some(num_parts) = num_edges.checked_mul(2) else {
        return Err(GrowthError::CapacityExceeded {
            component: "pairing heap",
            requested: usize::MAX,
            limit: PairingHeapArena::MAX_HANDLE,
        });
    };
    if !PairingHeapArena::check_capacity(num_parts) {
        return Err(GrowthError::CapacityExceeded {
            component: "pairing heap",
            requested: num_parts,
            limit: PairingHeapArena::MAX_HANDLE,
        });
    }
    Ok(num_parts)
}

/// Runs event-driven adaptive Goemans-Williamson moat growth for `problem`.
///
/// Validates internal `u32`-indexed collection capacity bounds (returning
/// [`GrowthError::CapacityExceeded`] if the graph exceeds them) before
/// allocating growth buffers. Non-root zero-prize vertices deactivate
/// immediately at `t = 0` in ascending vertex-ID order until the target active
/// cluster count is reached.
pub fn grow_moats(problem: &Problem) -> Result<GrowthResult, GrowthError> {
    grow_moats_with_strategy(problem, InitStrategy::Auto)
}

#[cfg(test)]
type GrowthRunObserver = TraceObserver;
#[cfg(not(test))]
type GrowthRunObserver = NoopObserver;

fn seed_dense_clusters(
    prizes: &[f64],
    required_node: Option<usize>,
    target_active: usize,
    observer: &mut GrowthRunObserver,
) -> (DenseClusterStore, Vec<usize>) {
    let num_nodes = prizes.len();
    let mut clusters = DenseClusterStore::with_capacity(num_nodes);
    let mut active_singletons = Vec::new();

    let max_pre_deactivate = if required_node.is_some() {
        (num_nodes - 1).saturating_sub(target_active)
    } else {
        num_nodes.saturating_sub(target_active)
    };
    let mut pre_deactivated = 0usize;

    #[cfg(not(test))]
    let _ = observer;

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

    (clusters, active_singletons)
}

fn finish_early_growth(
    problem: &Problem,
    clusters: &DenseClusterStore,
    active_singletons: Vec<usize>,
    observer: GrowthRunObserver,
) -> GrowthResult {
    let num_nodes = problem.graph().num_nodes();
    let candidate_nodes = match problem.required_node() {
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
    #[cfg(not(test))]
    let _ = (clusters, observer);
    GrowthResult {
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
    }
}

#[inline]
const fn resolve_use_lazy(
    strategy: InitStrategy,
    num_nodes: usize,
    num_edges: usize,
    num_active_clusters: usize,
) -> bool {
    match strategy {
        #[cfg(test)]
        InitStrategy::Eager => false,
        #[cfg(test)]
        InitStrategy::Lazy => true,
        InitStrategy::Auto => {
            policy::should_use_lazy_csr(num_nodes, num_edges, num_active_clusters)
        }
    }
}

pub(crate) fn grow_moats_with_strategy(
    problem: &Problem,
    strategy: InitStrategy,
) -> Result<GrowthResult, GrowthError> {
    let graph = problem.graph();
    let num_nodes = graph.num_nodes();
    let num_edges = graph.num_edges();
    let num_parts = validate_growth_capacities(num_nodes, num_edges)?;
    let required_node = problem.required_node();
    let target_active = problem.target_num_active_clusters();

    #[cfg(test)]
    let mut observer = TraceObserver::new();
    #[cfg(not(test))]
    let mut observer = NoopObserver;

    let (mut clusters, active_singletons) = seed_dense_clusters(
        problem.prizes(),
        required_node,
        target_active,
        &mut observer,
    );
    let num_active_clusters = active_singletons.len();

    // Fast exit: zero-prize pre-deactivation already reached the target cluster count.
    if num_active_clusters <= target_active {
        return Ok(finish_early_growth(
            problem,
            &clusters,
            active_singletons,
            observer,
        ));
    }

    let use_lazy = resolve_use_lazy(strategy, num_nodes, num_edges, num_active_clusters);

    let id_cap = if use_lazy { num_nodes } else { 2 * num_nodes };
    let mut clusters_deactivation = IndexedMinHeap::with_capacities(num_active_clusters, id_cap);
    let mut clusters_next_edge_event = IndexedMinHeap::with_capacities(num_active_clusters, id_cap);
    let mut heap_arena = PairingHeapArena::new();
    let mut phase1_edges = if use_lazy {
        Vec::new()
    } else {
        Vec::with_capacity(num_nodes.saturating_sub(1))
    };
    let mut inactive_merge_events = Vec::new();
    let mut path_visited = Vec::new();

    let edge_costs = graph.edge_costs();
    let current_time = if use_lazy {
        let mut edge_parts = PackedEdgePartTable::new(num_parts);
        let mut engine = GrowthEngine {
            graph,
            edge_costs,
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
        engine.run(&active_singletons, target_active, true)?
    } else {
        let mut edge_parts = OneShotEdgePartTable::new(num_parts);
        let mut engine = GrowthEngine {
            graph,
            edge_costs,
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
        engine.run(&active_singletons, target_active, false)?
    };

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

#[cfg(test)]
mod capacity_tests {
    use super::{GrowthError, validate_growth_capacities};
    use crate::{collections::PairingHeapArena, storage::SparsePool};

    #[test]
    fn validate_growth_capacities_checks_u32_thresholds_without_allocating() {
        assert_eq!(validate_growth_capacities(0, 0).unwrap(), 0);
        assert_eq!(validate_growth_capacities(100, 250).unwrap(), 500);

        if SparsePool::<()>::MAX_LEN < usize::MAX {
            assert!(matches!(
                validate_growth_capacities(SparsePool::<()>::MAX_LEN + 1, 0),
                Err(GrowthError::CapacityExceeded {
                    component: "sparse pool",
                    ..
                })
            ));
        }

        // `2 * num_edges` overflow.
        assert!(matches!(
            validate_growth_capacities(16, usize::MAX / 2 + 1),
            Err(GrowthError::CapacityExceeded {
                component: "pairing heap",
                ..
            })
        ));

        // `2 * num_edges` exceeding `u32::MAX - 1`.
        let half_u32 = (PairingHeapArena::MAX_HANDLE / 2) + 1;
        assert!(matches!(
            validate_growth_capacities(16, half_u32),
            Err(GrowthError::CapacityExceeded {
                component: "pairing heap",
                ..
            })
        ));
    }
}
