//! Adaptive Goemans-Williamson moat growth.
//!
//! Adapted from `pcst_fast` (`src/pcst_fast.cc`, commit
//! `25ab31a245b2278848b5a8814924cdb3039b4279`, MIT License), with the upstream
//! `eps = 1e-6` merge tolerance bug fixed and finite-value overflow checks added.

mod indexed_heap;
mod pairing_heap;
mod workspace;

pub(crate) use workspace::GrowthWorkspace;

use std::{fmt, sync::Arc};

use crate::{Forest, ForestError, Problem, graph::IncidentParts};
use indexed_heap::IndexedMinHeap;
use pairing_heap::{NONE, PairingHeap, PairingHeapArena};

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
struct EdgePart {
    deleted: bool,
    heap_node: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct InactiveMergeEvent {
    pub(crate) inactive_cluster_index: usize,
    pub(crate) active_cluster_node: usize,
    pub(crate) inactive_cluster_node: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Cluster {
    pub(super) edge_parts: PairingHeap,
    pub(super) active: bool,
    pub(super) contains_root: bool,
    pub(super) heap_built: bool,
    pub(super) active_start_time: f64,
    pub(super) active_end_time: f64,
    pub(super) merged_into: usize,
    pub(super) remaining_budget: f64,
    pub(super) moat: f64,
    pub(super) skip_up: usize,
    pub(super) skip_up_sum: f64,
    pub(super) merged_along: usize,
    pub(super) child_cluster_1: usize,
    pub(super) child_cluster_2: usize,
}

impl Cluster {
    pub(super) const fn zeroed() -> Self {
        Self {
            edge_parts: PairingHeap::zeroed(),
            active: false,
            contains_root: false,
            heap_built: false,
            active_start_time: 0.0,
            active_end_time: 0.0,
            merged_into: 0,
            remaining_budget: 0.0,
            moat: 0.0,
            skip_up: 0,
            skip_up_sum: 0.0,
            merged_along: 0,
            child_cluster_1: 0,
            child_cluster_2: 0,
        }
    }

    pub(super) const fn inactive_zero_prize(heap_built: bool) -> Self {
        Self {
            edge_parts: PairingHeap::new(),
            active: false,
            contains_root: false,
            heap_built,
            active_start_time: 0.0,
            active_end_time: 0.0,
            merged_into: NONE,
            remaining_budget: 0.0,
            moat: 0.0,
            skip_up: NONE,
            skip_up_sum: 0.0,
            merged_along: NONE,
            child_cluster_1: NONE,
            child_cluster_2: NONE,
        }
    }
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
                write!(formatter, "growth stopped with no pending cluster or edge event")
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
    let endpoints = graph.endpoints();
    let costs = graph.edge_costs();
    let num_edges = graph.num_edges();
    let prizes = problem.prizes();
    let required_node = problem.required_node();
    let target_active = problem.target_num_active_clusters();

    let mut num_active_clusters = if required_node.is_some() {
        num_nodes - 1
    } else {
        num_nodes
    };
    let max_pre_deactivate = num_active_clusters.saturating_sub(target_active);
    let mut pre_deactivated = 0usize;

    let mut clusters = Vec::with_capacity(2 * num_nodes);
    let mut active_singletons = Vec::new();
    #[cfg(test)]
    let mut events = Vec::new();

    for (node, &prize) in prizes.iter().enumerate() {
        let is_root = required_node == Some(node);
        if is_root {
            clusters.push(Cluster {
                edge_parts: PairingHeap::new(),
                active: false,
                contains_root: true,
                heap_built: true,
                active_start_time: 0.0,
                active_end_time: 0.0,
                merged_into: NONE,
                remaining_budget: 0.0,
                moat: 0.0,
                skip_up: NONE,
                skip_up_sum: 0.0,
                merged_along: NONE,
                child_cluster_1: NONE,
                child_cluster_2: NONE,
            });
        } else if prize == 0.0 && pre_deactivated < max_pre_deactivate {
            // At t = 0, deactivation wins ties with edge events and breaks ties
            // by smaller vertex ID, so zero-prize non-root singletons deactivate
            // immediately until either none remain or `target_active` is met.
            pre_deactivated += 1;
            num_active_clusters -= 1;
            clusters.push(Cluster {
                edge_parts: PairingHeap::new(),
                active: false,
                contains_root: false,
                heap_built: false,
                active_start_time: 0.0,
                active_end_time: 0.0,
                merged_into: NONE,
                remaining_budget: 0.0,
                moat: 0.0,
                skip_up: NONE,
                skip_up_sum: 0.0,
                merged_along: NONE,
                child_cluster_1: NONE,
                child_cluster_2: NONE,
            });
            #[cfg(test)]
            events.push((0.0, GrowthEvent::Deactivate(node)));
        } else {
            clusters.push(Cluster {
                edge_parts: PairingHeap::new(),
                active: true,
                contains_root: false,
                heap_built: true,
                active_start_time: 0.0,
                active_end_time: -1.0,
                merged_into: NONE,
                remaining_budget: prize,
                moat: 0.0,
                skip_up: NONE,
                skip_up_sum: 0.0,
                merged_along: NONE,
                child_cluster_1: NONE,
                child_cluster_2: NONE,
            });
            active_singletons.push(node);
        }
    }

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
        let remaining_budgets: Vec<f64> = clusters.iter().map(|c| c.remaining_budget).collect();
        return Ok(GrowthResult {
            candidate,
            merged_into,
            candidate_edge_inactive_merge: Vec::new(),
            inactive_merge_events: Vec::new(),
            #[cfg(test)]
            events,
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
        // Stateless dispatch based purely on problem dimensions and sparsity so
        // repeated queries on an immutable Graph never change behavior after CSR
        // construction.
        InitStrategy::Auto => num_edges >= 64 && num_active_clusters * 4 <= num_nodes,
    };

    let id_cap = if use_lazy { num_nodes } else { 2 * num_nodes };
    let mut clusters_deactivation = IndexedMinHeap::with_capacities(num_active_clusters, id_cap);
    let mut clusters_next_edge_event = IndexedMinHeap::with_capacities(num_active_clusters, id_cap);
    for &node in &active_singletons {
        clusters_deactivation.insert(clusters[node].remaining_budget, node);
    }

    let mut heap_arena = PairingHeapArena::with_capacity(2 * num_edges);
    let mut edge_parts = vec![
        EdgePart {
            deleted: false,
            heap_node: NONE,
        };
        2 * num_edges
    ];
    let mut inactive_merge_events = Vec::new();
    let incident_parts = if use_lazy {
        let csr = graph.incident_parts();
        for &node in &active_singletons {
            csr.for_each_part(node, |part| {
                let edge_index = part / 2;
                let other_node = endpoints[edge_index][(part ^ 1) & 1];
                let cost = costs[edge_index];
                let val = if clusters[other_node].active {
                    cost / 2.0
                } else {
                    cost
                };
                let handle = clusters[node].edge_parts.insert(&mut heap_arena, val, part);
                edge_parts[part] = EdgePart {
                    deleted: false,
                    heap_node: handle,
                };
            });
            if let Some((val, part)) = clusters[node].edge_parts.get_min(&heap_arena) {
                if !val.is_finite() {
                    return Err(GrowthError::NonFiniteEventTime {
                        edge_index: part / 2,
                    });
                }
                clusters_next_edge_event.insert(val, node);
            }
        }
        Some(csr)
    } else {
        for cluster in &mut clusters {
            cluster.heap_built = true;
        }
        for (edge_index, (&[u, v], &cost)) in endpoints.iter().zip(costs).enumerate() {
            // Skip self-loops while preserving original edge IDs 0..num_edges.
            if u == v {
                continue;
            }
            let u_active = clusters[u].active;
            let v_active = clusters[v].active;
            let (u_val, v_val) = if u_active && v_active {
                let half = cost / 2.0;
                (half, half)
            } else if u_active {
                (cost, 0.0)
            } else if v_active {
                (0.0, cost)
            } else {
                (0.0, 0.0)
            };

            let u_part = 2 * edge_index;
            let v_part = u_part + 1;
            let u_handle = if clusters[u].contains_root {
                NONE
            } else {
                clusters[u]
                    .edge_parts
                    .insert(&mut heap_arena, u_val, u_part)
            };
            let v_handle = if clusters[v].contains_root {
                NONE
            } else {
                clusters[v]
                    .edge_parts
                    .insert(&mut heap_arena, v_val, v_part)
            };
            edge_parts[u_part] = EdgePart {
                deleted: false,
                heap_node: u_handle,
            };
            edge_parts[v_part] = EdgePart {
                deleted: false,
                heap_node: v_handle,
            };
        }
        for &node in &active_singletons {
            if let Some((val, part)) = clusters[node].edge_parts.get_min(&heap_arena) {
                if !val.is_finite() {
                    return Err(GrowthError::NonFiniteEventTime {
                        edge_index: part / 2,
                    });
                }
                clusters_next_edge_event.insert(val, node);
            }
        }
        None
    };

    let mut current_time = 0.0_f64;
    let mut phase1_edges: Vec<(usize, usize)> = if use_lazy {
        Vec::new()
    } else {
        Vec::with_capacity(num_nodes.saturating_sub(1))
    };
    let mut path_visited = Vec::new();

    while num_active_clusters > target_active {
        let next_edge = clusters_next_edge_event.peek_min();
        let next_cluster = clusters_deactivation.peek_min();

        let (next_edge_time, next_edge_cluster) = match next_edge {
            Some((t, c)) => (t, c),
            None => (f64::INFINITY, NONE),
        };
        let (next_cluster_time, next_cluster_index) = match next_cluster {
            Some((t, c)) => (t, c),
            None => (f64::INFINITY, NONE),
        };

        if !next_edge_time.is_finite() && !next_cluster_time.is_finite() {
            return Err(GrowthError::NoPendingEvent);
        }

        // Deactivation wins ties with edge events.
        if next_edge_time < next_cluster_time {
            let (_, next_edge_part_index) = remove_next_edge_event(
                &mut clusters,
                &mut heap_arena,
                &edge_parts,
                &mut clusters_next_edge_event,
                next_edge_cluster,
            )?;

            if next_edge_part_index == NONE || edge_parts[next_edge_part_index].deleted {
                continue;
            }

            current_time = current_time.max(next_edge_time);

            let edge_index = next_edge_part_index / 2;
            let other_edge_part_index = next_edge_part_index ^ 1;
            let current_edge_cost = costs[edge_index];

            let (sum_current, cur_finished_moat_sum, current_cluster_index) = get_sum_on_edge_part(
                endpoints,
                &mut clusters,
                &mut path_visited,
                next_edge_part_index,
                current_time,
            );
            let (sum_other, other_finished_moat_sum, other_cluster_index) = get_sum_on_edge_part(
                endpoints,
                &mut clusters,
                &mut path_visited,
                other_edge_part_index,
                current_time,
            );

            if current_cluster_index == other_cluster_index {
                edge_parts[other_edge_part_index].deleted = true;
                continue;
            }

            let remainder = current_edge_cost - sum_current - sum_other;
            let other_active = clusters[other_cluster_index].active;
            let delta = if other_active {
                remainder / 2.0
            } else {
                remainder
            };
            let next_event_time = current_time + delta;
            if remainder > 0.0 && !next_event_time.is_finite() {
                return Err(GrowthError::NonFiniteEventTime { edge_index });
            }
            let makes_progress = if remainder > 0.0 && next_event_time > current_time {
                let next_sum_current = cur_finished_moat_sum
                    + (next_event_time - clusters[current_cluster_index].active_start_time);
                let next_sum_other = if other_active {
                    other_finished_moat_sum
                        + (next_event_time - clusters[other_cluster_index].active_start_time)
                } else {
                    sum_other
                };
                let endpoint_advanced = next_sum_current > sum_current
                    || (other_active && next_sum_other > sum_other);
                let next_remainder = current_edge_cost - next_sum_current - next_sum_other;
                endpoint_advanced && next_remainder < remainder
            } else {
                false
            };

            if !makes_progress {
                // Tight edge (or sub-ULP step cannot strictly advance moats/remainder): merge at current_time.
                edge_parts[other_edge_part_index].deleted = true;
                let mut merge_event_idx = NONE;

                let new_cluster_index = clusters.len();
                let contains_root = clusters[current_cluster_index].contains_root
                    || clusters[other_cluster_index].contains_root;
                let new_active = !contains_root;

                let cur_moat =
                    (current_time - clusters[current_cluster_index].active_start_time).max(0.0);
                if !cur_moat.is_finite() {
                    return Err(GrowthError::NonFiniteMoat {
                        cluster_index: current_cluster_index,
                    });
                }
                let cur_rem =
                    (clusters[current_cluster_index].remaining_budget - cur_moat).max(0.0);
                clusters[current_cluster_index].active = false;
                clusters[current_cluster_index].active_end_time = current_time;
                clusters[current_cluster_index].merged_into = new_cluster_index;
                clusters[current_cluster_index].moat = cur_moat;
                clusters[current_cluster_index].remaining_budget = 0.0;
                clusters_deactivation.delete(current_cluster_index);
                num_active_clusters -= 1;
                clusters_next_edge_event.delete_if_present(current_cluster_index);

                let other_rem = if other_active {
                    let other_moat =
                        (current_time - clusters[other_cluster_index].active_start_time).max(0.0);
                    if !other_moat.is_finite() {
                        return Err(GrowthError::NonFiniteMoat {
                            cluster_index: other_cluster_index,
                        });
                    }
                    let rem =
                        (clusters[other_cluster_index].remaining_budget - other_moat).max(0.0);
                    clusters[other_cluster_index].active = false;
                    clusters[other_cluster_index].active_end_time = current_time;
                    clusters[other_cluster_index].moat = other_moat;
                    clusters[other_cluster_index].remaining_budget = 0.0;
                    clusters_deactivation.delete(other_cluster_index);
                    clusters_next_edge_event.delete_if_present(other_cluster_index);
                    num_active_clusters -= 1;
                    rem
                } else {
                    clusters[other_cluster_index].remaining_budget = 0.0;
                    if !clusters[other_cluster_index].contains_root {
                        if !clusters[other_cluster_index].heap_built {
                            let csr = incident_parts
                                .expect("unmaterialized singleton requires CSR incident_parts");
                            materialize_inactive_singleton_heap(
                                other_cluster_index,
                                current_time,
                                csr,
                                &mut clusters[other_cluster_index],
                                &mut heap_arena,
                                &mut edge_parts,
                            );
                        } else {
                            clusters[other_cluster_index]
                                .edge_parts
                                .clean_min(&mut heap_arena, |p| !edge_parts[p].deleted);
                            let edge_event_update_time =
                                current_time - clusters[other_cluster_index].active_end_time;
                            if !edge_event_update_time.is_finite() {
                                return Err(GrowthError::NonFiniteEventTime { edge_index });
                            }
                            clusters[other_cluster_index]
                                .edge_parts
                                .add_to_heap(&mut heap_arena, edge_event_update_time);
                            if clusters[other_cluster_index]
                                .edge_parts
                                .clean_min(&mut heap_arena, |p| !edge_parts[p].deleted)
                                .is_some_and(|(val, _)| !val.is_finite())
                            {
                                return Err(GrowthError::NonFiniteEventTime { edge_index });
                            }
                        }
                        let (active_cluster_node, inactive_cluster_node) =
                            if next_edge_part_index & 1 == 0 {
                                (endpoints[edge_index][0], endpoints[edge_index][1])
                            } else {
                                (endpoints[edge_index][1], endpoints[edge_index][0])
                            };
                        let event_index = inactive_merge_events.len();
                        inactive_merge_events.push(InactiveMergeEvent {
                            inactive_cluster_index: other_cluster_index,
                            active_cluster_node,
                            inactive_cluster_node,
                        });
                        merge_event_idx = event_index;
                    }
                    0.0
                };
                phase1_edges.push((edge_index, merge_event_idx));
                clusters[other_cluster_index].merged_into = new_cluster_index;

                let new_rem = cur_rem + other_rem;
                if !new_rem.is_finite() {
                    return Err(GrowthError::NonFinitePrizeSum {
                        cluster_index: new_cluster_index,
                    });
                }

                let merged_heap = if contains_root {
                    clusters[current_cluster_index].edge_parts = PairingHeap::new();
                    clusters[other_cluster_index].edge_parts = PairingHeap::new();
                    PairingHeap::new()
                } else {
                    let mut cur_heap = clusters[current_cluster_index].edge_parts;
                    let mut other_heap = clusters[other_cluster_index].edge_parts;
                    let mut merged =
                        PairingHeap::meld(&mut heap_arena, &mut cur_heap, &mut other_heap);
                    clusters[current_cluster_index].edge_parts = cur_heap;
                    clusters[other_cluster_index].edge_parts = other_heap;
                    merged.clean_min(&mut heap_arena, |p| !edge_parts[p].deleted);
                    merged
                };

                clusters.push(Cluster {
                    edge_parts: merged_heap,
                    active: new_active,
                    contains_root,
                    heap_built: true,
                    active_start_time: current_time,
                    active_end_time: if new_active { -1.0 } else { current_time },
                    merged_into: NONE,
                    remaining_budget: if new_active { new_rem } else { 0.0 },
                    moat: 0.0,
                    skip_up: NONE,
                    skip_up_sum: 0.0,
                    merged_along: edge_index,
                    child_cluster_1: current_cluster_index,
                    child_cluster_2: other_cluster_index,
                });

                if new_active {
                    let becoming_inactive_time = current_time + new_rem;
                    if !becoming_inactive_time.is_finite() {
                        return Err(GrowthError::NonFiniteDeactivationTime {
                            cluster_index: new_cluster_index,
                        });
                    }
                    clusters_deactivation.insert(becoming_inactive_time, new_cluster_index);
                    if let Some((min_val, min_part)) = clusters[new_cluster_index]
                        .edge_parts
                        .clean_min(&mut heap_arena, |p| !edge_parts[p].deleted)
                    {
                        if !min_val.is_finite() {
                            return Err(GrowthError::NonFiniteEventTime {
                                edge_index: min_part / 2,
                            });
                        }
                        clusters_next_edge_event.insert(min_val, new_cluster_index);
                    }
                    num_active_clusters += 1;
                }

                #[cfg(test)]
                events.push((current_time, GrowthEvent::Merge(edge_index)));
            } else if other_active {
                clusters_next_edge_event.delete_if_present(current_cluster_index);
                edge_parts[next_edge_part_index].heap_node = clusters[current_cluster_index]
                    .edge_parts
                    .insert(&mut heap_arena, next_event_time, next_edge_part_index);
                if let Some((min_val, min_part)) = clusters[current_cluster_index]
                    .edge_parts
                    .clean_min(&mut heap_arena, |p| !edge_parts[p].deleted)
                {
                    if !min_val.is_finite() {
                        return Err(GrowthError::NonFiniteEventTime {
                            edge_index: min_part / 2,
                        });
                    }
                    clusters_next_edge_event.insert(min_val, current_cluster_index);
                }

                clusters_next_edge_event.delete_if_present(other_cluster_index);
                let other_handle = edge_parts[other_edge_part_index].heap_node;
                heap_arena.mark_stale(other_handle);
                edge_parts[other_edge_part_index].heap_node = clusters[other_cluster_index]
                    .edge_parts
                    .insert(&mut heap_arena, next_event_time, other_edge_part_index);
                if let Some((min_val, min_part)) = clusters[other_cluster_index]
                    .edge_parts
                    .clean_min(&mut heap_arena, |p| !edge_parts[p].deleted)
                {
                    if !min_val.is_finite() {
                        return Err(GrowthError::NonFiniteEventTime {
                            edge_index: min_part / 2,
                        });
                    }
                    clusters_next_edge_event.insert(min_val, other_cluster_index);
                }
            } else {
                clusters_next_edge_event.delete_if_present(current_cluster_index);
                edge_parts[next_edge_part_index].heap_node = clusters[current_cluster_index]
                    .edge_parts
                    .insert(&mut heap_arena, next_event_time, next_edge_part_index);
                if let Some((min_val, min_part)) = clusters[current_cluster_index]
                    .edge_parts
                    .clean_min(&mut heap_arena, |p| !edge_parts[p].deleted)
                {
                    if !min_val.is_finite() {
                        return Err(GrowthError::NonFiniteEventTime {
                            edge_index: min_part / 2,
                        });
                    }
                    clusters_next_edge_event.insert(min_val, current_cluster_index);
                }

                if !clusters[other_cluster_index].contains_root
                    && clusters[other_cluster_index].heap_built
                {
                    let other_end = clusters[other_cluster_index].active_end_time;
                    let other_handle = edge_parts[other_edge_part_index].heap_node;
                    heap_arena.mark_stale(other_handle);
                    edge_parts[other_edge_part_index].heap_node = clusters[other_cluster_index]
                        .edge_parts
                        .insert(&mut heap_arena, other_end, other_edge_part_index);
                }
            }
        } else {
            current_time = current_time.max(next_cluster_time);
            let _ = clusters_deactivation.pop_min();
            let moat = (current_time - clusters[next_cluster_index].active_start_time).max(0.0);
            if !moat.is_finite() {
                return Err(GrowthError::NonFiniteMoat {
                    cluster_index: next_cluster_index,
                });
            }
            clusters[next_cluster_index].active = false;
            clusters[next_cluster_index].active_end_time = current_time;
            clusters[next_cluster_index].moat = moat;
            clusters[next_cluster_index].remaining_budget = 0.0;
            clusters_next_edge_event.delete_if_present(next_cluster_index);
            num_active_clusters -= 1;

            #[cfg(test)]
            events.push((current_time, GrowthEvent::Deactivate(next_cluster_index)));
        }
    }

    let mut node_good = vec![false; num_nodes];
    let mut queue = Vec::new();
    if required_node.is_some() {
        for (cluster_index, cluster) in clusters.iter().enumerate() {
            if cluster.contains_root && cluster.merged_into == NONE {
                mark_nodes_as_good(&clusters, cluster_index, &mut node_good, &mut queue);
                break;
            }
        }
    } else {
        for (cluster_index, cluster) in clusters.iter().enumerate() {
            if cluster.active {
                mark_nodes_as_good(&clusters, cluster_index, &mut node_good, &mut queue);
            }
        }
    }

    let candidate_nodes: Vec<usize> = (0..num_nodes).filter(|&node| node_good[node]).collect();
    let mut candidate_edges = Vec::new();
    let mut candidate_edge_inactive_merge = Vec::new();
    for (edge_index, merge_event_idx) in phase1_edges {
        let [u, v] = endpoints[edge_index];
        if node_good[u] && node_good[v] {
            candidate_edges.push(edge_index);
            candidate_edge_inactive_merge.push(merge_event_idx);
        }
    }
    let candidate = Forest::new_unchecked(
        Arc::clone(problem.graph_arc()),
        candidate_nodes,
        candidate_edges,
    );

    let merged_into: Vec<usize> = clusters.iter().map(|c| c.merged_into).collect();
    #[cfg(test)]
    let moats: Vec<f64> = clusters.iter().map(|c| c.moat).collect();
    #[cfg(test)]
    let remaining_budgets: Vec<f64> = clusters
        .iter()
        .map(|c| {
            if c.active {
                (c.remaining_budget - (current_time - c.active_start_time).max(0.0)).max(0.0)
            } else {
                c.remaining_budget
            }
        })
        .collect();

    Ok(GrowthResult {
        candidate,
        merged_into,
        candidate_edge_inactive_merge,
        inactive_merge_events,
        #[cfg(test)]
        events,
        #[cfg(test)]
        moats,
        #[cfg(test)]
        remaining_budgets,
    })
}

/// Materializes an untouched zero-prize inactive singleton's pairing heap on
/// first absorption at `current_time`, directly inserting live incident edge
/// parts at `current_time` (equivalent to initial key `0.0` shifted by
/// `current_time - active_end_time` with `active_end_time == 0.0`).
fn materialize_inactive_singleton_heap(
    node: usize,
    current_time: f64,
    incident_parts: &IncidentParts,
    cluster: &mut Cluster,
    heap_arena: &mut PairingHeapArena,
    edge_parts: &mut [EdgePart],
) {
    debug_assert!(!cluster.heap_built);
    debug_assert!(!cluster.active);
    debug_assert!(!cluster.contains_root);
    debug_assert_eq!(cluster.active_end_time, 0.0);
    debug_assert_eq!(cluster.merged_into, NONE);
    debug_assert!(current_time.is_finite());

    incident_parts.for_each_part(node, |part| {
        if !edge_parts[part].deleted {
            let handle = cluster.edge_parts.insert(heap_arena, current_time, part);
            edge_parts[part].heap_node = handle;
        }
    });
    cluster.heap_built = true;
}

fn remove_next_edge_event(
    clusters: &mut [Cluster],
    heap_arena: &mut PairingHeapArena,
    edge_parts: &[EdgePart],
    clusters_next_edge_event: &mut IndexedMinHeap,
    cluster_index: usize,
) -> Result<(f64, usize), GrowthError> {
    clusters_next_edge_event.delete(cluster_index);
    let popped = clusters[cluster_index]
        .edge_parts
        .delete_min(heap_arena)
        .expect("cluster in clusters_next_edge_event must have a non-empty pairing heap");
    if let Some((next_val, next_part)) = clusters[cluster_index]
        .edge_parts
        .clean_min(heap_arena, |p| !edge_parts[p].deleted)
    {
        if !next_val.is_finite() {
            return Err(GrowthError::NonFiniteEventTime {
                edge_index: next_part / 2,
            });
        }
        clusters_next_edge_event.insert(next_val, cluster_index);
    }
    Ok(popped)
}

fn get_sum_on_edge_part(
    endpoints: &[[usize; 2]],
    clusters: &mut [Cluster],
    path_visited: &mut Vec<(usize, f64)>,
    edge_part_index: usize,
    current_time: f64,
) -> (f64, f64, usize) {
    let mut cur_cluster = endpoints[edge_part_index / 2][edge_part_index & 1];
    let mut total_sum = 0.0;
    path_visited.clear();

    while clusters[cur_cluster].merged_into != NONE {
        path_visited.push((cur_cluster, total_sum));
        let skip_up = clusters[cur_cluster].skip_up;
        if skip_up != NONE {
            total_sum += clusters[cur_cluster].skip_up_sum;
            cur_cluster = skip_up;
        } else {
            total_sum += clusters[cur_cluster].moat;
            cur_cluster = clusters[cur_cluster].merged_into;
        }
    }

    for &(visited_cluster, visited_sum) in path_visited.iter() {
        clusters[visited_cluster].skip_up = cur_cluster;
        clusters[visited_cluster].skip_up_sum = total_sum - visited_sum;
    }

    if clusters[cur_cluster].active {
        let finished_moat_sum = total_sum;
        total_sum += current_time - clusters[cur_cluster].active_start_time;
        (total_sum, finished_moat_sum, cur_cluster)
    } else {
        total_sum += clusters[cur_cluster].moat;
        (total_sum, total_sum, cur_cluster)
    }
}

fn mark_nodes_as_good(
    clusters: &[Cluster],
    start_cluster: usize,
    node_good: &mut [bool],
    queue: &mut Vec<usize>,
) {
    queue.clear();
    queue.push(start_cluster);
    let mut cursor = 0;
    while cursor < queue.len() {
        let cur = queue[cursor];
        cursor += 1;
        let cluster = &clusters[cur];
        if cluster.merged_along != NONE {
            queue.push(cluster.child_cluster_1);
            queue.push(cluster.child_cluster_2);
        } else {
            node_good[cur] = true;
        }
    }
}
