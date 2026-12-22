//! Unified adaptive Goemans-Williamson moat growth engine.
//!
//! Adapted from `pcst_fast` (`src/pcst_fast.cc`, commit
//! `25ab31a245b2278848b5a8814924cdb3039b4279`, MIT License), with the upstream
//! `eps = 1e-6` merge tolerance bug fixed and finite-value overflow checks added.

use std::sync::Arc;

use super::{
    GrowthError, InactiveMergeEvent,
    clusters::{Cluster, ClusterStore},
    edge_parts::EdgePartStore,
};
use crate::{
    Forest, Graph,
    collections::{IndexedMinHeap, NONE, PairingHeap, PairingHeapArena},
    graph::IncidentParts,
    storage::EpochSet,
};

/// Halves a nonnegative edge cost or remainder while preserving strict
/// positivity for the smallest positive subnormal (`f64::from_bits(1)`), so
/// positive-cost edges never collapse to zero-cost event timestamps.
#[inline]
fn halve_positive_preserving(x: f64) -> f64 {
    let half = x * 0.5;
    if half == 0.0 && x > 0.0 {
        f64::from_bits(1)
    } else {
        half
    }
}

/// Zero-cost event hook for recording growth traces in tests.
pub(super) trait GrowthObserver {
    fn on_merge(&mut self, time: f64, edge_index: usize);
    fn on_deactivate(&mut self, time: f64, cluster_index: usize);
}

#[derive(Default)]
pub(super) struct NoopObserver;

impl GrowthObserver for NoopObserver {
    #[inline(always)]
    fn on_merge(&mut self, _time: f64, _edge_index: usize) {}

    #[inline(always)]
    fn on_deactivate(&mut self, _time: f64, _cluster_index: usize) {}
}

#[cfg(test)]
pub(super) struct TraceObserver {
    pub(super) events: Vec<(f64, super::GrowthEvent)>,
}

#[cfg(test)]
impl TraceObserver {
    pub(super) fn new() -> Self {
        Self { events: Vec::new() }
    }
}

#[cfg(test)]
impl GrowthObserver for TraceObserver {
    #[inline]
    fn on_merge(&mut self, time: f64, edge_index: usize) {
        self.events
            .push((time, super::GrowthEvent::Merge(edge_index)));
    }

    #[inline]
    fn on_deactivate(&mut self, time: f64, cluster_index: usize) {
        self.events
            .push((time, super::GrowthEvent::Deactivate(cluster_index)));
    }
}

/// Disjointly borrowed state required to execute one adaptive GW moat growth run.
pub(super) struct GrowthEngine<'a, C: ClusterStore, E: EdgePartStore, O: GrowthObserver> {
    pub(super) graph: &'a Graph,
    pub(super) edge_costs: &'a [f64],
    pub(super) clusters: &'a mut C,
    pub(super) edge_parts: &'a mut E,
    pub(super) heap_arena: &'a mut PairingHeapArena,
    pub(super) clusters_deactivation: &'a mut IndexedMinHeap,
    pub(super) clusters_next_edge_event: &'a mut IndexedMinHeap,
    pub(super) phase1_edges: &'a mut Vec<(usize, usize)>,
    pub(super) inactive_merge_events: &'a mut Vec<InactiveMergeEvent>,
    pub(super) path_visited: &'a mut Vec<(usize, f64)>,
    pub(super) observer: &'a mut O,
}

impl<'a, C: ClusterStore, E: EdgePartStore, O: GrowthObserver> GrowthEngine<'a, C, E, O> {
    /// Runs adaptive GW moat growth starting from already-seeded `active_singletons`
    /// and returns the final growth clock `current_time`.
    pub(super) fn run(
        &mut self,
        active_singletons: &[usize],
        target_active: usize,
        use_lazy: bool,
    ) -> Result<f64, GrowthError> {
        let mut num_active_clusters = active_singletons.len();
        let incident_parts = self.init_queues(active_singletons, use_lazy)?;
        let mut current_time = 0.0_f64;

        while num_active_clusters > target_active {
            let (next_edge_time, next_edge_cluster) = self
                .clusters_next_edge_event
                .peek_min()
                .unwrap_or((f64::INFINITY, NONE));
            let (next_cluster_time, next_cluster_index) = self
                .clusters_deactivation
                .peek_min()
                .unwrap_or((f64::INFINITY, NONE));

            if !next_edge_time.is_finite() && !next_cluster_time.is_finite() {
                return Err(GrowthError::NoPendingEvent);
            }

            // Deactivation wins ties with edge events.
            if next_edge_time < next_cluster_time {
                self.process_edge_event(
                    next_edge_cluster,
                    next_edge_time,
                    incident_parts,
                    &mut current_time,
                    &mut num_active_clusters,
                )?;
            } else {
                self.process_deactivation_event(
                    next_cluster_index,
                    next_cluster_time,
                    &mut current_time,
                    &mut num_active_clusters,
                )?;
            }
        }

        Ok(current_time)
    }

    fn init_queues(
        &mut self,
        active_singletons: &[usize],
        use_lazy: bool,
    ) -> Result<Option<&'a IncidentParts>, GrowthError> {
        for &node in active_singletons {
            let budget = self.clusters.get(node).remaining_budget;
            self.clusters_deactivation.insert(budget, node);
        }

        if use_lazy {
            Ok(Some(self.init_lazy_edge_parts(active_singletons)?))
        } else {
            self.init_eager_edge_parts(active_singletons)?;
            Ok(None)
        }
    }

    fn init_lazy_edge_parts(
        &mut self,
        active_singletons: &[usize],
    ) -> Result<&'a IncidentParts, GrowthError> {
        let endpoints = self.graph.endpoints();
        let costs = self.edge_costs;
        let csr = self.graph.incident_parts();
        for &node in active_singletons {
            let mut heap = PairingHeap::new();
            csr.for_each_part(node, |part| {
                let edge_index = part / 2;
                let other_node = endpoints[edge_index][(part ^ 1) & 1];
                let cost = costs[edge_index];
                let val = if self.clusters.is_active(other_node) {
                    halve_positive_preserving(cost)
                } else {
                    cost
                };
                let handle = heap.insert(self.heap_arena, val, part);
                self.edge_parts.set(part, false, handle);
            });
            self.clusters.get_mut(node).edge_parts = heap;
            if let Some((val, part)) = heap.get_min(self.heap_arena) {
                if !val.is_finite() {
                    return Err(GrowthError::NonFiniteEventTime {
                        edge_index: part / 2,
                    });
                }
                self.clusters_next_edge_event.insert(val, node);
            }
        }
        Ok(csr)
    }

    fn init_eager_edge_parts(&mut self, active_singletons: &[usize]) -> Result<(), GrowthError> {
        let endpoints = self.graph.endpoints();
        let costs = self.edge_costs;
        self.clusters.materialize_all_singletons_eager();
        for (edge_index, (&[u, v], &cost)) in endpoints.iter().zip(costs).enumerate() {
            if u == v {
                continue;
            }
            let u_active = self.clusters.get(u).active;
            let v_active = self.clusters.get(v).active;
            let (u_val, v_val) = if u_active && v_active {
                let half = halve_positive_preserving(cost);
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
            let u_handle = {
                let cu = self.clusters.get_mut(u);
                if cu.contains_root {
                    NONE
                } else {
                    cu.edge_parts.insert(self.heap_arena, u_val, u_part)
                }
            };
            let v_handle = {
                let cv = self.clusters.get_mut(v);
                if cv.contains_root {
                    NONE
                } else {
                    cv.edge_parts.insert(self.heap_arena, v_val, v_part)
                }
            };
            self.edge_parts.set(u_part, false, u_handle);
            self.edge_parts.set(v_part, false, v_handle);
        }
        for &node in active_singletons {
            if let Some((val, part)) = self.clusters.get(node).edge_parts.get_min(self.heap_arena) {
                if !val.is_finite() {
                    return Err(GrowthError::NonFiniteEventTime {
                        edge_index: part / 2,
                    });
                }
                self.clusters_next_edge_event.insert(val, node);
            }
        }
        Ok(())
    }

    #[inline]
    fn process_edge_event(
        &mut self,
        next_edge_cluster: usize,
        next_edge_time: f64,
        incident_parts: Option<&IncidentParts>,
        current_time: &mut f64,
        num_active_clusters: &mut usize,
    ) -> Result<(), GrowthError> {
        let (_, next_edge_part_index) = self.remove_next_edge_event(next_edge_cluster)?;

        if next_edge_part_index == NONE || self.edge_parts.is_deleted(next_edge_part_index) {
            return Ok(());
        }

        *current_time = current_time.max(next_edge_time);
        let time = *current_time;

        let endpoints = self.graph.endpoints();
        let edge_index = next_edge_part_index / 2;
        let other_edge_part_index = next_edge_part_index ^ 1;
        let current_edge_cost = self.edge_costs[edge_index];

        let (sum_current, cur_finished_moat_sum, current_cluster_index) =
            self.get_sum_on_edge_part(endpoints, next_edge_part_index, time);
        let (sum_other, other_finished_moat_sum, other_cluster_index) =
            self.get_sum_on_edge_part(endpoints, other_edge_part_index, time);

        if current_cluster_index == other_cluster_index {
            self.edge_parts.mark_deleted(other_edge_part_index);
            return Ok(());
        }

        let remainder = current_edge_cost - sum_current - sum_other;
        let other_active = self.clusters.is_active(other_cluster_index);
        let delta = if other_active {
            halve_positive_preserving(remainder)
        } else {
            remainder
        };
        let next_event_time = time + delta;
        if remainder > 0.0 && !next_event_time.is_finite() {
            return Err(GrowthError::NonFiniteEventTime { edge_index });
        }

        let makes_progress = self.edge_makes_progress(
            current_edge_cost,
            remainder,
            time,
            next_event_time,
            sum_current,
            cur_finished_moat_sum,
            current_cluster_index,
            sum_other,
            other_finished_moat_sum,
            other_cluster_index,
            other_active,
        );

        if !makes_progress {
            // Tight edge (or sub-ULP step cannot strictly advance moats/remainder): merge at current_time.
            self.merge_clusters(
                edge_index,
                next_edge_part_index,
                other_edge_part_index,
                current_cluster_index,
                other_cluster_index,
                other_active,
                time,
                incident_parts,
                num_active_clusters,
            )
        } else if other_active {
            self.reschedule_active_pair(
                current_cluster_index,
                next_edge_part_index,
                other_cluster_index,
                other_edge_part_index,
                next_event_time,
            )
        } else {
            self.reschedule_active_inactive_pair(
                current_cluster_index,
                next_edge_part_index,
                other_cluster_index,
                other_edge_part_index,
                next_event_time,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn edge_makes_progress(
        &self,
        current_edge_cost: f64,
        remainder: f64,
        current_time: f64,
        next_event_time: f64,
        sum_current: f64,
        cur_finished_moat_sum: f64,
        current_cluster_index: usize,
        sum_other: f64,
        other_finished_moat_sum: f64,
        other_cluster_index: usize,
        other_active: bool,
    ) -> bool {
        if !(remainder > 0.0 && next_event_time > current_time) {
            return false;
        }
        let cur_start = self.clusters.get(current_cluster_index).active_start_time;
        let next_sum_current = cur_finished_moat_sum + (next_event_time - cur_start);
        let next_sum_other = if other_active {
            let other_start = self.clusters.get(other_cluster_index).active_start_time;
            other_finished_moat_sum + (next_event_time - other_start)
        } else {
            sum_other
        };
        let endpoint_advanced =
            next_sum_current > sum_current || (other_active && next_sum_other > sum_other);
        let next_remainder = current_edge_cost - next_sum_current - next_sum_other;
        endpoint_advanced && next_remainder < remainder
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn merge_clusters(
        &mut self,
        edge_index: usize,
        next_edge_part_index: usize,
        other_edge_part_index: usize,
        current_cluster_index: usize,
        other_cluster_index: usize,
        other_active: bool,
        current_time: f64,
        incident_parts: Option<&IncidentParts>,
        num_active_clusters: &mut usize,
    ) -> Result<(), GrowthError> {
        self.edge_parts.mark_deleted(other_edge_part_index);
        let new_cluster_index = self.clusters.next_merged_id();
        let contains_root = self.clusters.contains_root(current_cluster_index)
            || self.clusters.contains_root(other_cluster_index);
        let new_active = !contains_root;

        let cur_rem = self.finalize_active_cluster_for_merge(
            current_cluster_index,
            new_cluster_index,
            current_time,
            num_active_clusters,
        )?;

        let (other_rem, merge_event_idx) = if other_active {
            let rem = self.finalize_active_cluster_for_merge(
                other_cluster_index,
                new_cluster_index,
                current_time,
                num_active_clusters,
            )?;
            (rem, NONE)
        } else {
            let merge_event_idx = self.absorb_inactive_cluster(
                other_cluster_index,
                new_cluster_index,
                edge_index,
                next_edge_part_index,
                current_time,
                incident_parts,
            )?;
            (0.0, merge_event_idx)
        };
        self.phase1_edges.push((edge_index, merge_event_idx));

        let new_rem = cur_rem + other_rem;
        if !new_rem.is_finite() {
            return Err(GrowthError::NonFinitePrizeSum {
                cluster_index: new_cluster_index,
            });
        }

        let merged_heap =
            self.meld_cluster_heaps(current_cluster_index, other_cluster_index, contains_root);

        let pushed_id = self.clusters.push_merged(Cluster::merged(
            merged_heap,
            new_active,
            contains_root,
            current_time,
            new_rem,
            current_cluster_index,
            other_cluster_index,
        ));
        debug_assert_eq!(pushed_id, new_cluster_index);

        if new_active {
            let becoming_inactive_time = current_time + new_rem;
            if !becoming_inactive_time.is_finite() {
                return Err(GrowthError::NonFiniteDeactivationTime {
                    cluster_index: new_cluster_index,
                });
            }
            self.clusters_deactivation
                .insert(becoming_inactive_time, new_cluster_index);
            if let Some((min_val, min_part)) = self
                .clusters
                .get_mut(new_cluster_index)
                .edge_parts
                .clean_min(self.heap_arena, |p| !self.edge_parts.is_deleted(p))
            {
                if !min_val.is_finite() {
                    return Err(GrowthError::NonFiniteEventTime {
                        edge_index: min_part / 2,
                    });
                }
                self.clusters_next_edge_event
                    .insert(min_val, new_cluster_index);
            }
            *num_active_clusters += 1;
        }

        self.observer.on_merge(current_time, edge_index);
        Ok(())
    }

    #[inline]
    fn finalize_active_cluster_for_merge(
        &mut self,
        cluster_index: usize,
        new_cluster_index: usize,
        current_time: f64,
        num_active_clusters: &mut usize,
    ) -> Result<f64, GrowthError> {
        let rem = {
            let cluster = self.clusters.get_mut(cluster_index);
            let moat = (current_time - cluster.active_start_time).max(0.0);
            if !moat.is_finite() {
                return Err(GrowthError::NonFiniteMoat { cluster_index });
            }
            let rem = (cluster.remaining_budget - moat).max(0.0);
            cluster.active = false;
            cluster.active_end_time = current_time;
            cluster.merged_into = new_cluster_index;
            cluster.moat = moat;
            cluster.remaining_budget = 0.0;
            rem
        };
        self.clusters_deactivation.delete(cluster_index);
        self.clusters_next_edge_event
            .delete_if_present(cluster_index);
        *num_active_clusters -= 1;
        Ok(rem)
    }

    #[inline]
    fn absorb_inactive_cluster(
        &mut self,
        other_cluster_index: usize,
        new_cluster_index: usize,
        edge_index: usize,
        next_edge_part_index: usize,
        current_time: f64,
        incident_parts: Option<&IncidentParts>,
    ) -> Result<usize, GrowthError> {
        let mut merge_event_idx = NONE;
        if !self.clusters.contains_root(other_cluster_index) {
            if !self.clusters.heap_built(other_cluster_index) {
                let csr =
                    incident_parts.expect("unmaterialized singleton requires CSR incident_parts");
                self.materialize_inactive_singleton_heap(
                    other_cluster_index,
                    new_cluster_index,
                    current_time,
                    csr,
                );
            } else {
                let other = self.clusters.get_mut(other_cluster_index);
                other
                    .edge_parts
                    .clean_min(self.heap_arena, |p| !self.edge_parts.is_deleted(p));
                let edge_event_update_time = current_time - other.active_end_time;
                if !edge_event_update_time.is_finite() {
                    return Err(GrowthError::NonFiniteEventTime { edge_index });
                }
                other
                    .edge_parts
                    .add_to_heap(self.heap_arena, edge_event_update_time);
                if other
                    .edge_parts
                    .clean_min(self.heap_arena, |p| !self.edge_parts.is_deleted(p))
                    .is_some_and(|(val, _)| !val.is_finite())
                {
                    return Err(GrowthError::NonFiniteEventTime { edge_index });
                }
            }
            let endpoints = self.graph.endpoints();
            let (active_cluster_node, inactive_cluster_node) = if next_edge_part_index & 1 == 0 {
                (endpoints[edge_index][0], endpoints[edge_index][1])
            } else {
                (endpoints[edge_index][1], endpoints[edge_index][0])
            };
            let event_index = self.inactive_merge_events.len();
            self.inactive_merge_events.push(InactiveMergeEvent {
                inactive_cluster_index: other_cluster_index,
                active_cluster_node,
                inactive_cluster_node,
            });
            merge_event_idx = event_index;
        }
        let other = self.clusters.ensure_mut(other_cluster_index);
        other.remaining_budget = 0.0;
        other.merged_into = new_cluster_index;
        Ok(merge_event_idx)
    }

    #[inline]
    fn meld_cluster_heaps(
        &mut self,
        current_cluster_index: usize,
        other_cluster_index: usize,
        contains_root: bool,
    ) -> PairingHeap {
        if contains_root {
            self.clusters.get_mut(current_cluster_index).edge_parts = PairingHeap::new();
            self.clusters.get_mut(other_cluster_index).edge_parts = PairingHeap::new();
            PairingHeap::new()
        } else {
            let mut cur_heap = self.clusters.get(current_cluster_index).edge_parts;
            let mut other_heap = self.clusters.get(other_cluster_index).edge_parts;
            let mut merged = PairingHeap::meld(self.heap_arena, &mut cur_heap, &mut other_heap);
            self.clusters.get_mut(current_cluster_index).edge_parts = cur_heap;
            self.clusters.get_mut(other_cluster_index).edge_parts = other_heap;
            merged.clean_min(self.heap_arena, |p| !self.edge_parts.is_deleted(p));
            merged
        }
    }

    #[inline]
    fn reschedule_active_pair(
        &mut self,
        current_cluster_index: usize,
        next_edge_part_index: usize,
        other_cluster_index: usize,
        other_edge_part_index: usize,
        next_event_time: f64,
    ) -> Result<(), GrowthError> {
        self.reinsert_active_part(current_cluster_index, next_edge_part_index, next_event_time)?;
        let other_handle = self.edge_parts.heap_node(other_edge_part_index);
        self.heap_arena.mark_stale(other_handle);
        self.reinsert_active_part(other_cluster_index, other_edge_part_index, next_event_time)
    }

    #[inline]
    fn reschedule_active_inactive_pair(
        &mut self,
        current_cluster_index: usize,
        next_edge_part_index: usize,
        other_cluster_index: usize,
        other_edge_part_index: usize,
        next_event_time: f64,
    ) -> Result<(), GrowthError> {
        self.reinsert_active_part(current_cluster_index, next_edge_part_index, next_event_time)?;

        if !self.clusters.contains_root(other_cluster_index)
            && self.clusters.heap_built(other_cluster_index)
        {
            let other_handle = self.edge_parts.heap_node(other_edge_part_index);
            self.heap_arena.mark_stale(other_handle);
            let other = self.clusters.get_mut(other_cluster_index);
            let other_end = other.active_end_time;
            let new_handle =
                other
                    .edge_parts
                    .insert(self.heap_arena, other_end, other_edge_part_index);
            self.edge_parts
                .set(other_edge_part_index, false, new_handle);
        }
        Ok(())
    }

    #[inline]
    fn process_deactivation_event(
        &mut self,
        next_cluster_index: usize,
        next_cluster_time: f64,
        current_time: &mut f64,
        num_active_clusters: &mut usize,
    ) -> Result<(), GrowthError> {
        *current_time = current_time.max(next_cluster_time);
        let time = *current_time;
        let _ = self.clusters_deactivation.pop_min();
        let c = self.clusters.get_mut(next_cluster_index);
        let moat = (time - c.active_start_time).max(0.0);
        if !moat.is_finite() {
            return Err(GrowthError::NonFiniteMoat {
                cluster_index: next_cluster_index,
            });
        }
        c.active = false;
        c.active_end_time = time;
        c.moat = moat;
        c.remaining_budget = 0.0;
        self.clusters_next_edge_event
            .delete_if_present(next_cluster_index);
        *num_active_clusters -= 1;

        self.observer.on_deactivate(time, next_cluster_index);
        Ok(())
    }

    fn reinsert_active_part(
        &mut self,
        cluster_index: usize,
        edge_part_index: usize,
        next_event_time: f64,
    ) -> Result<(), GrowthError> {
        self.clusters_next_edge_event
            .delete_if_present(cluster_index);
        let cluster = self.clusters.get_mut(cluster_index);
        let handle = cluster
            .edge_parts
            .insert(self.heap_arena, next_event_time, edge_part_index);
        self.edge_parts.set(edge_part_index, false, handle);
        if let Some((min_val, min_part)) = cluster
            .edge_parts
            .clean_min(self.heap_arena, |p| !self.edge_parts.is_deleted(p))
        {
            if !min_val.is_finite() {
                return Err(GrowthError::NonFiniteEventTime {
                    edge_index: min_part / 2,
                });
            }
            self.clusters_next_edge_event.insert(min_val, cluster_index);
        }
        Ok(())
    }

    fn remove_next_edge_event(
        &mut self,
        cluster_index: usize,
    ) -> Result<(f64, usize), GrowthError> {
        self.clusters_next_edge_event.delete(cluster_index);
        let cluster = self.clusters.get_mut(cluster_index);
        let popped = cluster
            .edge_parts
            .delete_min(self.heap_arena)
            .expect("cluster in clusters_next_edge_event must have a non-empty pairing heap");
        if let Some((next_val, next_part)) = cluster
            .edge_parts
            .clean_min(self.heap_arena, |p| !self.edge_parts.is_deleted(p))
        {
            if !next_val.is_finite() {
                return Err(GrowthError::NonFiniteEventTime {
                    edge_index: next_part / 2,
                });
            }
            self.clusters_next_edge_event
                .insert(next_val, cluster_index);
        }
        Ok(popped)
    }

    /// Materializes an untouched zero-prize inactive singleton's pairing heap on
    /// first absorption at `current_time`.
    ///
    /// Edges to other untouched zero-prize singletons (or an unmerged root
    /// singleton) have zero moat on both endpoints and are scheduled directly at
    /// `current_time + edge_cost`, avoiding immediate pop-and-reschedule churn
    /// at high-degree hubs. Edges whose opposite endpoint already belongs to
    /// `new_cluster_index` are now internal and are discarded immediately.
    fn materialize_inactive_singleton_heap(
        &mut self,
        node: usize,
        new_cluster_index: usize,
        current_time: f64,
        incident_parts: &IncidentParts,
    ) {
        debug_assert!(node < self.clusters.num_nodes());
        debug_assert!(!self.clusters.heap_built(node));
        debug_assert!(current_time.is_finite());

        let endpoints = self.graph.endpoints();
        let costs = self.edge_costs;
        let mut heap = PairingHeap::new();
        incident_parts.for_each_part(node, |part| {
            if self.edge_parts.is_deleted(part) {
                return;
            }
            let edge_index = part >> 1;
            let other_part = part ^ 1;
            let other_node = endpoints[edge_index][other_part & 1];
            let key = if !self.clusters.heap_built(other_node) {
                // Both endpoints are untouched zero-prize inactive singletons
                // (moat sum 0.0). Fall back to `current_time` on overflow so
                // `process_edge_event` preserves exact `NonFiniteEventTime`
                // precedence against simultaneous ties/deactivation.
                let next_time = current_time + costs[edge_index];
                if next_time.is_finite() {
                    next_time
                } else {
                    current_time
                }
            } else {
                // Walk up to the current root cluster of `other_node` without
                // indexing the not-yet-pushed `new_cluster_index`.
                let mut cur = other_node;
                loop {
                    let c = self.clusters.get(cur);
                    let next = c.merged_into;
                    if next == NONE {
                        break;
                    }
                    if next == new_cluster_index {
                        cur = new_cluster_index;
                        break;
                    }
                    cur = if c.skip_up != NONE { c.skip_up } else { next };
                }
                if cur == new_cluster_index {
                    self.edge_parts.mark_deleted(other_part);
                    return;
                }
                if cur == other_node && self.clusters.contains_root(cur) {
                    let next_time = current_time + costs[edge_index];
                    if next_time.is_finite() {
                        next_time
                    } else {
                        current_time
                    }
                } else {
                    current_time
                }
            };
            let handle = heap.insert(self.heap_arena, key, part);
            self.edge_parts.set(part, false, handle);
        });
        let mut cluster = Cluster::inactive_zero_prize(true);
        cluster.edge_parts = heap;
        self.clusters.set_singleton(node, cluster);
    }

    fn get_sum_on_edge_part(
        &mut self,
        endpoints: &[[usize; 2]],
        edge_part_index: usize,
        current_time: f64,
    ) -> (f64, f64, usize) {
        let mut cur_cluster = endpoints[edge_part_index / 2][edge_part_index & 1];
        if cur_cluster < self.clusters.num_nodes()
            && !self.clusters.is_singleton_materialized(cur_cluster)
        {
            return (0.0, 0.0, cur_cluster);
        }

        let mut total_sum = 0.0;
        self.path_visited.clear();

        loop {
            let c = self.clusters.get(cur_cluster);
            let merged_into = c.merged_into;
            if merged_into == NONE {
                break;
            }
            let skip_up = c.skip_up;
            let skip_up_sum = c.skip_up_sum;
            let moat = c.moat;
            self.path_visited.push((cur_cluster, total_sum));
            if skip_up != NONE {
                total_sum += skip_up_sum;
                cur_cluster = skip_up;
            } else {
                total_sum += moat;
                cur_cluster = merged_into;
            }
        }

        for &(visited_cluster, visited_sum) in self.path_visited.iter() {
            let c = self.clusters.get_mut(visited_cluster);
            c.skip_up = cur_cluster;
            c.skip_up_sum = total_sum - visited_sum;
        }

        let c = self.clusters.get(cur_cluster);
        if c.active {
            let finished_moat_sum = total_sum;
            total_sum += current_time - c.active_start_time;
            (total_sum, finished_moat_sum, cur_cluster)
        } else {
            total_sum += c.moat;
            (total_sum, total_sum, cur_cluster)
        }
    }
}

/// Extracts the surviving candidate vertex/edge slices in O(|T| log |T| + |merges|)
/// into reusable workspace buffers without dropping vector capacity.
#[allow(clippy::too_many_arguments)]
pub(super) fn extract_candidate_into_scratch<C: ClusterStore>(
    graph: &Graph,
    clusters: &C,
    clusters_deactivation: &IndexedMinHeap,
    required_node: Option<usize>,
    phase1_edges: &[(usize, usize)],
    node_marks: &mut EpochSet,
    queue: &mut Vec<usize>,
    surviving_roots: &mut Vec<usize>,
    candidate_nodes: &mut Vec<usize>,
    candidate_edges: &mut Vec<usize>,
    candidate_edge_inactive_merge: &mut Vec<usize>,
) {
    node_marks.reset();
    surviving_roots.clear();
    candidate_nodes.clear();
    candidate_edges.clear();
    candidate_edge_inactive_merge.clear();

    if let Some(root) = required_node {
        let mut cur = root;
        while clusters.merged_into(cur) != NONE {
            cur = clusters.merged_into(cur);
        }
        mark_nodes_as_good(clusters, cur, node_marks, queue, candidate_nodes);
    } else {
        surviving_roots.extend(clusters_deactivation.iter_ids());
        for &root_cluster in surviving_roots.iter() {
            mark_nodes_as_good(clusters, root_cluster, node_marks, queue, candidate_nodes);
        }
    }

    candidate_nodes.sort_unstable();
    let endpoints = graph.endpoints();
    for &(edge_index, merge_event_idx) in phase1_edges {
        let [u, v] = endpoints[edge_index];
        if node_marks.contains(u) && node_marks.contains(v) {
            candidate_edges.push(edge_index);
            candidate_edge_inactive_merge.push(merge_event_idx);
        }
    }
}

/// Extracts the surviving candidate [`Forest`] in O(|T| log |T| + |merges|)
/// without scanning all `num_nodes` vertices.
#[allow(clippy::too_many_arguments)]
pub(super) fn extract_candidate_forest<C: ClusterStore>(
    graph: &Arc<Graph>,
    clusters: &C,
    clusters_deactivation: &IndexedMinHeap,
    required_node: Option<usize>,
    phase1_edges: &[(usize, usize)],
    node_marks: &mut EpochSet,
    queue: &mut Vec<usize>,
    surviving_roots: &mut Vec<usize>,
    candidate_nodes: &mut Vec<usize>,
    candidate_edges: &mut Vec<usize>,
    candidate_edge_inactive_merge: &mut Vec<usize>,
) -> Forest {
    extract_candidate_into_scratch(
        graph.as_ref(),
        clusters,
        clusters_deactivation,
        required_node,
        phase1_edges,
        node_marks,
        queue,
        surviving_roots,
        candidate_nodes,
        candidate_edges,
        candidate_edge_inactive_merge,
    );
    Forest::new_unchecked(
        Arc::clone(graph),
        std::mem::take(candidate_nodes),
        std::mem::take(candidate_edges),
    )
}

fn mark_nodes_as_good<C: ClusterStore>(
    clusters: &C,
    start_cluster: usize,
    node_marks: &mut EpochSet,
    queue: &mut Vec<usize>,
    candidate_nodes: &mut Vec<usize>,
) {
    let num_nodes = clusters.num_nodes();
    queue.clear();
    queue.push(start_cluster);
    let mut cursor = 0;
    while cursor < queue.len() {
        let cur = queue[cursor];
        cursor += 1;
        if cur >= num_nodes {
            let (c1, c2) = clusters.merged_children(cur);
            queue.push(c1);
            queue.push(c2);
        } else {
            node_marks.mark(cur);
            candidate_nodes.push(cur);
        }
    }
}
