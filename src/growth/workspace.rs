//! Reusable generation-stamped workspace for exploration-sensitive repeated solves.
//!
//! Eliminates per-query O(n + m) allocation and dense zeroing by pairing
//! `calloc`-backed singleton, edge-part, prize, and marker arrays with monotonic
//! `u32` generation stamps. For sparse-prize queries, per-query setup scales as
//! O(k log k + D_S) where k is the number of positive-prize vertices and D_S is
//! the sum of degrees of vertices materialized during growth.

use std::sync::Arc;

use super::{
    Cluster, GrowthError, InactiveMergeEvent,
    indexed_heap::IndexedMinHeap,
    pairing_heap::{NONE, PairingHeap, PairingHeapArena},
};
use crate::{
    Constraint, Forest, Graph, ProblemError, Pruning, ScoreError, Solution, SolveError,
    forest::pruning::{
        NodeToLocal, candidate_node_adjacency, mark_nodes_as_deleted, strong_prune_validated,
    },
    graph::IncidentParts,
};

const EDGE_DELETED_BIT: u64 = 1u64 << 63;
const EDGE_EPOCH_SHIFT: u32 = 32;
const MAX_EPOCH: u32 = 0x7FFF_FFFF;
const EDGE_HANDLE_MASK: u64 = 0xFFFF_FFFF;
const EDGE_HANDLE_NONE: u32 = u32::MAX;
const SINGLETON_SLOT_MASK: u64 = 0xFFFF_FFFF;

#[inline(always)]
fn pack_edge_part(epoch: u32, deleted: bool, handle: usize) -> u64 {
    debug_assert!(epoch <= MAX_EPOCH);
    let h = if handle == NONE {
        EDGE_HANDLE_NONE
    } else {
        debug_assert!(handle < EDGE_HANDLE_NONE as usize);
        handle as u32
    };
    let del_bit = if deleted { EDGE_DELETED_BIT } else { 0 };
    del_bit | ((epoch as u64) << EDGE_EPOCH_SHIFT) | (h as u64)
}

#[inline(always)]
fn edge_part_epoch(raw: u64) -> u32 {
    ((raw & !EDGE_DELETED_BIT) >> EDGE_EPOCH_SHIFT) as u32
}

#[inline(always)]
fn edge_part_is_deleted_raw(raw: u64, epoch: u32) -> bool {
    (raw & EDGE_DELETED_BIT) != 0 && edge_part_epoch(raw) == epoch
}

#[inline(always)]
fn edge_part_handle_raw(raw: u64, epoch: u32) -> usize {
    if edge_part_epoch(raw) == epoch {
        let h = (raw & EDGE_HANDLE_MASK) as u32;
        if h == EDGE_HANDLE_NONE {
            NONE
        } else {
            h as usize
        }
    } else {
        NONE
    }
}

#[inline(always)]
fn pack_singleton_index(epoch: u32, slot: u32) -> u64 {
    ((epoch as u64) << 32) | (slot as u64)
}

#[derive(Debug)]
pub(crate) struct GrowthWorkspace {
    num_nodes: usize,
    epoch: u32,
    mark_gen: u32,
    necessary_gen_counter: u32,
    heap_arena: PairingHeapArena,
    /// Packed `u64` per edge part (`[deleted:1 | epoch:31 | heap_handle:32]`),
    /// allocated via `vec![0u64; ...]` so OS zero-pages stay unfaulted until touched.
    edge_parts: Vec<u64>,
    /// Packed `u64` per vertex (`[epoch:32 | singleton_pool_slot:32]`),
    /// allocated via `vec![0u64; ...]` so untouched singletons stay unfaulted and
    /// materialized clusters live densely in `singleton_pool`.
    singleton_index: Vec<u64>,
    singleton_pool: Vec<Cluster>,
    merged: Vec<Cluster>,
    clusters_deactivation: IndexedMinHeap,
    clusters_next_edge_event: IndexedMinHeap,
    prize_gen: Vec<u32>,
    prize_val: Vec<f64>,
    node_mark_gen: Vec<u32>,
    necessary_gen: Vec<u32>,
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
            epoch: 0,
            mark_gen: 0,
            necessary_gen_counter: 0,
            heap_arena: PairingHeapArena::with_capacity(2 * num_edges),
            edge_parts: vec![0u64; 2 * num_edges],
            singleton_index: vec![0u64; num_nodes],
            singleton_pool: Vec::new(),
            merged: Vec::new(),
            clusters_deactivation: IndexedMinHeap::with_capacities(0, num_nodes),
            clusters_next_edge_event: IndexedMinHeap::with_capacities(0, num_nodes),
            prize_gen: vec![0u32; num_nodes],
            prize_val: vec![0.0_f64; num_nodes],
            node_mark_gen: vec![0u32; num_nodes],
            necessary_gen: vec![0u32; num_nodes],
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
        self.epoch = MAX_EPOCH - 1;
        self.mark_gen = u32::MAX - 1;
        self.necessary_gen_counter = u32::MAX - 1;
    }

    fn begin_query(&mut self) {
        self.heap_arena.clear();
        self.clusters_deactivation.clear();
        self.clusters_next_edge_event.clear();
        self.singleton_pool.clear();
        self.merged.clear();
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

        if self.epoch == MAX_EPOCH {
            self.edge_parts.fill(0);
            self.singleton_index.fill(0);
            self.prize_gen.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }

    #[inline]
    fn next_mark_gen(&mut self) -> u32 {
        if self.mark_gen == u32::MAX {
            self.node_mark_gen.fill(0);
            self.mark_gen = 1;
        } else {
            self.mark_gen += 1;
        }
        self.mark_gen
    }

    #[inline]
    fn next_necessary_gen(&mut self) -> u32 {
        if self.necessary_gen_counter == u32::MAX {
            self.necessary_gen.fill(0);
            self.necessary_gen_counter = 1;
        } else {
            self.necessary_gen_counter += 1;
        }
        self.necessary_gen_counter
    }

    #[inline]
    fn edge_part_is_deleted(&self, part: usize) -> bool {
        edge_part_is_deleted_raw(self.edge_parts[part], self.epoch)
    }

    #[inline]
    fn edge_part_heap_node(&self, part: usize) -> usize {
        edge_part_handle_raw(self.edge_parts[part], self.epoch)
    }

    #[inline]
    fn set_edge_part(&mut self, part: usize, deleted: bool, heap_node: usize) {
        self.edge_parts[part] = pack_edge_part(self.epoch, deleted, heap_node);
    }

    #[inline]
    fn mark_edge_part_deleted(&mut self, part: usize) {
        let raw = self.edge_parts[part];
        if edge_part_epoch(raw) == self.epoch {
            self.edge_parts[part] = raw | EDGE_DELETED_BIT;
        } else {
            self.edge_parts[part] = pack_edge_part(self.epoch, true, NONE);
        }
    }

    #[inline(always)]
    fn singleton_slot(&self, node: usize) -> Option<usize> {
        let raw = self.singleton_index[node];
        if (raw >> 32) as u32 == self.epoch {
            Some((raw & SINGLETON_SLOT_MASK) as usize)
        } else {
            None
        }
    }

    #[inline]
    fn set_singleton(&mut self, node: usize, cluster: Cluster) {
        let raw = self.singleton_index[node];
        if (raw >> 32) as u32 == self.epoch {
            self.singleton_pool[(raw & SINGLETON_SLOT_MASK) as usize] = cluster;
        } else {
            let slot = self.singleton_pool.len();
            assert!(slot < u32::MAX as usize, "singleton pool exceeds u32::MAX");
            self.singleton_pool.push(cluster);
            self.singleton_index[node] = pack_singleton_index(self.epoch, slot as u32);
        }
    }

    #[inline]
    fn cluster_is_active(&self, cluster_index: usize) -> bool {
        if cluster_index < self.num_nodes {
            self.singleton_slot(cluster_index)
                .is_some_and(|slot| self.singleton_pool[slot].active)
        } else {
            self.merged[cluster_index - self.num_nodes].active
        }
    }

    #[inline]
    fn cluster_contains_root(&self, cluster_index: usize) -> bool {
        if cluster_index < self.num_nodes {
            self.singleton_slot(cluster_index)
                .is_some_and(|slot| self.singleton_pool[slot].contains_root)
        } else {
            self.merged[cluster_index - self.num_nodes].contains_root
        }
    }

    #[inline]
    fn cluster_heap_built(&self, cluster_index: usize) -> bool {
        if cluster_index < self.num_nodes {
            self.singleton_slot(cluster_index)
                .is_some_and(|slot| self.singleton_pool[slot].heap_built)
        } else {
            true
        }
    }

    #[inline]
    fn cluster_merged_into(&self, cluster_index: usize) -> usize {
        if cluster_index < self.num_nodes {
            self.singleton_slot(cluster_index)
                .map_or(NONE, |slot| self.singleton_pool[slot].merged_into)
        } else {
            self.merged[cluster_index - self.num_nodes].merged_into
        }
    }

    #[inline]
    fn cluster_ref(&self, cluster_index: usize) -> &Cluster {
        if cluster_index < self.num_nodes {
            let raw = self.singleton_index[cluster_index];
            debug_assert_eq!((raw >> 32) as u32, self.epoch);
            &self.singleton_pool[(raw & SINGLETON_SLOT_MASK) as usize]
        } else {
            &self.merged[cluster_index - self.num_nodes]
        }
    }

    #[inline]
    fn cluster_mut_stamped(&mut self, cluster_index: usize) -> &mut Cluster {
        if cluster_index < self.num_nodes {
            let raw = self.singleton_index[cluster_index];
            debug_assert_eq!((raw >> 32) as u32, self.epoch);
            &mut self.singleton_pool[(raw & SINGLETON_SLOT_MASK) as usize]
        } else {
            &mut self.merged[cluster_index - self.num_nodes]
        }
    }

    #[inline]
    fn ensure_singleton_stamped(&mut self, node: usize) -> &mut Cluster {
        let raw = self.singleton_index[node];
        let slot = if (raw >> 32) as u32 == self.epoch {
            (raw & SINGLETON_SLOT_MASK) as usize
        } else {
            let s = self.singleton_pool.len();
            assert!(s < u32::MAX as usize, "singleton pool exceeds u32::MAX");
            self.singleton_pool
                .push(Cluster::inactive_zero_prize(false));
            self.singleton_index[node] = pack_singleton_index(self.epoch, s as u32);
            s
        };
        &mut self.singleton_pool[slot]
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

    fn ingest_sparse_prizes(&mut self, prizes: &[(usize, f64)]) -> Result<(), ProblemError> {
        let num_nodes = self.num_nodes;
        let epoch = self.epoch;
        for &(node, raw_prize) in prizes {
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
            if self.prize_gen[node] == epoch {
                return Err(ProblemError::DuplicatePrizeNode { node_index: node });
            }
            let prize = if raw_prize == 0.0 { 0.0 } else { raw_prize };
            self.prize_gen[node] = epoch;
            self.prize_val[node] = prize;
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
        let epoch = self.epoch;
        for (node, &raw_prize) in prizes.iter().enumerate() {
            if !raw_prize.is_finite() || raw_prize < 0.0 {
                return Err(ProblemError::InvalidPrize {
                    node_index: node,
                    prize: raw_prize,
                });
            }
            if raw_prize > 0.0 {
                self.prize_gen[node] = epoch;
                self.prize_val[node] = raw_prize;
                self.sparse_prizes.push((node, raw_prize));
            }
        }
        Ok(())
    }

    fn ingest_sparse_slices(
        &mut self,
        nodes: &[usize],
        prizes: &[f64],
    ) -> Result<(), ProblemError> {
        debug_assert_eq!(nodes.len(), prizes.len());
        let num_nodes = self.num_nodes;
        let epoch = self.epoch;
        for (&node, &raw_prize) in nodes.iter().zip(prizes) {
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
            if self.prize_gen[node] == epoch {
                return Err(ProblemError::DuplicatePrizeNode { node_index: node });
            }
            let prize = if raw_prize == 0.0 { 0.0 } else { raw_prize };
            self.prize_gen[node] = epoch;
            self.prize_val[node] = prize;
            if prize > 0.0 {
                self.sparse_prizes.push((node, prize));
            }
        }
        self.sparse_prizes.sort_unstable_by_key(|&(node, _)| node);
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
        Self::validate_constraint(self.num_nodes, constraint)?;
        self.begin_query();
        self.ingest_sparse_slices(nodes, prizes)?;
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
        self.ingest_sparse_prizes(prizes)?;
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
        let endpoints = graph.endpoints();
        let costs = graph.edge_costs();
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

        let epoch = self.epoch;
        if let Some(root) = required_node {
            self.set_singleton(
                root,
                Cluster {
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
                },
            );
        }

        for i in 0..self.sparse_prizes.len() {
            let (node, prize) = self.sparse_prizes[i];
            if required_node == Some(node) {
                continue;
            }
            self.set_singleton(
                node,
                Cluster {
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
                },
            );
            self.active_singletons.push(node);
        }

        let mut num_active_clusters = self.active_singletons.len();

        // Fast exit: zero-prize pre-deactivation already satisfies target_active.
        if num_active_clusters <= target_active {
            let candidate_nodes = match required_node {
                Some(root) => vec![root],
                None => {
                    let mut need = target_active - num_active_clusters;
                    let mut v = num_nodes;
                    while need > 0 && v > 0 {
                        v -= 1;
                        if self.singleton_slot(v).is_none() {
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

        // Identical stateless sparsity dispatch as stateless `grow_moats`.
        let use_lazy = num_edges >= 64 && num_active_clusters * 4 <= num_nodes;

        for i in 0..self.active_singletons.len() {
            let node = self.active_singletons[i];
            let budget = self.cluster_ref(node).remaining_budget;
            self.clusters_deactivation.insert(budget, node);
        }

        let incident_parts: Option<&IncidentParts> = if use_lazy {
            let csr = graph.incident_parts();
            for i in 0..self.active_singletons.len() {
                let node = self.active_singletons[i];
                let mut heap = PairingHeap::new();
                csr.for_each_part(node, |part| {
                    let edge_index = part / 2;
                    let other_node = endpoints[edge_index][(part ^ 1) & 1];
                    let cost = costs[edge_index];
                    let val = if self.cluster_is_active(other_node) {
                        cost / 2.0
                    } else {
                        cost
                    };
                    let handle = heap.insert(&mut self.heap_arena, val, part);
                    self.edge_parts[part] = pack_edge_part(epoch, false, handle);
                });
                self.cluster_mut_stamped(node).edge_parts = heap;
                if let Some((val, part)) = heap.get_min(&self.heap_arena) {
                    if !val.is_finite() {
                        return Err(GrowthError::NonFiniteEventTime {
                            edge_index: part / 2,
                        }
                        .into());
                    }
                    self.clusters_next_edge_event.insert(val, node);
                }
            }
            Some(csr)
        } else {
            self.singleton_pool
                .reserve(num_nodes.saturating_sub(self.singleton_pool.len()));
            for v in 0..num_nodes {
                if self.singleton_slot(v).is_none() {
                    self.set_singleton(v, Cluster::inactive_zero_prize(true));
                }
            }
            for (edge_index, (&[u, v], &cost)) in endpoints.iter().zip(costs).enumerate() {
                if u == v {
                    continue;
                }
                let u_slot = (self.singleton_index[u] & SINGLETON_SLOT_MASK) as usize;
                let v_slot = (self.singleton_index[v] & SINGLETON_SLOT_MASK) as usize;
                let u_active = self.singleton_pool[u_slot].active;
                let v_active = self.singleton_pool[v_slot].active;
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
                let u_handle = if self.singleton_pool[u_slot].contains_root {
                    NONE
                } else {
                    self.singleton_pool[u_slot].edge_parts.insert(
                        &mut self.heap_arena,
                        u_val,
                        u_part,
                    )
                };
                let v_handle = if self.singleton_pool[v_slot].contains_root {
                    NONE
                } else {
                    self.singleton_pool[v_slot].edge_parts.insert(
                        &mut self.heap_arena,
                        v_val,
                        v_part,
                    )
                };
                self.set_edge_part(u_part, false, u_handle);
                self.set_edge_part(v_part, false, v_handle);
            }
            for i in 0..self.active_singletons.len() {
                let node = self.active_singletons[i];
                if let Some((val, part)) =
                    self.cluster_ref(node).edge_parts.get_min(&self.heap_arena)
                {
                    if !val.is_finite() {
                        return Err(GrowthError::NonFiniteEventTime {
                            edge_index: part / 2,
                        }
                        .into());
                    }
                    self.clusters_next_edge_event.insert(val, node);
                }
            }
            None
        };

        let mut current_time = 0.0_f64;

        while num_active_clusters > target_active {
            let next_edge = self.clusters_next_edge_event.peek_min();
            let next_cluster = self.clusters_deactivation.peek_min();

            let (next_edge_time, next_edge_cluster) = match next_edge {
                Some((t, c)) => (t, c),
                None => (f64::INFINITY, NONE),
            };
            let (next_cluster_time, next_cluster_index) = match next_cluster {
                Some((t, c)) => (t, c),
                None => (f64::INFINITY, NONE),
            };

            if !next_edge_time.is_finite() && !next_cluster_time.is_finite() {
                return Err(GrowthError::NoPendingEvent.into());
            }

            // Deactivation wins ties with edge events.
            if next_edge_time < next_cluster_time {
                let (_, next_edge_part_index) = self.remove_next_edge_event(next_edge_cluster)?;

                if next_edge_part_index == NONE || self.edge_part_is_deleted(next_edge_part_index) {
                    continue;
                }

                current_time = current_time.max(next_edge_time);

                let edge_index = next_edge_part_index / 2;
                let other_edge_part_index = next_edge_part_index ^ 1;
                let current_edge_cost = costs[edge_index];

                let (sum_current, cur_finished_moat_sum, current_cluster_index) =
                    self.get_sum_on_edge_part(endpoints, next_edge_part_index, current_time);
                let (sum_other, other_finished_moat_sum, other_cluster_index) =
                    self.get_sum_on_edge_part(endpoints, other_edge_part_index, current_time);

                if current_cluster_index == other_cluster_index {
                    self.mark_edge_part_deleted(other_edge_part_index);
                    continue;
                }

                let remainder = current_edge_cost - sum_current - sum_other;
                let other_active = self.cluster_is_active(other_cluster_index);
                let delta = if other_active {
                    remainder / 2.0
                } else {
                    remainder
                };
                let next_event_time = current_time + delta;
                if remainder > 0.0 && !next_event_time.is_finite() {
                    return Err(GrowthError::NonFiniteEventTime { edge_index }.into());
                }
                let makes_progress = if remainder > 0.0 && next_event_time > current_time {
                    let cur_start = self.cluster_ref(current_cluster_index).active_start_time;
                    let next_sum_current = cur_finished_moat_sum + (next_event_time - cur_start);
                    let next_sum_other = if other_active {
                        let other_start = self.cluster_ref(other_cluster_index).active_start_time;
                        other_finished_moat_sum + (next_event_time - other_start)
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
                    self.mark_edge_part_deleted(other_edge_part_index);
                    let mut merge_event_idx = NONE;

                    let new_cluster_index = num_nodes + self.merged.len();
                    let contains_root = self.cluster_contains_root(current_cluster_index)
                        || self.cluster_contains_root(other_cluster_index);
                    let new_active = !contains_root;

                    let (cur_moat, cur_rem) = {
                        let cur = self.cluster_mut_stamped(current_cluster_index);
                        let moat = (current_time - cur.active_start_time).max(0.0);
                        if !moat.is_finite() {
                            return Err(GrowthError::NonFiniteMoat {
                                cluster_index: current_cluster_index,
                            }
                            .into());
                        }
                        let rem = (cur.remaining_budget - moat).max(0.0);
                        cur.active = false;
                        cur.active_end_time = current_time;
                        cur.merged_into = new_cluster_index;
                        cur.moat = moat;
                        cur.remaining_budget = 0.0;
                        (moat, rem)
                    };
                    let _ = cur_moat;
                    self.clusters_deactivation.delete(current_cluster_index);
                    num_active_clusters -= 1;
                    self.clusters_next_edge_event
                        .delete_if_present(current_cluster_index);

                    let other_rem = if other_active {
                        let rem = {
                            let other = self.cluster_mut_stamped(other_cluster_index);
                            let other_moat = (current_time - other.active_start_time).max(0.0);
                            if !other_moat.is_finite() {
                                return Err(GrowthError::NonFiniteMoat {
                                    cluster_index: other_cluster_index,
                                }
                                .into());
                            }
                            let rem = (other.remaining_budget - other_moat).max(0.0);
                            other.active = false;
                            other.active_end_time = current_time;
                            other.moat = other_moat;
                            other.remaining_budget = 0.0;
                            other.merged_into = new_cluster_index;
                            rem
                        };
                        self.clusters_deactivation.delete(other_cluster_index);
                        self.clusters_next_edge_event
                            .delete_if_present(other_cluster_index);
                        num_active_clusters -= 1;
                        rem
                    } else {
                        if !self.cluster_contains_root(other_cluster_index) {
                            if !self.cluster_heap_built(other_cluster_index) {
                                let csr = incident_parts
                                    .expect("unmaterialized singleton requires CSR incident_parts");
                                self.materialize_inactive_singleton_heap(
                                    other_cluster_index,
                                    current_time,
                                    csr,
                                );
                            } else {
                                let mut other_heap =
                                    self.cluster_ref(other_cluster_index).edge_parts;
                                let other_end =
                                    self.cluster_ref(other_cluster_index).active_end_time;
                                let edge_parts = &self.edge_parts;
                                other_heap.clean_min(&mut self.heap_arena, |p| {
                                    !edge_part_is_deleted_raw(edge_parts[p], epoch)
                                });
                                let edge_event_update_time = current_time - other_end;
                                if !edge_event_update_time.is_finite() {
                                    return Err(
                                        GrowthError::NonFiniteEventTime { edge_index }.into()
                                    );
                                }
                                other_heap
                                    .add_to_heap(&mut self.heap_arena, edge_event_update_time);
                                if other_heap
                                    .clean_min(&mut self.heap_arena, |p| {
                                        !edge_part_is_deleted_raw(edge_parts[p], epoch)
                                    })
                                    .is_some_and(|(val, _)| !val.is_finite())
                                {
                                    return Err(
                                        GrowthError::NonFiniteEventTime { edge_index }.into()
                                    );
                                }
                                self.cluster_mut_stamped(other_cluster_index).edge_parts =
                                    other_heap;
                            }
                            let (active_cluster_node, inactive_cluster_node) =
                                if next_edge_part_index & 1 == 0 {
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
                        let other = if other_cluster_index < num_nodes {
                            self.ensure_singleton_stamped(other_cluster_index)
                        } else {
                            &mut self.merged[other_cluster_index - num_nodes]
                        };
                        other.remaining_budget = 0.0;
                        other.merged_into = new_cluster_index;
                        0.0
                    };
                    self.phase1_edges.push((edge_index, merge_event_idx));

                    let new_rem = cur_rem + other_rem;
                    if !new_rem.is_finite() {
                        return Err(GrowthError::NonFinitePrizeSum {
                            cluster_index: new_cluster_index,
                        }
                        .into());
                    }

                    let merged_heap = if contains_root {
                        self.cluster_mut_stamped(current_cluster_index).edge_parts =
                            PairingHeap::new();
                        self.cluster_mut_stamped(other_cluster_index).edge_parts =
                            PairingHeap::new();
                        PairingHeap::new()
                    } else {
                        let mut cur_heap = self.cluster_ref(current_cluster_index).edge_parts;
                        let mut other_heap = self.cluster_ref(other_cluster_index).edge_parts;
                        let mut merged =
                            PairingHeap::meld(&mut self.heap_arena, &mut cur_heap, &mut other_heap);
                        self.cluster_mut_stamped(current_cluster_index).edge_parts = cur_heap;
                        self.cluster_mut_stamped(other_cluster_index).edge_parts = other_heap;
                        let edge_parts = &self.edge_parts;
                        merged.clean_min(&mut self.heap_arena, |p| {
                            !edge_part_is_deleted_raw(edge_parts[p], epoch)
                        });
                        merged
                    };

                    self.merged.push(Cluster {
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
                            }
                            .into());
                        }
                        self.clusters_deactivation
                            .insert(becoming_inactive_time, new_cluster_index);
                        let mut heap = self.merged[new_cluster_index - num_nodes].edge_parts;
                        let edge_parts = &self.edge_parts;
                        let min_entry = heap.clean_min(&mut self.heap_arena, |p| {
                            !edge_part_is_deleted_raw(edge_parts[p], epoch)
                        });
                        self.merged[new_cluster_index - num_nodes].edge_parts = heap;
                        if let Some((min_val, min_part)) = min_entry {
                            if !min_val.is_finite() {
                                return Err(GrowthError::NonFiniteEventTime {
                                    edge_index: min_part / 2,
                                }
                                .into());
                            }
                            self.clusters_next_edge_event
                                .insert(min_val, new_cluster_index);
                        }
                        num_active_clusters += 1;
                    }
                } else if other_active {
                    self.reinsert_active_part(
                        current_cluster_index,
                        next_edge_part_index,
                        next_event_time,
                    )?;
                    let other_handle = self.edge_part_heap_node(other_edge_part_index);
                    self.heap_arena.mark_stale(other_handle);
                    self.reinsert_active_part(
                        other_cluster_index,
                        other_edge_part_index,
                        next_event_time,
                    )?;
                } else {
                    self.reinsert_active_part(
                        current_cluster_index,
                        next_edge_part_index,
                        next_event_time,
                    )?;

                    if !self.cluster_contains_root(other_cluster_index)
                        && self.cluster_heap_built(other_cluster_index)
                    {
                        let other_end = self.cluster_ref(other_cluster_index).active_end_time;
                        let other_handle = self.edge_part_heap_node(other_edge_part_index);
                        self.heap_arena.mark_stale(other_handle);
                        let mut other_heap = self.cluster_ref(other_cluster_index).edge_parts;
                        let new_handle = other_heap.insert(
                            &mut self.heap_arena,
                            other_end,
                            other_edge_part_index,
                        );
                        self.cluster_mut_stamped(other_cluster_index).edge_parts = other_heap;
                        self.set_edge_part(other_edge_part_index, false, new_handle);
                    }
                }
            } else {
                current_time = current_time.max(next_cluster_time);
                let _ = self.clusters_deactivation.pop_min();
                let c = self.cluster_mut_stamped(next_cluster_index);
                let moat = (current_time - c.active_start_time).max(0.0);
                if !moat.is_finite() {
                    return Err(GrowthError::NonFiniteMoat {
                        cluster_index: next_cluster_index,
                    }
                    .into());
                }
                c.active = false;
                c.active_end_time = current_time;
                c.moat = moat;
                c.remaining_budget = 0.0;
                self.clusters_next_edge_event
                    .delete_if_present(next_cluster_index);
                num_active_clusters -= 1;
            }
        }

        // Sparse candidate extraction: O(|T| log |T| + |merges|), zero O(n) scans.
        let good_mark = self.next_mark_gen();
        if let Some(root) = required_node {
            let mut cur = root;
            while self.cluster_merged_into(cur) != NONE {
                cur = self.cluster_merged_into(cur);
            }
            self.mark_nodes_as_good(cur, good_mark);
        } else {
            self.surviving_roots
                .extend(self.clusters_deactivation.iter_ids());
            for i in 0..self.surviving_roots.len() {
                let root_cluster = self.surviving_roots[i];
                self.mark_nodes_as_good(root_cluster, good_mark);
            }
        }

        self.candidate_nodes.sort_unstable();
        for i in 0..self.phase1_edges.len() {
            let (edge_index, merge_event_idx) = self.phase1_edges[i];
            let [u, v] = endpoints[edge_index];
            if self.node_mark_gen[u] == good_mark && self.node_mark_gen[v] == good_mark {
                self.candidate_edges.push(edge_index);
                self.candidate_edge_inactive_merge.push(merge_event_idx);
            }
        }

        let candidate = Forest::new_unchecked(
            Arc::clone(graph),
            std::mem::take(&mut self.candidate_nodes),
            std::mem::take(&mut self.candidate_edges),
        );

        let forest = match pruning {
            Pruning::Strong => {
                let req_local = required_node.map(|node| {
                    candidate
                        .node_indices()
                        .binary_search(&node)
                        .expect("required node must belong to candidate forest")
                });
                let prize_gen = &self.prize_gen;
                let prize_val = &self.prize_val;
                strong_prune_validated(&candidate, req_local, |node| {
                    if prize_gen[node] == epoch {
                        prize_val[node]
                    } else {
                        0.0
                    }
                })?
            }
            Pruning::Gw => self.gw_prune_candidate(&candidate),
        };

        let objective = self.score_sparse(&forest)?;
        Ok(Solution::from_parts(forest, objective))
    }

    fn reinsert_active_part(
        &mut self,
        cluster_index: usize,
        edge_part_index: usize,
        next_event_time: f64,
    ) -> Result<(), GrowthError> {
        let epoch = self.epoch;
        self.clusters_next_edge_event
            .delete_if_present(cluster_index);
        let mut heap = self.cluster_ref(cluster_index).edge_parts;
        let handle = heap.insert(&mut self.heap_arena, next_event_time, edge_part_index);
        self.set_edge_part(edge_part_index, false, handle);
        let edge_parts = &self.edge_parts;
        let min_entry = heap.clean_min(&mut self.heap_arena, |p| {
            !edge_part_is_deleted_raw(edge_parts[p], epoch)
        });
        self.cluster_mut_stamped(cluster_index).edge_parts = heap;
        if let Some((min_val, min_part)) = min_entry {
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
        let epoch = self.epoch;
        self.clusters_next_edge_event.delete(cluster_index);
        let mut heap = self.cluster_ref(cluster_index).edge_parts;
        let popped = heap
            .delete_min(&mut self.heap_arena)
            .expect("cluster in clusters_next_edge_event must have a non-empty pairing heap");
        let edge_parts = &self.edge_parts;
        let next_min = heap.clean_min(&mut self.heap_arena, |p| {
            !edge_part_is_deleted_raw(edge_parts[p], epoch)
        });
        self.cluster_mut_stamped(cluster_index).edge_parts = heap;
        if let Some((next_val, next_part)) = next_min {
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

    fn materialize_inactive_singleton_heap(
        &mut self,
        node: usize,
        current_time: f64,
        incident_parts: &IncidentParts,
    ) {
        let epoch = self.epoch;
        debug_assert!(node < self.num_nodes);
        debug_assert!(!self.cluster_heap_built(node));
        debug_assert!(current_time.is_finite());

        let mut heap = PairingHeap::new();
        incident_parts.for_each_part(node, |part| {
            if !edge_part_is_deleted_raw(self.edge_parts[part], epoch) {
                let handle = heap.insert(&mut self.heap_arena, current_time, part);
                self.edge_parts[part] = pack_edge_part(epoch, false, handle);
            }
        });
        let mut cluster = Cluster::inactive_zero_prize(true);
        cluster.edge_parts = heap;
        self.set_singleton(node, cluster);
    }

    fn get_sum_on_edge_part(
        &mut self,
        endpoints: &[[usize; 2]],
        edge_part_index: usize,
        current_time: f64,
    ) -> (f64, f64, usize) {
        let mut cur_cluster = endpoints[edge_part_index / 2][edge_part_index & 1];
        if cur_cluster < self.num_nodes && self.singleton_slot(cur_cluster).is_none() {
            return (0.0, 0.0, cur_cluster);
        }

        let mut total_sum = 0.0;
        self.path_visited.clear();

        loop {
            let (merged_into, skip_up, skip_up_sum, moat) = {
                let c = self.cluster_ref(cur_cluster);
                (c.merged_into, c.skip_up, c.skip_up_sum, c.moat)
            };
            if merged_into == NONE {
                break;
            }
            self.path_visited.push((cur_cluster, total_sum));
            if skip_up != NONE {
                total_sum += skip_up_sum;
                cur_cluster = skip_up;
            } else {
                total_sum += moat;
                cur_cluster = merged_into;
            }
        }

        for i in 0..self.path_visited.len() {
            let (visited_cluster, visited_sum) = self.path_visited[i];
            let c = self.cluster_mut_stamped(visited_cluster);
            c.skip_up = cur_cluster;
            c.skip_up_sum = total_sum - visited_sum;
        }

        let c = self.cluster_ref(cur_cluster);
        if c.active {
            let finished_moat_sum = total_sum;
            total_sum += current_time - c.active_start_time;
            (total_sum, finished_moat_sum, cur_cluster)
        } else {
            total_sum += c.moat;
            (total_sum, total_sum, cur_cluster)
        }
    }

    fn mark_nodes_as_good(&mut self, start_cluster: usize, good_mark: u32) {
        self.queue.clear();
        self.queue.push(start_cluster);
        let mut cursor = 0;
        while cursor < self.queue.len() {
            let cur = self.queue[cursor];
            cursor += 1;
            if cur >= self.num_nodes {
                let c = &self.merged[cur - self.num_nodes];
                self.queue.push(c.child_cluster_1);
                self.queue.push(c.child_cluster_2);
            } else {
                self.node_mark_gen[cur] = good_mark;
                self.candidate_nodes.push(cur);
            }
        }
    }

    #[inline]
    fn is_cluster_necessary(&self, nec_gen: u32, cluster_index: usize) -> bool {
        if cluster_index < self.num_nodes {
            self.necessary_gen[cluster_index] == nec_gen
        } else {
            self.merged_necessary[cluster_index - self.num_nodes]
        }
    }

    fn mark_clusters_as_necessary(&mut self, nec_gen: u32, start: usize) {
        let mut cur = start;
        while !self.is_cluster_necessary(nec_gen, cur) {
            if cur < self.num_nodes {
                self.necessary_gen[cur] = nec_gen;
            } else {
                self.merged_necessary[cur - self.num_nodes] = true;
            }
            let next = self.cluster_merged_into(cur);
            if next == NONE {
                return;
            }
            cur = next;
        }
    }

    fn gw_prune_candidate(&mut self, candidate: &Forest) -> Forest {
        let endpoints = candidate.graph().endpoints();
        let cand_nodes = candidate.node_indices().len();

        let node_to_local = NodeToLocal::new(candidate);
        let (offsets, neighbors) = candidate_node_adjacency(candidate, &node_to_local);
        self.merged_necessary.clear();
        self.merged_necessary.resize(self.merged.len(), false);
        let nec_gen = self.next_necessary_gen();
        let mut node_deleted = vec![false; cand_nodes];
        let mut kept_edges = Vec::with_capacity(candidate.edge_indices().len());

        for idx in (0..candidate.edge_indices().len()).rev() {
            let edge_index = candidate.edge_indices()[idx];
            let merge_event_idx = self.candidate_edge_inactive_merge[idx];
            let [u, v] = endpoints[edge_index];
            let local_u = node_to_local.map(u);
            let local_v = node_to_local.map(v);
            if node_deleted[local_u] && node_deleted[local_v] {
                continue;
            }

            if merge_event_idx == NONE {
                self.mark_clusters_as_necessary(nec_gen, u);
                self.mark_clusters_as_necessary(nec_gen, v);
                kept_edges.push(edge_index);
            } else {
                let merge_event = self.inactive_merge_events[merge_event_idx];
                if self.is_cluster_necessary(nec_gen, merge_event.inactive_cluster_index) {
                    kept_edges.push(edge_index);
                    self.mark_clusters_as_necessary(nec_gen, merge_event.inactive_cluster_node);
                    self.mark_clusters_as_necessary(nec_gen, merge_event.active_cluster_node);
                } else {
                    mark_nodes_as_deleted(
                        &offsets,
                        &neighbors,
                        &mut node_deleted,
                        &mut self.queue,
                        node_to_local.map(merge_event.inactive_cluster_node),
                        node_to_local.map(merge_event.active_cluster_node),
                    );
                }
            }
        }

        kept_edges.reverse();
        let kept_nodes = candidate
            .node_indices()
            .iter()
            .zip(node_deleted)
            .filter_map(|(&node, deleted)| (!deleted).then_some(node))
            .collect();

        Forest::new_unchecked(Arc::clone(candidate.graph_arc()), kept_nodes, kept_edges)
    }

    fn score_sparse(&mut self, selection: &Forest) -> Result<f64, ScoreError> {
        let sel_mark = self.next_mark_gen();
        for &node in selection.node_indices() {
            self.node_mark_gen[node] = sel_mark;
        }
        let mut omitted_prizes = 0.0;
        for &(node, prize) in &self.sparse_prizes {
            if self.node_mark_gen[node] != sel_mark {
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
