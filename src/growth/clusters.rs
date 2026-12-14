//! Cluster record and storage abstraction for adaptive GW moat growth.

use crate::{
    collections::{NONE, PairingHeap},
    storage::SparsePool,
};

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
    pub(super) child_cluster_1: usize,
    pub(super) child_cluster_2: usize,
}

impl Cluster {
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
            child_cluster_1: NONE,
            child_cluster_2: NONE,
        }
    }

    pub(super) const fn root_singleton() -> Self {
        Self {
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
            child_cluster_1: NONE,
            child_cluster_2: NONE,
        }
    }

    pub(super) const fn active_singleton(prize: f64) -> Self {
        Self {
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
            child_cluster_1: NONE,
            child_cluster_2: NONE,
        }
    }

    pub(super) const fn merged(
        edge_parts: PairingHeap,
        active: bool,
        contains_root: bool,
        current_time: f64,
        remaining_budget: f64,
        child_cluster_1: usize,
        child_cluster_2: usize,
    ) -> Self {
        Self {
            edge_parts,
            active,
            contains_root,
            heap_built: true,
            active_start_time: current_time,
            active_end_time: if active { -1.0 } else { current_time },
            merged_into: NONE,
            remaining_budget: if active { remaining_budget } else { 0.0 },
            moat: 0.0,
            skip_up: NONE,
            skip_up_sum: 0.0,
            child_cluster_1,
            child_cluster_2,
        }
    }
}

/// Internal storage abstraction for singleton (`0..num_nodes`) and merged
/// (`num_nodes..`) clusters during adaptive GW growth.
pub(super) trait ClusterStore {
    fn num_nodes(&self) -> usize;
    fn next_merged_id(&self) -> usize;
    fn is_singleton_materialized(&self, node: usize) -> bool;
    fn is_active(&self, id: usize) -> bool;
    fn contains_root(&self, id: usize) -> bool;
    fn heap_built(&self, id: usize) -> bool;
    fn merged_into(&self, id: usize) -> usize;
    fn get(&self, id: usize) -> &Cluster;
    fn get_mut(&mut self, id: usize) -> &mut Cluster;
    fn set_singleton(&mut self, node: usize, cluster: Cluster);
    fn ensure_mut(&mut self, id: usize) -> &mut Cluster;
    fn materialize_all_singletons_eager(&mut self);
    fn push_merged(&mut self, cluster: Cluster) -> usize;
    fn merged_children(&self, merged_id: usize) -> (usize, usize);
}

/// Direct-indexed single-shot cluster table for stateless [`crate::grow_moats`].
///
/// Stores singletons `0..num_nodes` and merged clusters `num_nodes..` in one
/// contiguous `Vec<Cluster>` with zero indirection or singleton/merged branching.
#[derive(Debug)]
pub(crate) struct DenseClusterStore {
    num_nodes: usize,
    clusters: Vec<Cluster>,
}

impl DenseClusterStore {
    pub(crate) fn with_capacity(num_nodes: usize) -> Self {
        Self {
            num_nodes,
            clusters: Vec::with_capacity(2 * num_nodes),
        }
    }

    #[inline]
    pub(crate) fn push_singleton(&mut self, cluster: Cluster) {
        debug_assert!(self.clusters.len() < self.num_nodes);
        self.clusters.push(cluster);
    }

    #[inline]
    pub(crate) fn export_merged_into(&self) -> Vec<usize> {
        self.clusters.iter().map(|c| c.merged_into).collect()
    }

    #[cfg(test)]
    pub(crate) fn export_moats(&self) -> Vec<f64> {
        self.clusters.iter().map(|c| c.moat).collect()
    }

    #[cfg(test)]
    pub(crate) fn export_remaining_budgets(&self, current_time: f64) -> Vec<f64> {
        self.clusters
            .iter()
            .map(|c| {
                if c.active {
                    (c.remaining_budget - (current_time - c.active_start_time).max(0.0)).max(0.0)
                } else {
                    c.remaining_budget
                }
            })
            .collect()
    }
}

impl ClusterStore for DenseClusterStore {
    #[inline(always)]
    fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline(always)]
    fn next_merged_id(&self) -> usize {
        self.clusters.len()
    }

    #[inline(always)]
    fn is_singleton_materialized(&self, _node: usize) -> bool {
        true
    }

    #[inline(always)]
    fn is_active(&self, id: usize) -> bool {
        self.clusters[id].active
    }

    #[inline(always)]
    fn contains_root(&self, id: usize) -> bool {
        self.clusters[id].contains_root
    }

    #[inline(always)]
    fn heap_built(&self, id: usize) -> bool {
        self.clusters[id].heap_built
    }

    #[inline(always)]
    fn merged_into(&self, id: usize) -> usize {
        self.clusters[id].merged_into
    }

    #[inline(always)]
    fn get(&self, id: usize) -> &Cluster {
        &self.clusters[id]
    }

    #[inline(always)]
    fn get_mut(&mut self, id: usize) -> &mut Cluster {
        &mut self.clusters[id]
    }

    #[inline(always)]
    fn set_singleton(&mut self, node: usize, cluster: Cluster) {
        self.clusters[node] = cluster;
    }

    #[inline(always)]
    fn ensure_mut(&mut self, id: usize) -> &mut Cluster {
        &mut self.clusters[id]
    }

    fn materialize_all_singletons_eager(&mut self) {
        for cluster in &mut self.clusters {
            cluster.heap_built = true;
        }
    }

    #[inline(always)]
    fn push_merged(&mut self, cluster: Cluster) -> usize {
        let id = self.clusters.len();
        self.clusters.push(cluster);
        id
    }

    #[inline(always)]
    fn merged_children(&self, merged_id: usize) -> (usize, usize) {
        let c = &self.clusters[merged_id];
        (c.child_cluster_1, c.child_cluster_2)
    }
}

/// Reusable generation-stamped cluster table pairing a [`SparsePool`] for
/// singleton vertices `0..num_nodes` with a dense `Vec<Cluster>` for merged
/// clusters `num_nodes..`.
#[derive(Debug)]
pub(crate) struct SparseClusterStore {
    num_nodes: usize,
    singletons: SparsePool<Cluster>,
    merged: Vec<Cluster>,
}

impl SparseClusterStore {
    pub(crate) fn new(num_nodes: usize) -> Self {
        Self {
            num_nodes,
            singletons: SparsePool::new(num_nodes),
            merged: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.singletons.reset();
        self.merged.clear();
    }

    #[inline]
    pub(crate) fn merged_len(&self) -> usize {
        self.merged.len()
    }

    #[cfg(test)]
    pub(crate) fn force_near_wrap(&mut self) {
        self.singletons.force_near_wrap();
    }
}

impl ClusterStore for SparseClusterStore {
    #[inline(always)]
    fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline(always)]
    fn next_merged_id(&self) -> usize {
        self.num_nodes + self.merged.len()
    }

    #[inline(always)]
    fn is_singleton_materialized(&self, node: usize) -> bool {
        self.singletons.contains(node)
    }

    #[inline(always)]
    fn is_active(&self, id: usize) -> bool {
        if id < self.num_nodes {
            self.singletons.get(id).is_some_and(|c| c.active)
        } else {
            self.merged[id - self.num_nodes].active
        }
    }

    #[inline(always)]
    fn contains_root(&self, id: usize) -> bool {
        if id < self.num_nodes {
            self.singletons.get(id).is_some_and(|c| c.contains_root)
        } else {
            self.merged[id - self.num_nodes].contains_root
        }
    }

    #[inline(always)]
    fn heap_built(&self, id: usize) -> bool {
        if id < self.num_nodes {
            self.singletons.get(id).is_some_and(|c| c.heap_built)
        } else {
            true
        }
    }

    #[inline(always)]
    fn merged_into(&self, id: usize) -> usize {
        if id < self.num_nodes {
            self.singletons.get(id).map_or(NONE, |c| c.merged_into)
        } else {
            self.merged[id - self.num_nodes].merged_into
        }
    }

    #[inline(always)]
    fn get(&self, id: usize) -> &Cluster {
        if id < self.num_nodes {
            self.singletons.get_stamped(id)
        } else {
            &self.merged[id - self.num_nodes]
        }
    }

    #[inline(always)]
    fn get_mut(&mut self, id: usize) -> &mut Cluster {
        if id < self.num_nodes {
            self.singletons.get_stamped_mut(id)
        } else {
            &mut self.merged[id - self.num_nodes]
        }
    }

    #[inline]
    fn set_singleton(&mut self, node: usize, cluster: Cluster) {
        self.singletons.insert(node, cluster);
    }

    #[inline]
    fn ensure_mut(&mut self, id: usize) -> &mut Cluster {
        if id < self.num_nodes {
            self.singletons
                .get_or_insert_with(id, || Cluster::inactive_zero_prize(false))
        } else {
            &mut self.merged[id - self.num_nodes]
        }
    }

    fn materialize_all_singletons_eager(&mut self) {
        self.singletons
            .reserve(self.num_nodes.saturating_sub(self.singletons.len()));
        for node in 0..self.num_nodes {
            if !self.singletons.contains(node) {
                self.singletons
                    .insert(node, Cluster::inactive_zero_prize(true));
            }
        }
    }

    #[inline]
    fn push_merged(&mut self, cluster: Cluster) -> usize {
        let id = self.num_nodes + self.merged.len();
        self.merged.push(cluster);
        id
    }

    #[inline(always)]
    fn merged_children(&self, merged_id: usize) -> (usize, usize) {
        let c = &self.merged[merged_id - self.num_nodes];
        (c.child_cluster_1, c.child_cluster_2)
    }
}
