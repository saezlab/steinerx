//! Centralized dispatch policy for adaptive GW growth.

/// Minimum edge count required before lazy CSR initialization can be selected
/// on small graphs.
pub(crate) const LAZY_CSR_MIN_EDGES: usize = 64;

/// Vertex count above which lazy CSR initialization is also eligible regardless
/// of edge count so sparse queries on graphs with many isolated vertices avoid
/// eagerly materializing every singleton.
pub(crate) const LAZY_CSR_MIN_NODES: usize = 512;

/// Returns whether a graph's dimensions qualify for lazy CSR initialization on
/// sparse queries.
#[inline]
pub(crate) const fn lazy_csr_eligible(num_nodes: usize, num_edges: usize) -> bool {
    num_edges >= LAZY_CSR_MIN_EDGES || num_nodes > LAZY_CSR_MIN_NODES
}

/// Returns whether growth should build only initially active singleton heaps via
/// the graph's CSR index and materialize inactive zero-prize singletons lazily
/// on absorption.
///
/// Pure function of problem dimensions and sparsity so repeated queries on an
/// immutable `Graph` stay deterministic before and after CSR construction.
#[inline]
pub(crate) const fn should_use_lazy_csr(
    num_nodes: usize,
    num_edges: usize,
    num_active_clusters: usize,
) -> bool {
    lazy_csr_eligible(num_nodes, num_edges) && num_active_clusters.saturating_mul(4) <= num_nodes
}
