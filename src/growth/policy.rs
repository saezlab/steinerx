//! Centralized dispatch policy for adaptive GW growth.

/// Minimum edge count required before lazy CSR initialization can be selected.
pub(crate) const LAZY_CSR_MIN_EDGES: usize = 64;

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
    num_edges >= LAZY_CSR_MIN_EDGES && num_active_clusters.saturating_mul(4) <= num_nodes
}
