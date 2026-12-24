//! Native sequential and multi-worker batch execution built on reusable [`Solver`] workspaces.
//!
//! Wraps the generic [`BatchExecutor`] and [`SparseBatch`] primitives for
//! prize-collecting Steiner tree and forest batches while sharing a single
//! immutable [`Arc<Graph>`] (including its lazily built CSR index).

use std::{fmt, sync::Arc};

use crate::{
    Constraint, EdgeCosts, Forest, Graph, Pruning, Solution, SolveError, Solver,
    execution::{
        BatchExecutor, BatchRunError, SparseBatch, SparseBatchError, validate_csr_offsets,
    },
    graph::{CostSlice, EdgeCostError, validate_shared_edge_costs},
    growth::{RawSelection, policy::lazy_csr_eligible},
};

/// Compact sparse batch of prize queries in compressed sparse row (CSR) layout.
///
/// Query `q` (for `0 <= q < num_queries()`) has explicit entries
/// `nodes[offsets[q]..offsets[q + 1]]` with corresponding prizes
/// `prizes[offsets[q]..offsets[q + 1]]`. Unlisted vertices have implicit prize
/// `0.0`.
///
/// Duplicate vertex IDs within the same query are rejected during execution
/// with [`BatchError::QueryFailed`] wrapping a duplicate-prize problem error.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{BatchSolver, Graph, Pruning, SparsePrizeBatch};
///
/// let graph = Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], vec![1.0, 2.0, 1.0]).unwrap());
/// // Query 0: {(0, 5.0), (2, 4.0)}; Query 1: {(1, 3.0), (3, 6.0)}.
/// let offsets = [0, 2, 4];
/// let nodes = [0, 2, 1, 3];
/// let prizes = [5.0, 4.0, 3.0, 6.0];
/// let batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes).unwrap();
/// assert_eq!(batch.num_queries(), 2);
///
/// let mut solver = BatchSolver::new(graph, 2).unwrap();
/// let solutions = solver
///     .prize_collecting_trees_sparse(batch, None, Pruning::Strong)
///     .unwrap();
/// assert_eq!(solutions.len(), 2);
/// assert_eq!(solutions[0].node_indices(), &[0, 1, 2]);
/// assert_eq!(solutions[1].node_indices(), &[1, 2, 3]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SparsePrizeBatch<'a> {
    inner: SparseBatch<'a, f64>,
}

impl<'a> SparsePrizeBatch<'a> {
    /// Validates and wraps a CSR-encoded sparse prize batch.
    pub fn new(
        offsets: &'a [usize],
        nodes: &'a [usize],
        prizes: &'a [f64],
    ) -> Result<Self, BatchError> {
        let inner = SparseBatch::new(offsets, nodes, prizes).map_err(|err| match err {
            SparseBatchError::LengthMismatch {
                num_indices,
                num_values,
            } => BatchError::SparseLengthMismatch {
                num_nodes: num_indices,
                num_prizes: num_values,
            },
            SparseBatchError::InvalidOffsets(msg) => BatchError::InvalidOffsets(msg),
        })?;
        Ok(Self { inner })
    }

    /// Returns the number of queries encoded in this batch (`offsets.len() - 1`).
    pub fn num_queries(&self) -> usize {
        self.inner.num_queries()
    }

    #[inline]
    pub(crate) fn query_slices(&self, q: usize) -> (&'a [usize], &'a [f64]) {
        self.inner.query_slices(q)
    }
}

/// Compact CSR-encoded batch of mandatory-terminal queries for [`BatchSolver::steiner_trees`].
///
/// Query `q` (for `0 <= q < num_queries()`) has terminal vertex IDs
/// `terminals[offsets[q]..offsets[q + 1]]`. Duplicate terminal IDs within a
/// query are deduplicated during solving (matching [`Solver::steiner_tree`]).
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{BatchSolver, Graph, TerminalBatch};
///
/// let graph = Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], vec![1.0, 2.0, 1.0]).unwrap());
/// // Query 0: terminals [0, 2]; Query 1: terminals [1, 3, 3] (duplicate deduplicated).
/// let offsets = [0, 2, 5];
/// let terminals = [0, 2, 1, 3, 3];
/// let batch = TerminalBatch::new(&offsets, &terminals).unwrap();
/// assert_eq!(batch.num_queries(), 2);
///
/// let mut solver = BatchSolver::new(graph, 2).unwrap();
/// let solutions = solver.steiner_trees(batch).unwrap();
/// assert_eq!(solutions[0].objective(), 3.0);
/// assert_eq!(solutions[1].objective(), 3.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TerminalBatch<'a> {
    offsets: &'a [usize],
    terminals: &'a [usize],
}

impl<'a> TerminalBatch<'a> {
    /// Validates and wraps a CSR-encoded terminal batch.
    pub fn new(offsets: &'a [usize], terminals: &'a [usize]) -> Result<Self, BatchError> {
        validate_csr_offsets(
            offsets,
            terminals.len(),
            "offsets.last() must equal terminals.len()",
        )
        .map_err(BatchError::InvalidOffsets)?;
        Ok(Self { offsets, terminals })
    }

    /// Returns the number of queries encoded in this batch (`offsets.len() - 1`).
    pub fn num_queries(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub(crate) fn query_terminals(&self, q: usize) -> &'a [usize] {
        &self.terminals[self.offsets[q]..self.offsets[q + 1]]
    }
}

/// Aggregated per-query statistics returned when full [`Solution`] forests are not needed.
///
/// All slices have length [`BatchSummary::len`] and align with the exact input
/// query order regardless of worker count.
#[derive(Debug, PartialEq)]
pub struct BatchSummary {
    objectives: Vec<f64>,
    node_counts: Vec<usize>,
    edge_counts: Vec<usize>,
    component_counts: Vec<usize>,
}

impl BatchSummary {
    /// Returns the number of summarized queries.
    pub fn len(&self) -> usize {
        self.objectives.len()
    }

    /// Returns `true` if the batch contained zero queries.
    pub fn is_empty(&self) -> bool {
        self.objectives.is_empty()
    }

    /// Returns the per-query objective values in input order.
    pub fn objectives(&self) -> &[f64] {
        &self.objectives
    }

    /// Returns the per-query selected vertex counts in input order.
    pub fn node_counts(&self) -> &[usize] {
        &self.node_counts
    }

    /// Returns the per-query selected edge counts in input order.
    pub fn edge_counts(&self) -> &[usize] {
        &self.edge_counts
    }

    /// Returns the per-query connected component counts in input order.
    pub fn component_counts(&self) -> &[usize] {
        &self.component_counts
    }
}

/// Dense row-major binary indicator masks and per-query objectives returned
/// directly from [`BatchSolver`] without allocating per-query [`Solution`]
/// objects.
///
/// - `node_mask()` has row-major shape `(len(), num_nodes())` with `1` for
///   selected vertices and `0` otherwise.
/// - `edge_mask()` has row-major shape `(len(), num_edges())` with `1` for
///   selected edges and `0` otherwise.
#[derive(Debug, PartialEq)]
pub struct BatchMasks {
    num_queries: usize,
    num_nodes: usize,
    num_edges: usize,
    node_mask: Vec<u8>,
    edge_mask: Vec<u8>,
    objectives: Vec<f64>,
    component_counts: Vec<usize>,
}

impl BatchMasks {
    /// Returns the number of solved queries.
    #[inline]
    pub fn len(&self) -> usize {
        self.num_queries
    }

    /// Returns `true` if the batch contained zero queries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_queries == 0
    }

    /// Returns the number of vertices per row (`graph.num_nodes()`).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the number of edges per row (`graph.num_edges()`).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.num_edges
    }

    /// Returns the flat row-major `(len(), num_nodes())` binary node indicator mask.
    #[inline]
    pub fn node_mask(&self) -> &[u8] {
        &self.node_mask
    }

    /// Returns the flat row-major `(len(), num_edges())` binary edge indicator mask.
    #[inline]
    pub fn edge_mask(&self) -> &[u8] {
        &self.edge_mask
    }

    /// Returns the per-query objective values in input order.
    #[inline]
    pub fn objectives(&self) -> &[f64] {
        &self.objectives
    }

    /// Returns the per-query connected component counts in input order.
    #[inline]
    pub fn component_counts(&self) -> &[usize] {
        &self.component_counts
    }

    /// Consumes `self` and returns owned `(node_mask, edge_mask, objectives, component_counts)`
    /// buffers for zero-copy transfer into external array containers.
    pub fn into_parts(self) -> (Vec<u8>, Vec<u8>, Vec<f64>, Vec<usize>) {
        (
            self.node_mask,
            self.edge_mask,
            self.objectives,
            self.component_counts,
        )
    }
}

/// Streaming per-vertex and per-edge selection counts aggregated directly across
/// a batch without materializing dense `(num_queries, num_nodes)` or
/// `(num_queries, num_edges)` binary masks.
///
/// - `node_counts()[v]` is the number of queries in the batch that selected vertex `v`.
/// - `edge_counts()[e]` is the number of queries in the batch that selected edge `e`.
/// - `objectives()` and `component_counts()` preserve exact input query order.
#[derive(Debug, PartialEq)]
pub struct BatchCounts {
    num_queries: usize,
    node_counts: Vec<u32>,
    edge_counts: Vec<u32>,
    objectives: Vec<f64>,
    component_counts: Vec<usize>,
}

impl BatchCounts {
    /// Returns the number of solved queries accumulated in these counts.
    #[inline]
    pub fn len(&self) -> usize {
        self.num_queries
    }

    /// Returns `true` if the batch contained zero queries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_queries == 0
    }

    /// Returns the number of vertices (`graph.num_nodes()`).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.node_counts.len()
    }

    /// Returns the number of edges (`graph.num_edges()`).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_counts.len()
    }

    /// Returns the per-vertex selection counts of length `num_nodes()`.
    #[inline]
    pub fn node_counts(&self) -> &[u32] {
        &self.node_counts
    }

    /// Returns the per-edge selection counts of length `num_edges()`.
    #[inline]
    pub fn edge_counts(&self) -> &[u32] {
        &self.edge_counts
    }

    /// Returns the per-query objective values in input order.
    #[inline]
    pub fn objectives(&self) -> &[f64] {
        &self.objectives
    }

    /// Returns the per-query connected component counts in input order.
    #[inline]
    pub fn component_counts(&self) -> &[usize] {
        &self.component_counts
    }

    /// Consumes `self` and returns owned `(node_counts, edge_counts, objectives, component_counts)`
    /// buffers for zero-copy transfer into external array containers.
    pub fn into_parts(self) -> (Vec<u32>, Vec<u32>, Vec<f64>, Vec<usize>) {
        (
            self.node_counts,
            self.edge_counts,
            self.objectives,
            self.component_counts,
        )
    }
}

/// Error returned when constructing a [`BatchSolver`] or validating/executing batch inputs.
///
/// When multiple queries fail during parallel execution, [`BatchSolver`] always
/// reports the failure with the smallest `query_index` deterministically across
/// all worker counts.
#[non_exhaustive]
#[derive(Debug)]
pub enum BatchError {
    /// Requested `0` worker workspaces in [`BatchSolver::new`].
    ZeroWorkers,
    /// Sparse batch `nodes` and `prizes` slices had different lengths.
    SparseLengthMismatch {
        /// Number of node indices provided.
        num_nodes: usize,
        /// Number of prize values provided.
        num_prizes: usize,
    },
    /// CSR `offsets` array failed structural validation (empty, nonzero start,
    /// non-monotonic, or tail length mismatch).
    InvalidOffsets(&'static str),
    /// Flat dense prize matrix length did not equal `num_queries * num_nodes`.
    DenseLengthMismatch {
        /// Length of the provided flat slice.
        received: usize,
        /// Number of vertices in the graph.
        num_nodes: usize,
    },
    /// Edge-cost override length did not match `num_edges` (for [`EdgeCosts::Shared`])
    /// or `num_queries * num_edges` (for [`EdgeCosts::PerQuery`]).
    EdgeCostLengthMismatch {
        /// Length of the provided edge-cost slice.
        received: usize,
        /// Expected edge-cost slice length.
        expected: usize,
    },
    /// A shared edge-cost override contained a negative, `NaN`, or infinite entry.
    InvalidSharedEdgeCost {
        /// Edge index carrying the invalid cost.
        edge_index: usize,
        /// Invalid edge cost value.
        cost: f64,
    },
    /// An individual query failed with a solver error.
    QueryFailed {
        /// Lowest failing query index (`0..num_queries`).
        query_index: usize,
        /// Underlying solver error for `query_index`.
        source: SolveError,
    },
    /// A worker thread panicked while executing a query.
    ///
    /// The panic is caught and the affected worker workspace is freshly
    /// recreated before returning this error so the [`BatchSolver`] remains
    /// safe to reuse.
    WorkerPanicked {
        /// Lowest panicking query index (`0..num_queries`).
        query_index: usize,
    },
}

impl fmt::Display for BatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroWorkers => write!(formatter, "workers must be at least 1"),
            Self::SparseLengthMismatch {
                num_nodes,
                num_prizes,
            } => write!(
                formatter,
                "sparse batch received {num_nodes} node indices and {num_prizes} prizes"
            ),
            Self::InvalidOffsets(msg) => write!(formatter, "invalid sparse batch offsets: {msg}"),
            Self::DenseLengthMismatch {
                received,
                num_nodes,
            } => write!(
                formatter,
                "dense prize matrix length ({received}) is not a multiple of num_nodes ({num_nodes})"
            ),
            Self::EdgeCostLengthMismatch { received, expected } => write!(
                formatter,
                "edge-cost override length ({received}) did not match expected length ({expected})"
            ),
            Self::InvalidSharedEdgeCost { edge_index, cost } => write!(
                formatter,
                "shared edge {edge_index} has cost {cost}, which must be finite and nonnegative"
            ),
            Self::QueryFailed {
                query_index,
                source,
            } => write!(formatter, "query {query_index} failed: {source}"),
            Self::WorkerPanicked { query_index } => {
                write!(
                    formatter,
                    "worker panicked while executing query {query_index}"
                )
            }
        }
    }
}

impl std::error::Error for BatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::QueryFailed { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Reusable multi-worker batch solver sharing one immutable [`Arc<Graph>`].
///
/// # Workspace retention & threading model
///
/// Owns exactly `workers` reusable [`Solver`] workspaces that are retained
/// across batch calls so scratch memory stays explicitly bounded and sparse
/// queries avoid repeated full-graph allocations. With `workers == 1`, batches
/// execute directly on the calling thread with zero threading overhead. With
/// `workers > 1` and more than one query, scoped worker threads are spawned per
/// batch call via `std::thread::scope`; if OS thread creation fails for some
/// workers, remaining chunks finish on the already-spawned workers and the
/// calling thread.
///
/// # Determinism & error semantics
///
/// - Returned [`Solution`] vectors and [`BatchSummary`] slices always preserve
///   exact input query order and produce bit-identical results across all
///   worker counts.
/// - If one or more queries fail, [`BatchError::QueryFailed`] (or
///   [`BatchError::WorkerPanicked`]) deterministically reports the lowest
///   failing `query_index`.
/// - Sparse prize queries reject duplicate vertex IDs within a query, while
///   [`TerminalBatch`] queries deduplicate duplicate terminal IDs.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{BatchSolver, Graph, Pruning};
///
/// let graph = Arc::new(Graph::new(3, vec![[0, 1], [1, 2]], vec![1.0, 2.0]).unwrap());
/// let mut batch_solver = BatchSolver::new(graph, 2).unwrap();
///
/// // Two dense queries (row-major 2 x 3 matrix).
/// let prizes = [
///     5.0, 0.0, 4.0,
///     0.0, 6.0, 0.0,
/// ];
/// let summary = batch_solver
///     .summarize_trees_dense(&prizes, 2, None, Pruning::Strong)
///     .unwrap();
/// assert_eq!(summary.len(), 2);
/// assert_eq!(summary.objectives(), &[3.0, 0.0]);
/// assert_eq!(summary.node_counts(), &[3, 1]);
/// ```
#[derive(Debug)]
pub struct BatchSolver {
    graph: Arc<Graph>,
    executor: BatchExecutor<Solver>,
}

trait BatchOutput: Sized {
    type Item: Send;

    fn project(graph: &Arc<Graph>, raw: RawSelection<'_>) -> Self::Item;
    fn collect(items: Vec<Self::Item>) -> Self;
}

impl BatchOutput for Vec<Solution> {
    type Item = Solution;

    #[inline]
    fn project(graph: &Arc<Graph>, raw: RawSelection<'_>) -> Self::Item {
        let forest =
            Forest::new_unchecked(Arc::clone(graph), raw.nodes.to_vec(), raw.edges.to_vec());
        Solution::from_parts(forest, raw.objective)
    }

    #[inline]
    fn collect(items: Vec<Self::Item>) -> Self {
        items
    }
}

impl BatchOutput for BatchSummary {
    type Item = (f64, usize, usize, usize);

    #[inline]
    fn project(_graph: &Arc<Graph>, raw: RawSelection<'_>) -> Self::Item {
        (
            raw.objective,
            raw.nodes.len(),
            raw.edges.len(),
            raw.num_components,
        )
    }

    #[inline]
    fn collect(items: Vec<Self::Item>) -> Self {
        rows_to_summary(items)
    }
}

impl BatchSolver {
    /// Creates a batch solver with `workers` reusable per-worker workspaces.
    pub fn new(graph: Arc<Graph>, workers: usize) -> Result<Self, BatchError> {
        let graph_for_ws = Arc::clone(&graph);
        let executor = BatchExecutor::new(workers, move || Solver::new(Arc::clone(&graph_for_ws)))
            .ok_or(BatchError::ZeroWorkers)?;
        Ok(Self { graph, executor })
    }

    /// Returns a reference to the shared [`Graph`].
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns a reference to the shared [`Arc<Graph>`].
    pub fn graph_arc(&self) -> &Arc<Graph> {
        &self.graph
    }

    /// Returns the number of retained per-worker [`Solver`] workspaces.
    pub fn workers(&self) -> usize {
        self.executor.workers()
    }

    /// Solves a sparse batch of prize-collecting Steiner tree problems, returning full solutions.
    pub fn prize_collecting_trees_sparse(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Vec<Solution>, BatchError> {
        self.prize_collecting_trees_sparse_with_edge_costs(
            batch,
            EdgeCosts::Default,
            required_node,
            pruning,
        )
    }

    /// Solves a sparse batch of prize-collecting Steiner tree problems with
    /// optional shared or per-query edge-cost overrides.
    pub fn prize_collecting_trees_sparse_with_edge_costs(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Vec<Solution>, BatchError> {
        self.exec_trees_sparse(batch, edge_costs, required_node, pruning)
    }

    /// Solves a sparse batch of prize-collecting Steiner tree problems, returning compact summaries.
    pub fn summarize_trees_sparse(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<BatchSummary, BatchError> {
        self.summarize_trees_sparse_with_edge_costs(
            batch,
            EdgeCosts::Default,
            required_node,
            pruning,
        )
    }

    /// Summarizes a sparse batch of prize-collecting Steiner tree problems with
    /// optional shared or per-query edge-cost overrides.
    pub fn summarize_trees_sparse_with_edge_costs(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<BatchSummary, BatchError> {
        self.exec_trees_sparse(batch, edge_costs, required_node, pruning)
    }

    /// Solves a sparse batch of prize-collecting Steiner tree problems, writing
    /// binary indicator masks directly into contiguous dense buffers.
    pub fn prize_collecting_trees_sparse_masks(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<BatchMasks, BatchError> {
        self.exec_pcst_sparse_masks(
            batch,
            edge_costs,
            Constraint::Tree { required_node },
            pruning,
        )
    }

    /// Solves a sparse batch of prize-collecting Steiner tree problems,
    /// streaming per-vertex and per-edge selection counts directly into
    /// `O(num_nodes + num_edges)` accumulators.
    pub fn prize_collecting_trees_sparse_counts(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<BatchCounts, BatchError> {
        self.exec_pcst_sparse_counts(
            batch,
            edge_costs,
            Constraint::Tree { required_node },
            pruning,
        )
    }

    /// Solves a dense `(num_queries, num_nodes)` row-major prize matrix of tree problems.
    pub fn prize_collecting_trees_dense(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Vec<Solution>, BatchError> {
        self.prize_collecting_trees_dense_with_edge_costs(
            prizes_flat,
            num_queries,
            EdgeCosts::Default,
            required_node,
            pruning,
        )
    }

    /// Solves a dense `(num_queries, num_nodes)` row-major prize matrix of tree
    /// problems with optional shared or per-query edge-cost overrides.
    pub fn prize_collecting_trees_dense_with_edge_costs(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Vec<Solution>, BatchError> {
        self.exec_trees_dense(prizes_flat, num_queries, edge_costs, required_node, pruning)
    }

    /// Summarizes a dense `(num_queries, num_nodes)` row-major prize matrix of tree problems.
    pub fn summarize_trees_dense(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<BatchSummary, BatchError> {
        self.summarize_trees_dense_with_edge_costs(
            prizes_flat,
            num_queries,
            EdgeCosts::Default,
            required_node,
            pruning,
        )
    }

    /// Summarizes a dense `(num_queries, num_nodes)` row-major prize matrix of tree
    /// problems with optional shared or per-query edge-cost overrides.
    pub fn summarize_trees_dense_with_edge_costs(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<BatchSummary, BatchError> {
        self.exec_trees_dense(prizes_flat, num_queries, edge_costs, required_node, pruning)
    }

    /// Solves a dense `(num_queries, num_nodes)` prize matrix of tree problems,
    /// writing binary indicator masks directly into contiguous dense buffers.
    pub fn prize_collecting_trees_dense_masks(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<BatchMasks, BatchError> {
        self.exec_pcst_dense_masks(
            prizes_flat,
            num_queries,
            edge_costs,
            Constraint::Tree { required_node },
            pruning,
        )
    }

    /// Solves a dense `(num_queries, num_nodes)` prize matrix of tree problems,
    /// streaming per-vertex and per-edge selection counts directly into
    /// `O(num_nodes + num_edges)` accumulators.
    pub fn prize_collecting_trees_dense_counts(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<BatchCounts, BatchError> {
        self.exec_pcst_dense_counts(
            prizes_flat,
            num_queries,
            edge_costs,
            Constraint::Tree { required_node },
            pruning,
        )
    }

    /// Solves a sparse batch of prize-collecting Steiner forest problems, returning full solutions.
    pub fn prize_collecting_forests_sparse(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Vec<Solution>, BatchError> {
        self.prize_collecting_forests_sparse_with_edge_costs(
            batch,
            EdgeCosts::Default,
            num_trees,
            pruning,
        )
    }

    /// Solves a sparse batch of prize-collecting Steiner forest problems with
    /// optional shared or per-query edge-cost overrides.
    pub fn prize_collecting_forests_sparse_with_edge_costs(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Vec<Solution>, BatchError> {
        self.exec_forests_sparse(batch, edge_costs, num_trees, pruning)
    }

    /// Solves a sparse batch of prize-collecting Steiner forest problems, returning compact summaries.
    pub fn summarize_forests_sparse(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<BatchSummary, BatchError> {
        self.summarize_forests_sparse_with_edge_costs(batch, EdgeCosts::Default, num_trees, pruning)
    }

    /// Summarizes a sparse batch of prize-collecting Steiner forest problems with
    /// optional shared or per-query edge-cost overrides.
    pub fn summarize_forests_sparse_with_edge_costs(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<BatchSummary, BatchError> {
        self.exec_forests_sparse(batch, edge_costs, num_trees, pruning)
    }

    /// Solves a sparse batch of prize-collecting Steiner forest problems, writing
    /// binary indicator masks directly into contiguous dense buffers.
    pub fn prize_collecting_forests_sparse_masks(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<BatchMasks, BatchError> {
        self.exec_pcst_sparse_masks(batch, edge_costs, Constraint::Forest { num_trees }, pruning)
    }

    /// Solves a sparse batch of prize-collecting Steiner forest problems,
    /// streaming per-vertex and per-edge selection counts directly into
    /// `O(num_nodes + num_edges)` accumulators.
    pub fn prize_collecting_forests_sparse_counts(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<BatchCounts, BatchError> {
        self.exec_pcst_sparse_counts(batch, edge_costs, Constraint::Forest { num_trees }, pruning)
    }

    /// Solves a dense `(num_queries, num_nodes)` row-major prize matrix of forest problems.
    pub fn prize_collecting_forests_dense(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Vec<Solution>, BatchError> {
        self.prize_collecting_forests_dense_with_edge_costs(
            prizes_flat,
            num_queries,
            EdgeCosts::Default,
            num_trees,
            pruning,
        )
    }

    /// Solves a dense `(num_queries, num_nodes)` row-major prize matrix of forest
    /// problems with optional shared or per-query edge-cost overrides.
    pub fn prize_collecting_forests_dense_with_edge_costs(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Vec<Solution>, BatchError> {
        self.exec_forests_dense(prizes_flat, num_queries, edge_costs, num_trees, pruning)
    }

    /// Summarizes a dense `(num_queries, num_nodes)` row-major prize matrix of forest problems.
    pub fn summarize_forests_dense(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<BatchSummary, BatchError> {
        self.summarize_forests_dense_with_edge_costs(
            prizes_flat,
            num_queries,
            EdgeCosts::Default,
            num_trees,
            pruning,
        )
    }

    /// Summarizes a dense `(num_queries, num_nodes)` row-major prize matrix of forest
    /// problems with optional shared or per-query edge-cost overrides.
    pub fn summarize_forests_dense_with_edge_costs(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<BatchSummary, BatchError> {
        self.exec_forests_dense(prizes_flat, num_queries, edge_costs, num_trees, pruning)
    }

    /// Solves a dense `(num_queries, num_nodes)` prize matrix of forest problems,
    /// writing binary indicator masks directly into contiguous dense buffers.
    pub fn prize_collecting_forests_dense_masks(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<BatchMasks, BatchError> {
        self.exec_pcst_dense_masks(
            prizes_flat,
            num_queries,
            edge_costs,
            Constraint::Forest { num_trees },
            pruning,
        )
    }

    /// Solves a dense `(num_queries, num_nodes)` prize matrix of forest problems,
    /// streaming per-vertex and per-edge selection counts directly into
    /// `O(num_nodes + num_edges)` accumulators.
    pub fn prize_collecting_forests_dense_counts(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<BatchCounts, BatchError> {
        self.exec_pcst_dense_counts(
            prizes_flat,
            num_queries,
            edge_costs,
            Constraint::Forest { num_trees },
            pruning,
        )
    }

    /// Solves a batch of mandatory-terminal Steiner tree problems via Mehlhorn's algorithm.
    pub fn steiner_trees(&mut self, batch: TerminalBatch<'_>) -> Result<Vec<Solution>, BatchError> {
        self.steiner_trees_with_edge_costs(batch, EdgeCosts::Default)
    }

    /// Solves a batch of mandatory-terminal Steiner tree problems with optional
    /// shared or per-query edge-cost overrides.
    pub fn steiner_trees_with_edge_costs(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
    ) -> Result<Vec<Solution>, BatchError> {
        self.exec_steiner_trees(batch, edge_costs)
    }

    /// Solves a batch of mandatory-terminal Steiner tree problems, returning compact summaries.
    pub fn summarize_steiner_trees(
        &mut self,
        batch: TerminalBatch<'_>,
    ) -> Result<BatchSummary, BatchError> {
        self.summarize_steiner_trees_with_edge_costs(batch, EdgeCosts::Default)
    }

    /// Summarizes a batch of mandatory-terminal Steiner tree problems with optional
    /// shared or per-query edge-cost overrides.
    pub fn summarize_steiner_trees_with_edge_costs(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
    ) -> Result<BatchSummary, BatchError> {
        self.exec_steiner_trees(batch, edge_costs)
    }

    /// Solves a batch of mandatory-terminal Steiner tree problems, writing
    /// binary indicator masks directly into contiguous dense buffers.
    pub fn steiner_trees_masks(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
    ) -> Result<BatchMasks, BatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        if self.executor.workers() > 1 && num_queries > 1 {
            let _ = self.graph.incident_parts();
        }
        let (mut node_mask, mut edge_mask) = alloc_mask_buffers(num_queries, num_nodes, num_edges);
        let mut scalars = vec![(0.0_f64, 0usize); num_queries];

        self.executor
            .run_into_masks(
                num_queries,
                &mut node_mask,
                num_nodes,
                &mut edge_mask,
                num_edges,
                &mut scalars,
                |solver, q, n_row, e_row, scalar| {
                    let raw = solver
                        .steiner_tree_to_scratch(
                            batch.query_terminals(q),
                            resolved_costs.for_query(q),
                        )
                        .map_err(SolveError::from)?;
                    for &v in raw.nodes {
                        n_row[v] = 1;
                    }
                    for &e in raw.edges {
                        e_row[e] = 1;
                    }
                    *scalar = (raw.objective, raw.num_components);
                    Ok(())
                },
            )
            .map_err(map_batch_run_err)?;

        let (objectives, component_counts) = split_mask_scalars(scalars);
        Ok(BatchMasks {
            num_queries,
            num_nodes,
            num_edges,
            node_mask,
            edge_mask,
            objectives,
            component_counts,
        })
    }

    /// Solves a batch of mandatory-terminal Steiner tree problems, streaming
    /// per-vertex and per-edge selection counts directly into
    /// `O(num_nodes + num_edges)` accumulators.
    pub fn steiner_trees_counts(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
    ) -> Result<BatchCounts, BatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if self.executor.workers() > 1 && num_queries > 1 {
            let _ = self.graph.incident_parts();
        }
        self.run_counts(num_queries, |solver, q, acc| {
            let raw = solver
                .steiner_tree_to_scratch(batch.query_terminals(q), resolved_costs.for_query(q))
                .map_err(SolveError::from)?;
            record_raw_counts(acc, q, raw);
            Ok(())
        })
    }

    fn resolve_batch_edge_costs<'a>(
        &self,
        edge_costs: EdgeCosts<'a>,
        num_queries: usize,
    ) -> Result<ResolvedBatchEdgeCosts<'a>, BatchError> {
        let num_edges = self.graph.num_edges();
        match edge_costs {
            EdgeCosts::Default => Ok(ResolvedBatchEdgeCosts::Default),
            EdgeCosts::Shared(slice) => match validate_shared_edge_costs(slice, num_edges) {
                Ok(None) => Ok(ResolvedBatchEdgeCosts::SharedBorrowed(slice)),
                Ok(Some(canonical)) => Ok(ResolvedBatchEdgeCosts::SharedOwned(canonical)),
                Err(EdgeCostError::LengthMismatch {
                    num_edges: expected,
                    num_costs: received,
                }) => Err(BatchError::EdgeCostLengthMismatch { received, expected }),
                Err(EdgeCostError::InvalidCost { edge_index, cost }) => {
                    Err(BatchError::InvalidSharedEdgeCost { edge_index, cost })
                }
            },
            EdgeCosts::PerQuery(flat) => {
                let expected = num_queries.checked_mul(num_edges).ok_or(
                    BatchError::EdgeCostLengthMismatch {
                        received: flat.len(),
                        expected: usize::MAX,
                    },
                )?;
                if flat.len() != expected {
                    return Err(BatchError::EdgeCostLengthMismatch {
                        received: flat.len(),
                        expected,
                    });
                }
                Ok(ResolvedBatchEdgeCosts::PerQuery { flat, num_edges })
            }
        }
    }

    fn exec_pcst_sparse_masks(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<BatchMasks, BatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        self.prepare_parallel_csr(num_queries, true);

        let (mut node_mask, mut edge_mask) = alloc_mask_buffers(num_queries, num_nodes, num_edges);
        let mut scalars = vec![(0.0_f64, 0usize); num_queries];

        self.executor
            .run_into_masks(
                num_queries,
                &mut node_mask,
                num_nodes,
                &mut edge_mask,
                num_edges,
                &mut scalars,
                |solver, q, n_row, e_row, scalar| {
                    let (nodes, prizes) = batch.query_slices(q);
                    let raw = solver.prize_collecting_sparse_slices_to_scratch(
                        resolved_costs.for_query(q),
                        nodes,
                        prizes,
                        constraint,
                        pruning.into(),
                    )?;
                    for &v in raw.nodes {
                        n_row[v] = 1;
                    }
                    for &e in raw.edges {
                        e_row[e] = 1;
                    }
                    *scalar = (raw.objective, raw.num_components);
                    Ok(())
                },
            )
            .map_err(map_batch_run_err)?;

        let (objectives, component_counts) = split_mask_scalars(scalars);
        Ok(BatchMasks {
            num_queries,
            num_nodes,
            num_edges,
            node_mask,
            edge_mask,
            objectives,
            component_counts,
        })
    }

    fn exec_pcst_dense_masks(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<BatchMasks, BatchError> {
        let num_nodes = self.validate_dense_matrix(prizes_flat, num_queries)?;
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let num_edges = self.graph.num_edges();
        self.prepare_parallel_csr(num_queries, false);

        let (mut node_mask, mut edge_mask) = alloc_mask_buffers(num_queries, num_nodes, num_edges);
        let mut scalars = vec![(0.0_f64, 0usize); num_queries];

        self.executor
            .run_into_masks(
                num_queries,
                &mut node_mask,
                num_nodes,
                &mut edge_mask,
                num_edges,
                &mut scalars,
                |solver, q, n_row, e_row, scalar| {
                    let row = &prizes_flat[q * num_nodes..(q + 1) * num_nodes];
                    let raw = solver.prize_collecting_dense_to_scratch(
                        resolved_costs.for_query(q),
                        row,
                        constraint,
                        pruning.into(),
                    )?;
                    for &v in raw.nodes {
                        n_row[v] = 1;
                    }
                    for &e in raw.edges {
                        e_row[e] = 1;
                    }
                    *scalar = (raw.objective, raw.num_components);
                    Ok(())
                },
            )
            .map_err(map_batch_run_err)?;

        let (objectives, component_counts) = split_mask_scalars(scalars);
        Ok(BatchMasks {
            num_queries,
            num_nodes,
            num_edges,
            node_mask,
            edge_mask,
            objectives,
            component_counts,
        })
    }

    fn exec_pcst_sparse_counts(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<BatchCounts, BatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        self.prepare_parallel_csr(num_queries, true);
        self.run_counts(num_queries, |solver, q, acc| {
            let (nodes, prizes) = batch.query_slices(q);
            let raw = solver.prize_collecting_sparse_slices_to_scratch(
                resolved_costs.for_query(q),
                nodes,
                prizes,
                constraint,
                pruning.into(),
            )?;
            record_raw_counts(acc, q, raw);
            Ok(())
        })
    }

    fn exec_pcst_dense_counts(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        constraint: Constraint,
        pruning: Pruning,
    ) -> Result<BatchCounts, BatchError> {
        let num_nodes = self.validate_dense_matrix(prizes_flat, num_queries)?;
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        self.prepare_parallel_csr(num_queries, false);
        self.run_counts(num_queries, |solver, q, acc| {
            let row = &prizes_flat[q * num_nodes..(q + 1) * num_nodes];
            let raw = solver.prize_collecting_dense_to_scratch(
                resolved_costs.for_query(q),
                row,
                constraint,
                pruning.into(),
            )?;
            record_raw_counts(acc, q, raw);
            Ok(())
        })
    }

    fn run_counts<F>(&mut self, num_queries: usize, step: F) -> Result<BatchCounts, BatchError>
    where
        F: Fn(&mut Solver, usize, &mut CountAccumulator) -> Result<(), SolveError> + Sync,
    {
        assert!(
            num_queries <= u32::MAX as usize,
            "batch query count ({num_queries}) exceeds u32::MAX"
        );
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        let acc = self
            .executor
            .run_reduce(
                num_queries,
                || CountAccumulator {
                    node_counts: vec![0u32; num_nodes],
                    edge_counts: vec![0u32; num_edges],
                    scalars: Vec::new(),
                },
                step,
                |total, local| {
                    for (dst, &src) in total.node_counts.iter_mut().zip(&local.node_counts) {
                        *dst += src;
                    }
                    for (dst, &src) in total.edge_counts.iter_mut().zip(&local.edge_counts) {
                        *dst += src;
                    }
                    total.scalars.extend(local.scalars);
                },
            )
            .map_err(map_batch_run_err)?;
        Ok(finalize_batch_counts(num_queries, acc))
    }

    fn exec_trees_sparse<O: BatchOutput>(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<O, BatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let graph = Arc::clone(&self.graph);
        self.prepare_parallel_csr(num_queries, true);
        self.run_projected::<O, _>(num_queries, |solver, q| {
            let (nodes, prizes) = batch.query_slices(q);
            let raw = solver.prize_collecting_sparse_slices_to_scratch(
                resolved_costs.for_query(q),
                nodes,
                prizes,
                Constraint::Tree { required_node },
                pruning.into(),
            )?;
            Ok(O::project(&graph, raw))
        })
    }

    fn exec_trees_dense<O: BatchOutput>(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<O, BatchError> {
        let num_nodes = self.validate_dense_matrix(prizes_flat, num_queries)?;
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let graph = Arc::clone(&self.graph);
        self.prepare_parallel_csr(num_queries, false);
        self.run_projected::<O, _>(num_queries, |solver, q| {
            let row = &prizes_flat[q * num_nodes..(q + 1) * num_nodes];
            let raw = solver.prize_collecting_dense_to_scratch(
                resolved_costs.for_query(q),
                row,
                Constraint::Tree { required_node },
                pruning.into(),
            )?;
            Ok(O::project(&graph, raw))
        })
    }

    fn exec_forests_sparse<O: BatchOutput>(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<O, BatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let graph = Arc::clone(&self.graph);
        self.prepare_parallel_csr(num_queries, true);
        self.run_projected::<O, _>(num_queries, |solver, q| {
            let (nodes, prizes) = batch.query_slices(q);
            let raw = solver.prize_collecting_sparse_slices_to_scratch(
                resolved_costs.for_query(q),
                nodes,
                prizes,
                Constraint::Forest { num_trees },
                pruning.into(),
            )?;
            Ok(O::project(&graph, raw))
        })
    }

    fn exec_forests_dense<O: BatchOutput>(
        &mut self,
        prizes_flat: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<O, BatchError> {
        let num_nodes = self.validate_dense_matrix(prizes_flat, num_queries)?;
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let graph = Arc::clone(&self.graph);
        self.prepare_parallel_csr(num_queries, false);
        self.run_projected::<O, _>(num_queries, |solver, q| {
            let row = &prizes_flat[q * num_nodes..(q + 1) * num_nodes];
            let raw = solver.prize_collecting_dense_to_scratch(
                resolved_costs.for_query(q),
                row,
                Constraint::Forest { num_trees },
                pruning.into(),
            )?;
            Ok(O::project(&graph, raw))
        })
    }

    fn exec_steiner_trees<O: BatchOutput>(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
    ) -> Result<O, BatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let graph = Arc::clone(&self.graph);
        if self.executor.workers() > 1 && num_queries > 1 {
            let _ = self.graph.incident_parts();
        }
        self.run_projected::<O, _>(num_queries, |solver, q| {
            let raw = solver
                .steiner_tree_to_scratch(batch.query_terminals(q), resolved_costs.for_query(q))
                .map_err(SolveError::from)?;
            Ok(O::project(&graph, raw))
        })
    }

    fn validate_dense_matrix(
        &self,
        prizes_flat: &[f64],
        num_queries: usize,
    ) -> Result<usize, BatchError> {
        let num_nodes = self.graph.num_nodes();
        let expected_len =
            num_queries
                .checked_mul(num_nodes)
                .ok_or(BatchError::DenseLengthMismatch {
                    received: prizes_flat.len(),
                    num_nodes,
                })?;
        if prizes_flat.len() != expected_len {
            return Err(BatchError::DenseLengthMismatch {
                received: prizes_flat.len(),
                num_nodes,
            });
        }
        Ok(num_nodes)
    }

    /// Pre-warm the shared CSR index once before spawning parallel workers on
    /// sparse batches so workers don't contend on `OnceLock` initialization.
    fn prepare_parallel_csr(&self, num_queries: usize, is_sparse_batch: bool) {
        if is_sparse_batch
            && self.executor.workers() > 1
            && num_queries > 1
            && lazy_csr_eligible(self.graph.num_nodes(), self.graph.num_edges())
        {
            let _ = self.graph.incident_parts();
        }
    }

    fn run_projected<O, F>(&mut self, num_queries: usize, f: F) -> Result<O, BatchError>
    where
        O: BatchOutput,
        F: Fn(&mut Solver, usize) -> Result<O::Item, SolveError> + Sync,
    {
        let items = self
            .executor
            .run(num_queries, f)
            .map_err(map_batch_run_err)?;
        Ok(O::collect(items))
    }
}

struct CountAccumulator {
    node_counts: Vec<u32>,
    edge_counts: Vec<u32>,
    scalars: Vec<(usize, f64, usize)>,
}

#[inline]
fn record_raw_counts(acc: &mut CountAccumulator, q: usize, raw: RawSelection<'_>) {
    for &v in raw.nodes {
        acc.node_counts[v] += 1;
    }
    for &e in raw.edges {
        acc.edge_counts[e] += 1;
    }
    acc.scalars.push((q, raw.objective, raw.num_components));
}

fn finalize_batch_counts(num_queries: usize, acc: CountAccumulator) -> BatchCounts {
    let mut objectives = vec![0.0_f64; num_queries];
    let mut component_counts = vec![0usize; num_queries];
    for (q, obj, cc) in acc.scalars {
        objectives[q] = obj;
        component_counts[q] = cc;
    }
    BatchCounts {
        num_queries,
        node_counts: acc.node_counts,
        edge_counts: acc.edge_counts,
        objectives,
        component_counts,
    }
}

fn alloc_mask_buffers(
    num_queries: usize,
    num_nodes: usize,
    num_edges: usize,
) -> (Vec<u8>, Vec<u8>) {
    let node_len = num_queries
        .checked_mul(num_nodes)
        .expect("batch node mask size exceeds usize::MAX");
    let edge_len = num_queries
        .checked_mul(num_edges)
        .expect("batch edge mask size exceeds usize::MAX");
    (vec![0u8; node_len], vec![0u8; edge_len])
}

fn map_batch_run_err(err: BatchRunError<SolveError>) -> BatchError {
    match err {
        BatchRunError::Query {
            query_index,
            source,
        } => BatchError::QueryFailed {
            query_index,
            source,
        },
        BatchRunError::WorkerPanicked { query_index } => BatchError::WorkerPanicked { query_index },
    }
}

enum ResolvedBatchEdgeCosts<'a> {
    Default,
    SharedBorrowed(&'a [f64]),
    SharedOwned(Vec<f64>),
    PerQuery { flat: &'a [f64], num_edges: usize },
}

impl ResolvedBatchEdgeCosts<'_> {
    #[inline]
    fn for_query(&self, q: usize) -> CostSlice<'_> {
        match self {
            Self::Default => CostSlice::Default,
            Self::SharedBorrowed(s) => CostSlice::Validated(s),
            Self::SharedOwned(v) => CostSlice::Validated(v.as_slice()),
            Self::PerQuery { flat, num_edges } => {
                CostSlice::Unvalidated(&flat[q * *num_edges..(q + 1) * *num_edges])
            }
        }
    }
}

fn split_mask_scalars(scalars: Vec<(f64, usize)>) -> (Vec<f64>, Vec<usize>) {
    let mut objectives = Vec::with_capacity(scalars.len());
    let mut component_counts = Vec::with_capacity(scalars.len());
    for (obj, cc) in scalars {
        objectives.push(obj);
        component_counts.push(cc);
    }
    (objectives, component_counts)
}

fn rows_to_summary(rows: Vec<(f64, usize, usize, usize)>) -> BatchSummary {
    let len = rows.len();
    let mut objectives = Vec::with_capacity(len);
    let mut node_counts = Vec::with_capacity(len);
    let mut edge_counts = Vec::with_capacity(len);
    let mut component_counts = Vec::with_capacity(len);
    for (obj, nc, ec, cc) in rows {
        objectives.push(obj);
        node_counts.push(nc);
        edge_counts.push(ec);
        component_counts.push(cc);
    }
    BatchSummary {
        objectives,
        node_counts,
        edge_counts,
        component_counts,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{BatchError, BatchSolver, SparsePrizeBatch, TerminalBatch};
    use crate::{Graph, Pruning, Solver};

    fn make_test_graph() -> Arc<Graph> {
        let n = 80;
        let mut edges = Vec::with_capacity(200);
        let mut costs = Vec::with_capacity(200);
        for i in 0..n {
            edges.push([i, (i + 1) % n]);
            costs.push(0.75 + (i as f64) * 0.013);
            edges.push([i, (i * 7 + 3) % n]);
            costs.push(1.5 + ((i * 5) % 17) as f64 * 0.21);
        }
        Arc::new(Graph::new(n, edges, costs).unwrap())
    }

    #[test]
    fn batch_solver_matches_single_solver_identically_across_worker_counts() {
        let graph = make_test_graph();
        let n = graph.num_nodes();
        let q_count = 48;

        let mut offsets = Vec::with_capacity(q_count + 1);
        offsets.push(0);
        let mut nodes = Vec::new();
        let mut prizes = Vec::new();
        let mut dense_flat = vec![0.0_f64; q_count * n];

        for q in 0..q_count {
            // Mix empty (q % 8 == 0), tiny sparse, medium sparse, and denser queries.
            let k = match q % 8 {
                0 => 0,
                1 | 2 => 3,
                3 | 4 => 8,
                5 | 6 => 16,
                _ => 30,
            };
            for j in 0..k {
                let u = (q * 11 + j * 17) % n;
                // Keep unique node indices per query.
                let row_start = *offsets.last().unwrap();
                if !nodes[row_start..].contains(&u) {
                    let val = 2.0 + ((q + j * 3) % 25) as f64 * 0.73;
                    nodes.push(u);
                    prizes.push(val);
                    dense_flat[q * n + u] = val;
                }
            }
            offsets.push(nodes.len());
        }

        let sparse_batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes).unwrap();
        assert_eq!(sparse_batch.num_queries(), q_count);

        let mut single = Solver::new(Arc::clone(&graph));
        let mut b1 = BatchSolver::new(Arc::clone(&graph), 1).unwrap();
        let mut b4 = BatchSolver::new(Arc::clone(&graph), 4).unwrap();
        let mut b8 = BatchSolver::new(Arc::clone(&graph), 8).unwrap();

        for pruning in [Pruning::Strong, Pruning::Gw] {
            for req in [None, Some(0)] {
                let expected: Vec<_> = (0..q_count)
                    .map(|q| {
                        single
                            .prize_collecting_tree(&dense_flat[q * n..(q + 1) * n], req, pruning)
                            .unwrap()
                    })
                    .collect();

                for batch_solver in [&mut b1, &mut b4, &mut b8] {
                    let sols_sp = batch_solver
                        .prize_collecting_trees_sparse(sparse_batch, req, pruning)
                        .unwrap();
                    let sols_dn = batch_solver
                        .prize_collecting_trees_dense(&dense_flat, q_count, req, pruning)
                        .unwrap();
                    let sum_sp = batch_solver
                        .summarize_trees_sparse(sparse_batch, req, pruning)
                        .unwrap();
                    let sum_dn = batch_solver
                        .summarize_trees_dense(&dense_flat, q_count, req, pruning)
                        .unwrap();

                    assert_eq!(sols_sp.len(), q_count);
                    assert_eq!(sols_dn.len(), q_count);
                    assert_eq!(sum_sp, sum_dn);

                    for q in 0..q_count {
                        assert_eq!(sols_sp[q].node_indices(), expected[q].node_indices());
                        assert_eq!(sols_sp[q].edge_indices(), expected[q].edge_indices());
                        assert_eq!(
                            sols_sp[q].objective().to_bits(),
                            expected[q].objective().to_bits()
                        );
                        assert_eq!(sols_dn[q].node_indices(), expected[q].node_indices());
                        assert_eq!(sols_dn[q].edge_indices(), expected[q].edge_indices());
                        assert_eq!(
                            sols_dn[q].objective().to_bits(),
                            expected[q].objective().to_bits()
                        );
                        assert_eq!(
                            sum_sp.objectives()[q].to_bits(),
                            expected[q].objective().to_bits()
                        );
                        assert_eq!(sum_sp.node_counts()[q], expected[q].node_indices().len());
                        assert_eq!(sum_sp.edge_counts()[q], expected[q].edge_indices().len());
                        assert_eq!(sum_sp.component_counts()[q], expected[q].num_components());
                    }
                }
            }

            // Forest batch check across workers = 1 vs 4.
            let f1 = b1
                .prize_collecting_forests_sparse(sparse_batch, 3, pruning)
                .unwrap();
            let f4 = b4
                .prize_collecting_forests_sparse(sparse_batch, 3, pruning)
                .unwrap();
            let fs4 = b4
                .summarize_forests_dense(&dense_flat, q_count, 3, pruning)
                .unwrap();
            for q in 0..q_count {
                assert_eq!(f4[q].node_indices(), f1[q].node_indices());
                assert_eq!(f4[q].edge_indices(), f1[q].edge_indices());
                assert_eq!(f4[q].objective().to_bits(), f1[q].objective().to_bits());
                assert_eq!(fs4.objectives()[q].to_bits(), f1[q].objective().to_bits());
                assert_eq!(fs4.component_counts()[q], 3);
            }
        }
    }

    #[test]
    fn batch_solver_validates_inputs_reports_lowest_error_and_recovers() {
        let graph = make_test_graph();
        assert!(matches!(
            BatchSolver::new(Arc::clone(&graph), 0),
            Err(BatchError::ZeroWorkers)
        ));
        assert!(matches!(
            SparsePrizeBatch::new(&[], &[], &[]),
            Err(BatchError::InvalidOffsets(_))
        ));
        assert!(matches!(
            SparsePrizeBatch::new(&[1], &[], &[]),
            Err(BatchError::InvalidOffsets(_))
        ));
        assert!(matches!(
            SparsePrizeBatch::new(&[0, 2, 1], &[0, 1], &[1.0, 1.0]),
            Err(BatchError::InvalidOffsets(_))
        ));
        assert!(matches!(
            SparsePrizeBatch::new(&[0, 1], &[0], &[1.0, 2.0]),
            Err(BatchError::SparseLengthMismatch { .. })
        ));
        assert!(matches!(
            TerminalBatch::new(&[], &[]),
            Err(BatchError::InvalidOffsets(_))
        ));
        assert!(matches!(
            TerminalBatch::new(&[1], &[]),
            Err(BatchError::InvalidOffsets(_))
        ));
        assert!(matches!(
            TerminalBatch::new(&[0, 2, 1], &[0, 1]),
            Err(BatchError::InvalidOffsets(_))
        ));
        assert!(matches!(
            TerminalBatch::new(&[0, 2], &[0]),
            Err(BatchError::InvalidOffsets(_))
        ));

        let mut solver = BatchSolver::new(Arc::clone(&graph), 4).unwrap();

        // Empty batch succeeds cleanly.
        let empty = SparsePrizeBatch::new(&[0], &[], &[]).unwrap();
        assert!(
            solver
                .prize_collecting_trees_sparse(empty, None, Pruning::Strong)
                .unwrap()
                .is_empty()
        );
        assert!(
            solver
                .summarize_trees_sparse(empty, None, Pruning::Strong)
                .unwrap()
                .is_empty()
        );

        // Failing query 3 (out-of-range node) and query 7 (negative prize):
        // parallel execution must report a QueryFailed error and recover cleanly afterwards.
        let mut offsets = vec![0];
        let mut nodes = Vec::new();
        let mut prizes = Vec::new();
        for q in 0..10 {
            if q == 3 {
                nodes.push(999);
                prizes.push(5.0);
            } else if q == 7 {
                nodes.push(1);
                prizes.push(-2.0);
            } else {
                nodes.push(q);
                prizes.push(4.0);
            }
            offsets.push(nodes.len());
        }
        let bad_batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes).unwrap();
        let err = solver
            .summarize_trees_sparse(bad_batch, None, Pruning::Strong)
            .unwrap_err();
        assert!(matches!(
            err,
            BatchError::QueryFailed { query_index: 3, .. }
        ));

        // Subsequent valid batch on the same BatchSolver succeeds cleanly.
        let good = SparsePrizeBatch::new(&[0, 2, 4], &[0, 1, 2, 3], &[5.0, 6.0, 4.0, 7.0]).unwrap();
        let summary = solver
            .summarize_trees_sparse(good, None, Pruning::Strong)
            .unwrap();
        assert_eq!(summary.len(), 2);
        assert!(summary.objectives().iter().all(|o| o.is_finite()));
    }

    #[test]
    fn batch_solver_reports_lowest_failing_index_deterministically_under_early_later_failure() {
        // Regression test: query 0 is heavier than query 2, while queries 1 and 2
        // are both invalid. Even with 2 workers (chunk = 2, so worker 0 gets [0, 1]
        // and worker 1 immediately fails on query 2), every worker count must still
        // evaluate query 1 and report query_index == 1 deterministically.
        let graph = make_test_graph();
        let n = graph.num_nodes();
        let q_count = 64;

        let mut offsets = Vec::with_capacity(q_count + 1);
        offsets.push(0);
        let mut nodes = Vec::new();
        let mut prizes = Vec::new();
        let mut dense_flat = vec![0.0_f64; q_count * n];

        for q in 0..q_count {
            if q == 0 {
                // Heavier valid query occupying worker 0 while worker 1 runs query 2.
                for u in 0..n {
                    let val = 3.0 + (u % 11) as f64 * 0.37;
                    nodes.push(u);
                    prizes.push(val);
                    dense_flat[q * n + u] = val;
                }
            } else if q == 1 {
                nodes.push(0);
                prizes.push(-1.0);
                dense_flat[q * n] = -1.0;
            } else if q == 2 {
                nodes.push(1);
                prizes.push(f64::NAN);
                dense_flat[q * n + 1] = f64::NAN;
            } else {
                nodes.push(q % n);
                prizes.push(2.0);
                dense_flat[q * n + (q % n)] = 2.0;
            }
            offsets.push(nodes.len());
        }

        let sparse_batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes).unwrap();
        for workers in [1, 2, 4, 8] {
            let mut solver = BatchSolver::new(Arc::clone(&graph), workers).unwrap();
            for _ in 0..10 {
                let err_sp = solver
                    .summarize_trees_sparse(sparse_batch, None, Pruning::Strong)
                    .unwrap_err();
                assert!(
                    matches!(err_sp, BatchError::QueryFailed { query_index: 1, .. }),
                    "sparse batch with workers={workers} reported {err_sp:?}, expected query_index=1"
                );

                let err_dn = solver
                    .prize_collecting_trees_dense(&dense_flat, q_count, None, Pruning::Strong)
                    .unwrap_err();
                assert!(
                    matches!(err_dn, BatchError::QueryFailed { query_index: 1, .. }),
                    "dense batch with workers={workers} reported {err_dn:?}, expected query_index=1"
                );
            }
        }
    }

    #[test]
    fn batch_steiner_trees_matches_single_solver_across_workers() {
        let graph = make_test_graph();
        let n = graph.num_nodes();
        let mut offsets = vec![0];
        let mut terminals = Vec::new();
        for q in 0..24 {
            let k = 1 + (q % 6);
            for j in 0..k {
                terminals.push((q * 7 + j * 13) % n);
            }
            offsets.push(terminals.len());
        }
        let batch = TerminalBatch::new(&offsets, &terminals).unwrap();
        let mut single = Solver::new(Arc::clone(&graph));
        let mut b1 = BatchSolver::new(Arc::clone(&graph), 1).unwrap();
        let mut b4 = BatchSolver::new(Arc::clone(&graph), 4).unwrap();

        let sols1 = b1.steiner_trees(batch).unwrap();
        let sols4 = b4.steiner_trees(batch).unwrap();
        let sum4 = b4.summarize_steiner_trees(batch).unwrap();

        assert_eq!(sols1.len(), 24);
        assert_eq!(sols4.len(), 24);
        for q in 0..24 {
            let exp = single
                .steiner_tree(&terminals[offsets[q]..offsets[q + 1]])
                .unwrap();
            assert_eq!(sols1[q].node_indices(), exp.node_indices());
            assert_eq!(sols1[q].edge_indices(), exp.edge_indices());
            assert_eq!(sols1[q].objective().to_bits(), exp.objective().to_bits());
            assert_eq!(sols4[q].node_indices(), exp.node_indices());
            assert_eq!(sols4[q].edge_indices(), exp.edge_indices());
            assert_eq!(sols4[q].objective().to_bits(), exp.objective().to_bits());
            assert_eq!(sum4.objectives()[q].to_bits(), exp.objective().to_bits());
            assert_eq!(sum4.node_counts()[q], exp.node_indices().len());
            assert_eq!(sum4.edge_counts()[q], exp.edge_indices().len());
            assert_eq!(sum4.component_counts()[q], 1);
        }
    }

    #[test]
    fn batch_edge_cost_overrides_and_masks_match_solutions_across_workers() {
        use crate::EdgeCosts;

        let graph = make_test_graph();
        let n = graph.num_nodes();
        let m = graph.num_edges();
        let num_queries = 20usize;

        let mut dense_prizes = vec![0.0; num_queries * n];
        let mut offsets = vec![0usize];
        let mut nodes = Vec::new();
        let mut prizes = Vec::new();
        let mut term_offsets = vec![0usize];
        let mut terminals = Vec::new();
        let mut per_query_costs = Vec::with_capacity(num_queries * m);

        for q in 0..num_queries {
            for k in 0..5 {
                let u = (q * 7 + k * 11) % n;
                let p = 1.5 + (k as f64) * 1.25;
                dense_prizes[q * n + u] = p;
                nodes.push(u);
                prizes.push(p);
            }
            offsets.push(nodes.len());
            for k in 0..3 {
                terminals.push((q * 5 + k * 13) % n);
            }
            term_offsets.push(terminals.len());
            for e in 0..m {
                let c = if (e + q) % 19 == 0 {
                    -0.0
                } else {
                    0.5 + ((e * 3 + q * 7) % 13) as f64 * 0.4
                };
                per_query_costs.push(c);
            }
        }
        let shared_costs: Vec<f64> = (0..m)
            .map(|e| {
                if e % 17 == 0 {
                    -0.0
                } else {
                    1.0 + (e % 9) as f64 * 0.35
                }
            })
            .collect();

        let sp_batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes).unwrap();
        let term_batch = TerminalBatch::new(&term_offsets, &terminals).unwrap();

        let mut single = Solver::new(Arc::clone(&graph));
        for workers in [1, 2, 4] {
            let mut bs = BatchSolver::new(Arc::clone(&graph), workers).unwrap();

            // Shared edge costs (sparse + dense + masks)
            let sols_shared = bs
                .prize_collecting_trees_sparse_with_edge_costs(
                    sp_batch,
                    EdgeCosts::Shared(&shared_costs),
                    None,
                    Pruning::Strong,
                )
                .unwrap();
            let masks_shared = bs
                .prize_collecting_trees_sparse_masks(
                    sp_batch,
                    EdgeCosts::Shared(&shared_costs),
                    None,
                    Pruning::Strong,
                )
                .unwrap();
            assert_eq!(masks_shared.len(), num_queries);
            assert_eq!(masks_shared.num_nodes(), n);
            assert_eq!(masks_shared.num_edges(), m);

            for q in 0..num_queries {
                let exp = single
                    .prize_collecting_tree_with_edge_costs(
                        &dense_prizes[q * n..(q + 1) * n],
                        Some(&shared_costs),
                        None,
                        Pruning::Strong,
                    )
                    .unwrap();
                assert_eq!(sols_shared[q].node_indices(), exp.node_indices());
                assert_eq!(sols_shared[q].edge_indices(), exp.edge_indices());
                assert_eq!(
                    sols_shared[q].objective().to_bits(),
                    exp.objective().to_bits()
                );
                assert_eq!(
                    masks_shared.objectives()[q].to_bits(),
                    exp.objective().to_bits()
                );
                assert_eq!(masks_shared.component_counts()[q], exp.num_components());

                let n_row = &masks_shared.node_mask()[q * n..(q + 1) * n];
                let e_row = &masks_shared.edge_mask()[q * m..(q + 1) * m];
                let got_nodes: Vec<usize> = n_row
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &b)| (b == 1).then_some(i))
                    .collect();
                let mut got_edges: Vec<usize> = e_row
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &b)| (b == 1).then_some(i))
                    .collect();
                let mut exp_edges = exp.edge_indices().to_vec();
                got_edges.sort_unstable();
                exp_edges.sort_unstable();
                assert_eq!(got_nodes, exp.node_indices());
                assert_eq!(got_edges, exp_edges);
            }

            // Per-query edge costs (dense forest masks + steiner tree masks)
            let forest_masks = bs
                .prize_collecting_forests_dense_masks(
                    &dense_prizes,
                    num_queries,
                    EdgeCosts::PerQuery(&per_query_costs),
                    2,
                    Pruning::Gw,
                )
                .unwrap();
            let st_masks = bs
                .steiner_trees_masks(term_batch, EdgeCosts::PerQuery(&per_query_costs))
                .unwrap();
            for q in 0..num_queries {
                let row_costs = &per_query_costs[q * m..(q + 1) * m];
                let exp_f = single
                    .prize_collecting_forest_with_edge_costs(
                        &dense_prizes[q * n..(q + 1) * n],
                        Some(row_costs),
                        2,
                        Pruning::Gw,
                    )
                    .unwrap();
                assert_eq!(
                    forest_masks.objectives()[q].to_bits(),
                    exp_f.objective().to_bits()
                );
                assert_eq!(forest_masks.component_counts()[q], 2);

                let exp_st = single
                    .steiner_tree_with_edge_costs(
                        &terminals[term_offsets[q]..term_offsets[q + 1]],
                        Some(row_costs),
                    )
                    .unwrap();
                assert_eq!(
                    st_masks.objectives()[q].to_bits(),
                    exp_st.objective().to_bits()
                );
                let n_row = &st_masks.node_mask()[q * n..(q + 1) * n];
                let got_nodes: Vec<usize> = n_row
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &b)| (b == 1).then_some(i))
                    .collect();
                assert_eq!(got_nodes, exp_st.node_indices());
            }

            // Deterministic lowest failing query index on invalid per-query edge cost.
            let mut bad_per_query = per_query_costs.clone();
            bad_per_query[3 * m + 2] = f64::NAN;
            bad_per_query[9 * m + 1] = -1.0;
            let err = bs
                .prize_collecting_trees_dense_masks(
                    &dense_prizes,
                    num_queries,
                    EdgeCosts::PerQuery(&bad_per_query),
                    None,
                    Pruning::Strong,
                )
                .unwrap_err();
            assert!(
                matches!(err, BatchError::QueryFailed { query_index: 3, .. }),
                "workers={workers} returned {err:?}"
            );

            // Empty batch (B=0) and zero-edge graph (E=0) edge cases.
            let empty_masks = bs
                .prize_collecting_trees_dense_masks(
                    &[],
                    0,
                    EdgeCosts::Default,
                    None,
                    Pruning::Strong,
                )
                .unwrap();
            assert!(empty_masks.is_empty());
            assert!(empty_masks.node_mask().is_empty());
            assert!(empty_masks.edge_mask().is_empty());
        }

        let no_edge_graph = Arc::new(Graph::new(4, vec![], vec![]).unwrap());
        let mut no_edge_bs = BatchSolver::new(no_edge_graph, 2).unwrap();
        let masks_e0 = no_edge_bs
            .prize_collecting_trees_dense_masks(
                &[1.0, 5.0, 2.0, 0.0, 4.0, 0.0, 1.0, 0.0],
                2,
                EdgeCosts::Shared(&[]),
                None,
                Pruning::Strong,
            )
            .unwrap();
        assert_eq!(masks_e0.len(), 2);
        assert_eq!(masks_e0.num_edges(), 0);
        assert!(masks_e0.edge_mask().is_empty());
        assert_eq!(masks_e0.node_mask(), &[0, 1, 0, 0, 1, 0, 0, 0]);
        assert_eq!(masks_e0.objectives(), &[3.0, 1.0]);
    }

    #[test]
    fn batch_counts_match_mask_sums_and_objectives_across_workers() {
        use crate::EdgeCosts;

        let graph = make_test_graph();
        let n = graph.num_nodes();
        let m = graph.num_edges();
        let num_queries = 24usize;

        let mut dense_prizes = vec![0.0; num_queries * n];
        let mut offsets = vec![0usize];
        let mut nodes = Vec::new();
        let mut prizes = Vec::new();
        let mut term_offsets = vec![0usize];
        let mut terminals = Vec::new();
        let mut per_query_costs = Vec::with_capacity(num_queries * m);

        for q in 0..num_queries {
            for k in 0..5 {
                let u = (q * 7 + k * 11) % n;
                let p = 1.5 + (k as f64) * 1.25;
                dense_prizes[q * n + u] = p;
                nodes.push(u);
                prizes.push(p);
            }
            offsets.push(nodes.len());
            for k in 0..3 {
                terminals.push((q * 5 + k * 13) % n);
            }
            term_offsets.push(terminals.len());
            for e in 0..m {
                per_query_costs.push(0.5 + ((e * 3 + q * 7) % 13) as f64 * 0.4);
            }
        }
        let shared_costs: Vec<f64> = (0..m).map(|e| 1.0 + (e % 9) as f64 * 0.35).collect();
        let sp_batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes).unwrap();
        let term_batch = TerminalBatch::new(&term_offsets, &terminals).unwrap();

        let sum_masks = |masks: &super::BatchMasks| -> (Vec<u32>, Vec<u32>) {
            let mut nc = vec![0u32; masks.num_nodes()];
            let mut ec = vec![0u32; masks.num_edges()];
            for q in 0..masks.len() {
                for (i, &b) in masks.node_mask()[q * n..(q + 1) * n].iter().enumerate() {
                    nc[i] += u32::from(b);
                }
                for (i, &b) in masks.edge_mask()[q * m..(q + 1) * m].iter().enumerate() {
                    ec[i] += u32::from(b);
                }
            }
            (nc, ec)
        };

        let mut b1 = BatchSolver::new(Arc::clone(&graph), 1).unwrap();
        let ref_tree_masks = b1
            .prize_collecting_trees_sparse_masks(
                sp_batch,
                EdgeCosts::Shared(&shared_costs),
                None,
                Pruning::Strong,
            )
            .unwrap();
        let (exp_tree_nc, exp_tree_ec) = sum_masks(&ref_tree_masks);

        let ref_forest_masks = b1
            .prize_collecting_forests_dense_masks(
                &dense_prizes,
                num_queries,
                EdgeCosts::PerQuery(&per_query_costs),
                2,
                Pruning::Gw,
            )
            .unwrap();
        let (exp_forest_nc, exp_forest_ec) = sum_masks(&ref_forest_masks);

        let ref_st_masks = b1
            .steiner_trees_masks(term_batch, EdgeCosts::PerQuery(&per_query_costs))
            .unwrap();
        let (exp_st_nc, exp_st_ec) = sum_masks(&ref_st_masks);

        for workers in [1, 2, 4] {
            let mut bs = BatchSolver::new(Arc::clone(&graph), workers).unwrap();

            let c_tree_sp = bs
                .prize_collecting_trees_sparse_counts(
                    sp_batch,
                    EdgeCosts::Shared(&shared_costs),
                    None,
                    Pruning::Strong,
                )
                .unwrap();
            let c_tree_dn = bs
                .prize_collecting_trees_dense_counts(
                    &dense_prizes,
                    num_queries,
                    EdgeCosts::Shared(&shared_costs),
                    None,
                    Pruning::Strong,
                )
                .unwrap();
            assert_eq!(c_tree_sp, c_tree_dn);
            assert_eq!(c_tree_sp.len(), num_queries);
            assert_eq!(c_tree_sp.num_nodes(), n);
            assert_eq!(c_tree_sp.num_edges(), m);
            assert_eq!(c_tree_sp.node_counts(), exp_tree_nc.as_slice());
            assert_eq!(c_tree_sp.edge_counts(), exp_tree_ec.as_slice());
            assert_eq!(c_tree_sp.objectives(), ref_tree_masks.objectives());
            assert_eq!(
                c_tree_sp.component_counts(),
                ref_tree_masks.component_counts()
            );

            let c_forest_sp = bs
                .prize_collecting_forests_sparse_counts(
                    sp_batch,
                    EdgeCosts::PerQuery(&per_query_costs),
                    2,
                    Pruning::Gw,
                )
                .unwrap();
            let c_forest_dn = bs
                .prize_collecting_forests_dense_counts(
                    &dense_prizes,
                    num_queries,
                    EdgeCosts::PerQuery(&per_query_costs),
                    2,
                    Pruning::Gw,
                )
                .unwrap();
            assert_eq!(c_forest_sp, c_forest_dn);
            assert_eq!(c_forest_dn.node_counts(), exp_forest_nc.as_slice());
            assert_eq!(c_forest_dn.edge_counts(), exp_forest_ec.as_slice());
            assert_eq!(c_forest_dn.objectives(), ref_forest_masks.objectives());
            assert_eq!(
                c_forest_dn.component_counts(),
                ref_forest_masks.component_counts()
            );

            let c_st = bs
                .steiner_trees_counts(term_batch, EdgeCosts::PerQuery(&per_query_costs))
                .unwrap();
            assert_eq!(c_st.node_counts(), exp_st_nc.as_slice());
            assert_eq!(c_st.edge_counts(), exp_st_ec.as_slice());
            assert_eq!(c_st.objectives(), ref_st_masks.objectives());
            assert_eq!(c_st.component_counts(), ref_st_masks.component_counts());

            // Deterministic lowest failing query index.
            let mut bad_pq = per_query_costs.clone();
            bad_pq[4 * m] = f64::NAN;
            bad_pq[11 * m + 2] = -1.0;
            let err = bs
                .prize_collecting_trees_dense_counts(
                    &dense_prizes,
                    num_queries,
                    EdgeCosts::PerQuery(&bad_pq),
                    None,
                    Pruning::Strong,
                )
                .unwrap_err();
            assert!(
                matches!(err, BatchError::QueryFailed { query_index: 4, .. }),
                "workers={workers} returned {err:?}"
            );

            // Empty batch returns zeroed node/edge count slices of graph length.
            let empty_counts = bs
                .prize_collecting_trees_dense_counts(
                    &[],
                    0,
                    EdgeCosts::Default,
                    None,
                    Pruning::Strong,
                )
                .unwrap();
            assert!(empty_counts.is_empty());
            assert_eq!(empty_counts.node_counts(), vec![0u32; n].as_slice());
            assert_eq!(empty_counts.edge_counts(), vec![0u32; m].as_slice());
            assert!(empty_counts.objectives().is_empty());
        }

        // Zero-edge graph edge case.
        let no_edge_graph = Arc::new(Graph::new(4, vec![], vec![]).unwrap());
        let mut no_edge_bs = BatchSolver::new(no_edge_graph, 2).unwrap();
        let counts_e0 = no_edge_bs
            .prize_collecting_trees_dense_counts(
                &[1.0, 5.0, 2.0, 0.0, 4.0, 0.0, 1.0, 0.0],
                2,
                EdgeCosts::Shared(&[]),
                None,
                Pruning::Strong,
            )
            .unwrap();
        assert_eq!(counts_e0.len(), 2);
        assert_eq!(counts_e0.node_counts(), &[1, 1, 0, 0]);
        assert!(counts_e0.edge_counts().is_empty());
        assert_eq!(counts_e0.objectives(), &[3.0, 1.0]);
    }
}
