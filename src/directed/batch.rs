use std::{fmt, sync::Arc};

use super::{
    DiSolver, DirectedProblemError, DirectedSolution, DirectedSolveError, DirectedSolveOptions,
    RootSpec,
    di_solver::{validate_root_spec, validate_terminals},
};
use crate::{
    DiGraph, EdgeCosts, Orientation, SparsePrizeBatch, TerminalBatch,
    execution::{BatchExecutor, BatchRunError},
    graph::{CostSlice, EdgeCostError, validate_shared_edge_costs},
};

/// Dense row-major binary indicator masks and per-query metadata returned
/// directly from [`DiBatchSolver`].
#[derive(Debug, PartialEq)]
pub struct DirectedBatchMasks {
    num_queries: usize,
    num_nodes: usize,
    num_edges: usize,
    node_mask: Vec<u8>,
    edge_mask: Vec<u8>,
    objectives: Vec<f64>,
    dual_bounds: Vec<Option<f64>>,
    roots: Vec<usize>,
}

impl DirectedBatchMasks {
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

    /// Returns the number of arcs per row (`graph.num_edges()`).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.num_edges
    }

    /// Returns the flat row-major `(len(), num_nodes())` binary vertex indicator mask.
    #[inline]
    pub fn node_mask(&self) -> &[u8] {
        &self.node_mask
    }

    /// Returns the flat row-major `(len(), num_edges())` binary arc indicator mask.
    #[inline]
    pub fn edge_mask(&self) -> &[u8] {
        &self.edge_mask
    }

    /// Returns the per-query objective values in input order.
    #[inline]
    pub fn objectives(&self) -> &[f64] {
        &self.objectives
    }

    /// Returns the per-query certified dual bounds (`None` when an unrooted
    /// sweep was truncated by `top_k_roots` or a candidate root errored).
    #[inline]
    pub fn dual_bounds(&self) -> &[Option<f64>] {
        &self.dual_bounds
    }

    /// Returns the per-query selected root vertex IDs in input order.
    #[inline]
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    /// Consumes `self` and returns owned `(node_mask, edge_mask, objectives, dual_bounds, roots)`
    /// buffers for zero-copy transfer into external array containers.
    #[allow(clippy::type_complexity)]
    pub fn into_parts(self) -> (Vec<u8>, Vec<u8>, Vec<f64>, Vec<Option<f64>>, Vec<usize>) {
        (
            self.node_mask,
            self.edge_mask,
            self.objectives,
            self.dual_bounds,
            self.roots,
        )
    }
}

/// Streaming per-vertex and per-arc selection counts aggregated directly across
/// a directed batch without materializing dense `(num_queries, num_nodes)` or
/// `(num_queries, num_edges)` binary masks.
#[derive(Debug, PartialEq)]
pub struct DirectedBatchCounts {
    num_queries: usize,
    node_counts: Vec<u32>,
    edge_counts: Vec<u32>,
    objectives: Vec<f64>,
    dual_bounds: Vec<Option<f64>>,
    roots: Vec<usize>,
}

impl DirectedBatchCounts {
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

    /// Returns the number of arcs (`graph.num_edges()`).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_counts.len()
    }

    /// Returns the per-vertex selection counts of length `num_nodes()`.
    #[inline]
    pub fn node_counts(&self) -> &[u32] {
        &self.node_counts
    }

    /// Returns the per-arc selection counts of length `num_edges()`.
    #[inline]
    pub fn edge_counts(&self) -> &[u32] {
        &self.edge_counts
    }

    /// Returns the per-query objective values in input order.
    #[inline]
    pub fn objectives(&self) -> &[f64] {
        &self.objectives
    }

    /// Returns the per-query certified dual bounds in input order.
    #[inline]
    pub fn dual_bounds(&self) -> &[Option<f64>] {
        &self.dual_bounds
    }

    /// Returns the per-query selected root vertex IDs in input order.
    #[inline]
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    /// Consumes `self` and returns owned `(node_counts, edge_counts, objectives, dual_bounds, roots)`
    /// buffers for zero-copy transfer into external array containers.
    #[allow(clippy::type_complexity)]
    pub fn into_parts(self) -> (Vec<u32>, Vec<u32>, Vec<f64>, Vec<Option<f64>>, Vec<usize>) {
        (
            self.node_counts,
            self.edge_counts,
            self.objectives,
            self.dual_bounds,
            self.roots,
        )
    }
}

/// Aggregated per-query statistics for directed arborescence batches when full
/// [`DirectedSolution`] objects are not needed.
///
/// All slices align with the exact input query order regardless of worker count.
#[derive(Debug, PartialEq)]
pub struct DirectedBatchSummary {
    objectives: Vec<f64>,
    dual_bounds: Vec<Option<f64>>,
    roots: Vec<usize>,
    node_counts: Vec<usize>,
    edge_counts: Vec<usize>,
}

impl DirectedBatchSummary {
    /// Returns the number of summarized queries.
    #[inline]
    pub fn len(&self) -> usize {
        self.objectives.len()
    }

    /// Returns `true` if the batch contained zero queries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.objectives.is_empty()
    }

    /// Returns the per-query objective values in input order.
    #[inline]
    pub fn objectives(&self) -> &[f64] {
        &self.objectives
    }

    /// Returns the per-query certified dual bounds (`None` when an unrooted
    /// sweep was truncated by `top_k_roots` or a candidate root errored).
    #[inline]
    pub fn dual_bounds(&self) -> &[Option<f64>] {
        &self.dual_bounds
    }

    /// Returns the per-query selected root vertex IDs in input order.
    #[inline]
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    /// Returns the per-query selected vertex counts in input order.
    #[inline]
    pub fn node_counts(&self) -> &[usize] {
        &self.node_counts
    }

    /// Returns the per-query selected arc counts in input order.
    #[inline]
    pub fn edge_counts(&self) -> &[usize] {
        &self.edge_counts
    }
}

/// Error returned by [`DiBatchSolver`] construction or batch execution.
///
/// When multiple queries fail during parallel execution, [`DiBatchSolver`]
/// always reports the failure with the smallest `query_index` deterministically
/// across all worker counts.
#[non_exhaustive]
#[derive(Debug, PartialEq)]
pub enum DirectedBatchError {
    /// Requested `0` worker workspaces in [`DiBatchSolver::new`].
    ZeroWorkers,
    /// Sparse batch `nodes` and `prizes` slices had different lengths.
    SparseLengthMismatch {
        /// Number of node indices provided.
        num_nodes: usize,
        /// Number of prize values provided.
        num_prizes: usize,
    },
    /// CSR `offsets` array failed structural validation.
    InvalidOffsets(&'static str),
    /// Dense prize matrix flat length did not equal `num_queries * graph.num_nodes()`.
    DenseLengthMismatch {
        /// Number of prize values supplied.
        num_values: usize,
        /// Expected number of prize values (`num_queries * num_nodes`).
        expected_values: usize,
    },
    /// Arc-cost override length did not match `num_edges` (for [`EdgeCosts::Shared`])
    /// or `num_queries * num_edges` (for [`EdgeCosts::PerQuery`]).
    EdgeCostLengthMismatch {
        /// Length of the provided arc-cost slice.
        received: usize,
        /// Expected arc-cost slice length.
        expected: usize,
    },
    /// A shared arc-cost override contained a negative, `NaN`, or infinite entry.
    InvalidSharedEdgeCost {
        /// Arc index carrying the invalid cost.
        edge_index: usize,
        /// Invalid arc cost value.
        cost: f64,
    },
    /// Shared batch configuration (`required_terminals`, `root`, or empty graph) was invalid.
    Problem(DirectedProblemError),
    /// Query `query_index` failed during batch execution.
    QueryFailed {
        /// Zero-based index of the lowest failing query in the batch.
        query_index: usize,
        /// Underlying directed solve error.
        source: DirectedSolveError,
    },
    /// A worker thread panicked while evaluating `query_index`.
    WorkerPanicked {
        /// Zero-based index of the query that panicked.
        query_index: usize,
    },
}

impl fmt::Display for DirectedBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroWorkers => write!(f, "workers must be at least 1"),
            Self::SparseLengthMismatch {
                num_nodes,
                num_prizes,
            } => write!(
                f,
                "received {num_nodes} sparse node indices and {num_prizes} prizes"
            ),
            Self::InvalidOffsets(msg) => write!(f, "invalid CSR offsets: {msg}"),
            Self::DenseLengthMismatch {
                num_values,
                expected_values,
            } => write!(
                f,
                "expected {expected_values} dense prize values, got {num_values}"
            ),
            Self::EdgeCostLengthMismatch { received, expected } => write!(
                f,
                "arc-cost override length ({received}) did not match expected length ({expected})"
            ),
            Self::InvalidSharedEdgeCost { edge_index, cost } => write!(
                f,
                "shared arc {edge_index} has cost {cost}, which must be finite and nonnegative"
            ),
            Self::Problem(err) => err.fmt(f),
            Self::QueryFailed {
                query_index,
                source,
            } => write!(f, "query {query_index} failed: {source}"),
            Self::WorkerPanicked { query_index } => {
                write!(f, "worker panicked while solving query {query_index}")
            }
        }
    }
}

impl std::error::Error for DirectedBatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Problem(err) => Some(err),
            Self::QueryFailed { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Multi-worker parallel batch solver sharing one immutable [`Arc<DiGraph>`].
///
/// Owns `workers` independent [`DiSolver`] workspaces behind the zero-dependency
/// `std::thread::scope` `BatchExecutor`. Guarantees exact input-order output
/// and deterministic lowest-index error reporting across all worker counts.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{DiBatchSolver, DiGraph, Orientation, RootSpec, SparsePrizeBatch};
///
/// let digraph = Arc::new(DiGraph::new(
///     4,
///     vec![[0, 1], [1, 2], [2, 3]],
///     vec![1.0, 2.0, 1.0],
/// )?);
/// let offsets = [0, 2, 4];
/// let nodes = [0, 2, 1, 3];
/// let prizes = [5.0, 4.0, 3.0, 6.0];
/// let batch = SparsePrizeBatch::new(&offsets, &nodes, &prizes)?;
///
/// let mut solver = DiBatchSolver::new(digraph, 2)?;
/// let sols = solver.prize_collecting_arborescences_sparse(
///     batch,
///     &[],
///     RootSpec::Any,
///     Orientation::Out,
/// )?;
/// assert_eq!(sols.len(), 2);
/// assert_eq!(sols[0].objective(), 3.0);
/// assert_eq!(sols[1].objective(), 3.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct DiBatchSolver {
    graph: Arc<DiGraph>,
    executor: BatchExecutor<DiSolver>,
    options: DirectedSolveOptions,
}

impl DiBatchSolver {
    /// Creates a batch solver bound to `graph` with `workers` reusable workspaces.
    pub fn new(graph: Arc<DiGraph>, workers: usize) -> Result<Self, DirectedBatchError> {
        Self::with_options(graph, workers, DirectedSolveOptions::default())
    }

    /// Creates a batch solver bound to `graph` with explicit [`DirectedSolveOptions`].
    ///
    /// Worker solvers always run sequentially per query (`workers = Some(1)`) to
    /// avoid nested thread-pool oversubscription across parallel batch queries.
    pub fn with_options(
        graph: Arc<DiGraph>,
        workers: usize,
        options: DirectedSolveOptions,
    ) -> Result<Self, DirectedBatchError> {
        if workers == 0 {
            return Err(DirectedBatchError::ZeroWorkers);
        }
        let worker_options = options.with_workers(Some(1));
        let graph_for_workers = Arc::clone(&graph);
        let executor = BatchExecutor::new(workers, move || {
            DiSolver::new(Arc::clone(&graph_for_workers)).with_options(worker_options)
        })
        .ok_or(DirectedBatchError::ZeroWorkers)?;

        Ok(Self {
            graph,
            executor,
            options: worker_options,
        })
    }

    /// Returns a reference to the bound [`DiGraph`].
    #[inline]
    pub fn graph(&self) -> &DiGraph {
        &self.graph
    }

    /// Returns the shared [`Arc<DiGraph>`] bound to this batch solver.
    #[inline]
    pub fn graph_arc(&self) -> &Arc<DiGraph> {
        &self.graph
    }

    /// Returns the configured worker count.
    #[inline]
    pub fn workers(&self) -> usize {
        self.executor.workers()
    }

    /// Returns the configured per-worker [`DirectedSolveOptions`].
    #[inline]
    pub fn options(&self) -> DirectedSolveOptions {
        self.options
    }

    fn prewarm_csr_if_parallel(&self, num_queries: usize) {
        if self.executor.workers() > 1 && num_queries > 1 {
            let _ = self.graph.out_arcs();
            let _ = self.graph.in_arcs();
        }
    }

    fn resolve_batch_edge_costs<'a>(
        &self,
        edge_costs: EdgeCosts<'a>,
        num_queries: usize,
    ) -> Result<ResolvedDirectedEdgeCosts<'a>, DirectedBatchError> {
        let num_edges = self.graph.num_edges();
        match edge_costs {
            EdgeCosts::Default => Ok(ResolvedDirectedEdgeCosts::Default),
            EdgeCosts::Shared(slice) => match validate_shared_edge_costs(slice, num_edges) {
                Ok(None) => Ok(ResolvedDirectedEdgeCosts::SharedBorrowed(slice)),
                Ok(Some(canonical)) => Ok(ResolvedDirectedEdgeCosts::SharedOwned(canonical)),
                Err(EdgeCostError::LengthMismatch {
                    num_edges: expected,
                    num_costs: received,
                }) => Err(DirectedBatchError::EdgeCostLengthMismatch { received, expected }),
                Err(EdgeCostError::InvalidCost { edge_index, cost }) => {
                    Err(DirectedBatchError::InvalidSharedEdgeCost { edge_index, cost })
                }
            },
            EdgeCosts::PerQuery(flat) => {
                let expected = num_queries.checked_mul(num_edges).ok_or(
                    DirectedBatchError::EdgeCostLengthMismatch {
                        received: flat.len(),
                        expected: usize::MAX,
                    },
                )?;
                if flat.len() != expected {
                    return Err(DirectedBatchError::EdgeCostLengthMismatch {
                        received: flat.len(),
                        expected,
                    });
                }
                Ok(ResolvedDirectedEdgeCosts::PerQuery { flat, num_edges })
            }
        }
    }

    /// Solves a CSR-encoded [`SparsePrizeBatch`] in parallel and returns full
    /// [`DirectedSolution`]s in exact input order.
    pub fn prize_collecting_arborescences_sparse(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Vec<DirectedSolution>, DirectedBatchError> {
        self.prize_collecting_arborescences_sparse_with_edge_costs(
            batch,
            EdgeCosts::Default,
            required_terminals,
            root,
            orientation,
        )
    }

    /// Solves a CSR-encoded [`SparsePrizeBatch`] in parallel with optional shared
    /// or per-query arc-cost overrides.
    pub fn prize_collecting_arborescences_sparse_with_edge_costs(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Vec<DirectedSolution>, DirectedBatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if num_queries == 0 {
            return Ok(Vec::new());
        }
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals).map_err(map_shared_err)?;
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        self.executor
            .run(num_queries, |worker, q| {
                let (nodes, prizes) = batch.query_slices(q);
                worker.prize_collecting_arborescence_sparse_slices(
                    nodes,
                    prizes,
                    resolved_costs.for_query(q),
                    &req,
                    &root_spec,
                    orientation,
                )
            })
            .map_err(map_batch_run_err)
    }

    /// Solves a CSR-encoded [`SparsePrizeBatch`] in parallel and returns a
    /// compact [`DirectedBatchSummary`] in exact input order.
    pub fn prize_collecting_arborescences_sparse_summary(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchSummary, DirectedBatchError> {
        self.prize_collecting_arborescences_sparse_summary_with_edge_costs(
            batch,
            EdgeCosts::Default,
            required_terminals,
            root,
            orientation,
        )
    }

    /// Summarizes a CSR-encoded [`SparsePrizeBatch`] in parallel with optional
    /// shared or per-query arc-cost overrides.
    pub fn prize_collecting_arborescences_sparse_summary_with_edge_costs(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchSummary, DirectedBatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if num_queries == 0 {
            return Ok(DirectedBatchSummary {
                objectives: Vec::new(),
                dual_bounds: Vec::new(),
                roots: Vec::new(),
                node_counts: Vec::new(),
                edge_counts: Vec::new(),
            });
        }
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals).map_err(map_shared_err)?;
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        let rows = self
            .executor
            .run(num_queries, |worker, q| {
                let (nodes, prizes) = batch.query_slices(q);
                let sol = worker.prize_collecting_arborescence_sparse_slices(
                    nodes,
                    prizes,
                    resolved_costs.for_query(q),
                    &req,
                    &root_spec,
                    orientation,
                )?;
                Ok((
                    sol.objective(),
                    sol.dual_bound(),
                    sol.root(),
                    sol.node_indices().len(),
                    sol.edge_indices().len(),
                ))
            })
            .map_err(map_batch_run_err)?;

        Ok(collect_summary(rows))
    }

    /// Solves a CSR-encoded [`SparsePrizeBatch`] in parallel, writing binary
    /// indicator masks directly into contiguous dense buffers.
    pub fn prize_collecting_arborescences_sparse_masks(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchMasks, DirectedBatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        if num_queries == 0 {
            return Ok(empty_directed_masks(num_nodes, num_edges));
        }
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals).map_err(map_shared_err)?;
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        let (mut node_mask, mut edge_mask) = alloc_mask_buffers(num_queries, num_nodes, num_edges);
        let mut scalars = vec![(0.0_f64, None::<f64>, 0usize); num_queries];

        self.executor
            .run_into_masks(
                num_queries,
                &mut node_mask,
                num_nodes,
                &mut edge_mask,
                num_edges,
                &mut scalars,
                |worker, q, n_row, e_row, scalar| {
                    let (nodes, prizes) = batch.query_slices(q);
                    let sol = worker.prize_collecting_arborescence_sparse_slices(
                        nodes,
                        prizes,
                        resolved_costs.for_query(q),
                        &req,
                        &root_spec,
                        orientation,
                    )?;
                    for &v in sol.node_indices() {
                        n_row[v] = 1;
                    }
                    for &e in sol.edge_indices() {
                        e_row[e] = 1;
                    }
                    *scalar = (sol.objective(), sol.dual_bound(), sol.root());
                    Ok(())
                },
            )
            .map_err(map_batch_run_err)?;

        Ok(collect_directed_masks(
            num_queries,
            num_nodes,
            num_edges,
            node_mask,
            edge_mask,
            scalars,
        ))
    }

    /// Solves a CSR-encoded [`SparsePrizeBatch`] in parallel, streaming
    /// per-vertex and per-arc selection counts directly into
    /// `O(num_nodes + num_edges)` accumulators.
    pub fn prize_collecting_arborescences_sparse_counts(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchCounts, DirectedBatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        if num_queries == 0 {
            return Ok(empty_directed_counts(num_nodes, num_edges));
        }
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals).map_err(map_shared_err)?;
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        self.run_directed_counts(num_queries, |worker, q, acc| {
            let (nodes, prizes) = batch.query_slices(q);
            let sol = worker.prize_collecting_arborescence_sparse_slices(
                nodes,
                prizes,
                resolved_costs.for_query(q),
                &req,
                &root_spec,
                orientation,
            )?;
            record_directed_counts(acc, q, &sol);
            Ok(())
        })
    }

    /// Solves a row-major dense prize matrix (`prizes.len() == num_queries * graph.num_nodes()`)
    /// in parallel and returns full [`DirectedSolution`]s in exact input order.
    pub fn prize_collecting_arborescences_dense(
        &mut self,
        prizes: &[f64],
        num_queries: usize,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Vec<DirectedSolution>, DirectedBatchError> {
        self.prize_collecting_arborescences_dense_with_edge_costs(
            prizes,
            num_queries,
            EdgeCosts::Default,
            required_terminals,
            root,
            orientation,
        )
    }

    /// Solves a row-major dense prize matrix in parallel with optional shared
    /// or per-query arc-cost overrides.
    pub fn prize_collecting_arborescences_dense_with_edge_costs(
        &mut self,
        prizes: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Vec<DirectedSolution>, DirectedBatchError> {
        let num_nodes = self.graph.num_nodes();
        let expected_values =
            num_queries
                .checked_mul(num_nodes)
                .ok_or(DirectedBatchError::DenseLengthMismatch {
                    num_values: prizes.len(),
                    expected_values: usize::MAX,
                })?;
        if prizes.len() != expected_values {
            return Err(DirectedBatchError::DenseLengthMismatch {
                num_values: prizes.len(),
                expected_values,
            });
        }
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if num_queries == 0 {
            return Ok(Vec::new());
        }
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals).map_err(map_shared_err)?;
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        self.executor
            .run(num_queries, |worker, q| {
                let row = &prizes[q * num_nodes..(q + 1) * num_nodes];
                worker.prize_collecting_arborescence_dense_with_validated_root(
                    row,
                    resolved_costs.for_query(q),
                    &req,
                    &root_spec,
                    orientation,
                )
            })
            .map_err(map_batch_run_err)
    }

    /// Solves a row-major dense prize matrix in parallel and returns a compact
    /// [`DirectedBatchSummary`] in exact input order.
    pub fn prize_collecting_arborescences_dense_summary(
        &mut self,
        prizes: &[f64],
        num_queries: usize,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchSummary, DirectedBatchError> {
        self.prize_collecting_arborescences_dense_summary_with_edge_costs(
            prizes,
            num_queries,
            EdgeCosts::Default,
            required_terminals,
            root,
            orientation,
        )
    }

    /// Summarizes a row-major dense prize matrix in parallel with optional
    /// shared or per-query arc-cost overrides.
    pub fn prize_collecting_arborescences_dense_summary_with_edge_costs(
        &mut self,
        prizes: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchSummary, DirectedBatchError> {
        let num_nodes = self.graph.num_nodes();
        let expected_values =
            num_queries
                .checked_mul(num_nodes)
                .ok_or(DirectedBatchError::DenseLengthMismatch {
                    num_values: prizes.len(),
                    expected_values: usize::MAX,
                })?;
        if prizes.len() != expected_values {
            return Err(DirectedBatchError::DenseLengthMismatch {
                num_values: prizes.len(),
                expected_values,
            });
        }
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if num_queries == 0 {
            return Ok(DirectedBatchSummary {
                objectives: Vec::new(),
                dual_bounds: Vec::new(),
                roots: Vec::new(),
                node_counts: Vec::new(),
                edge_counts: Vec::new(),
            });
        }
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals).map_err(map_shared_err)?;
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        let rows = self
            .executor
            .run(num_queries, |worker, q| {
                let row = &prizes[q * num_nodes..(q + 1) * num_nodes];
                let sol = worker.prize_collecting_arborescence_dense_with_validated_root(
                    row,
                    resolved_costs.for_query(q),
                    &req,
                    &root_spec,
                    orientation,
                )?;
                Ok((
                    sol.objective(),
                    sol.dual_bound(),
                    sol.root(),
                    sol.node_indices().len(),
                    sol.edge_indices().len(),
                ))
            })
            .map_err(map_batch_run_err)?;

        Ok(collect_summary(rows))
    }

    /// Solves a row-major dense prize matrix in parallel, writing binary
    /// indicator masks directly into contiguous dense buffers.
    pub fn prize_collecting_arborescences_dense_masks(
        &mut self,
        prizes: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchMasks, DirectedBatchError> {
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        let expected_values =
            num_queries
                .checked_mul(num_nodes)
                .ok_or(DirectedBatchError::DenseLengthMismatch {
                    num_values: prizes.len(),
                    expected_values: usize::MAX,
                })?;
        if prizes.len() != expected_values {
            return Err(DirectedBatchError::DenseLengthMismatch {
                num_values: prizes.len(),
                expected_values,
            });
        }
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if num_queries == 0 {
            return Ok(empty_directed_masks(num_nodes, num_edges));
        }
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals).map_err(map_shared_err)?;
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        let (mut node_mask, mut edge_mask) = alloc_mask_buffers(num_queries, num_nodes, num_edges);
        let mut scalars = vec![(0.0_f64, None::<f64>, 0usize); num_queries];

        self.executor
            .run_into_masks(
                num_queries,
                &mut node_mask,
                num_nodes,
                &mut edge_mask,
                num_edges,
                &mut scalars,
                |worker, q, n_row, e_row, scalar| {
                    let row = &prizes[q * num_nodes..(q + 1) * num_nodes];
                    let sol = worker.prize_collecting_arborescence_dense_with_validated_root(
                        row,
                        resolved_costs.for_query(q),
                        &req,
                        &root_spec,
                        orientation,
                    )?;
                    for &v in sol.node_indices() {
                        n_row[v] = 1;
                    }
                    for &e in sol.edge_indices() {
                        e_row[e] = 1;
                    }
                    *scalar = (sol.objective(), sol.dual_bound(), sol.root());
                    Ok(())
                },
            )
            .map_err(map_batch_run_err)?;

        Ok(collect_directed_masks(
            num_queries,
            num_nodes,
            num_edges,
            node_mask,
            edge_mask,
            scalars,
        ))
    }

    /// Solves a row-major dense prize matrix in parallel, streaming per-vertex
    /// and per-arc selection counts directly into `O(num_nodes + num_edges)`
    /// accumulators.
    pub fn prize_collecting_arborescences_dense_counts(
        &mut self,
        prizes: &[f64],
        num_queries: usize,
        edge_costs: EdgeCosts<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchCounts, DirectedBatchError> {
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        let expected_values =
            num_queries
                .checked_mul(num_nodes)
                .ok_or(DirectedBatchError::DenseLengthMismatch {
                    num_values: prizes.len(),
                    expected_values: usize::MAX,
                })?;
        if prizes.len() != expected_values {
            return Err(DirectedBatchError::DenseLengthMismatch {
                num_values: prizes.len(),
                expected_values,
            });
        }
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if num_queries == 0 {
            return Ok(empty_directed_counts(num_nodes, num_edges));
        }
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals).map_err(map_shared_err)?;
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        self.run_directed_counts(num_queries, |worker, q, acc| {
            let row = &prizes[q * num_nodes..(q + 1) * num_nodes];
            let sol = worker.prize_collecting_arborescence_dense_with_validated_root(
                row,
                resolved_costs.for_query(q),
                &req,
                &root_spec,
                orientation,
            )?;
            record_directed_counts(acc, q, &sol);
            Ok(())
        })
    }

    /// Solves a CSR-encoded [`TerminalBatch`] (mandatory terminals, zero prizes)
    /// in parallel and returns full [`DirectedSolution`]s in exact input order.
    pub fn steiner_arborescences(
        &mut self,
        batch: TerminalBatch<'_>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Vec<DirectedSolution>, DirectedBatchError> {
        self.steiner_arborescences_with_edge_costs(batch, EdgeCosts::Default, root, orientation)
    }

    /// Solves a CSR-encoded [`TerminalBatch`] in parallel with optional shared
    /// or per-query arc-cost overrides.
    pub fn steiner_arborescences_with_edge_costs(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Vec<DirectedSolution>, DirectedBatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if num_queries == 0 {
            return Ok(Vec::new());
        }
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        self.executor
            .run(num_queries, |worker, q| {
                let terminals = batch.query_terminals(q);
                worker.steiner_arborescence_with_validated_root(
                    terminals,
                    resolved_costs.for_query(q),
                    &root_spec,
                    orientation,
                )
            })
            .map_err(map_batch_run_err)
    }

    /// Solves a CSR-encoded [`TerminalBatch`] in parallel and returns a compact
    /// [`DirectedBatchSummary`] in exact input order.
    pub fn steiner_arborescences_summary(
        &mut self,
        batch: TerminalBatch<'_>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchSummary, DirectedBatchError> {
        self.steiner_arborescences_summary_with_edge_costs(
            batch,
            EdgeCosts::Default,
            root,
            orientation,
        )
    }

    /// Summarizes a CSR-encoded [`TerminalBatch`] in parallel with optional
    /// shared or per-query arc-cost overrides.
    pub fn steiner_arborescences_summary_with_edge_costs(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchSummary, DirectedBatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        if num_queries == 0 {
            return Ok(DirectedBatchSummary {
                objectives: Vec::new(),
                dual_bounds: Vec::new(),
                roots: Vec::new(),
                node_counts: Vec::new(),
                edge_counts: Vec::new(),
            });
        }
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        let rows = self
            .executor
            .run(num_queries, |worker, q| {
                let terminals = batch.query_terminals(q);
                let sol = worker.steiner_arborescence_with_validated_root(
                    terminals,
                    resolved_costs.for_query(q),
                    &root_spec,
                    orientation,
                )?;
                Ok((
                    sol.objective(),
                    sol.dual_bound(),
                    sol.root(),
                    sol.node_indices().len(),
                    sol.edge_indices().len(),
                ))
            })
            .map_err(map_batch_run_err)?;

        Ok(collect_summary(rows))
    }

    /// Solves a CSR-encoded [`TerminalBatch`] in parallel, writing binary
    /// indicator masks directly into contiguous dense buffers.
    pub fn steiner_arborescences_masks(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchMasks, DirectedBatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        if num_queries == 0 {
            return Ok(empty_directed_masks(num_nodes, num_edges));
        }
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        let (mut node_mask, mut edge_mask) = alloc_mask_buffers(num_queries, num_nodes, num_edges);
        let mut scalars = vec![(0.0_f64, None::<f64>, 0usize); num_queries];

        self.executor
            .run_into_masks(
                num_queries,
                &mut node_mask,
                num_nodes,
                &mut edge_mask,
                num_edges,
                &mut scalars,
                |worker, q, n_row, e_row, scalar| {
                    let terminals = batch.query_terminals(q);
                    let sol = worker.steiner_arborescence_with_validated_root(
                        terminals,
                        resolved_costs.for_query(q),
                        &root_spec,
                        orientation,
                    )?;
                    for &v in sol.node_indices() {
                        n_row[v] = 1;
                    }
                    for &e in sol.edge_indices() {
                        e_row[e] = 1;
                    }
                    *scalar = (sol.objective(), sol.dual_bound(), sol.root());
                    Ok(())
                },
            )
            .map_err(map_batch_run_err)?;

        Ok(collect_directed_masks(
            num_queries,
            num_nodes,
            num_edges,
            node_mask,
            edge_mask,
            scalars,
        ))
    }

    /// Solves a CSR-encoded [`TerminalBatch`] in parallel, streaming per-vertex
    /// and per-arc selection counts directly into `O(num_nodes + num_edges)`
    /// accumulators.
    pub fn steiner_arborescences_counts(
        &mut self,
        batch: TerminalBatch<'_>,
        edge_costs: EdgeCosts<'_>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedBatchCounts, DirectedBatchError> {
        let num_queries = batch.num_queries();
        let resolved_costs = self.resolve_batch_edge_costs(edge_costs, num_queries)?;
        let num_nodes = self.graph.num_nodes();
        let num_edges = self.graph.num_edges();
        if num_queries == 0 {
            return Ok(empty_directed_counts(num_nodes, num_edges));
        }
        if num_nodes == 0 {
            return Err(DirectedBatchError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let root_spec = validate_root_spec(num_nodes, root).map_err(map_shared_err)?;

        self.prewarm_csr_if_parallel(num_queries);
        self.run_directed_counts(num_queries, |worker, q, acc| {
            let terminals = batch.query_terminals(q);
            let sol = worker.steiner_arborescence_with_validated_root(
                terminals,
                resolved_costs.for_query(q),
                &root_spec,
                orientation,
            )?;
            record_directed_counts(acc, q, &sol);
            Ok(())
        })
    }

    fn run_directed_counts<F>(
        &mut self,
        num_queries: usize,
        step: F,
    ) -> Result<DirectedBatchCounts, DirectedBatchError>
    where
        F: Fn(
                &mut DiSolver,
                usize,
                &mut DirectedCountAccumulator,
            ) -> Result<(), DirectedSolveError>
            + Sync,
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
                || DirectedCountAccumulator {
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
        Ok(finalize_directed_counts(num_queries, acc))
    }
}

struct DirectedCountAccumulator {
    node_counts: Vec<u32>,
    edge_counts: Vec<u32>,
    scalars: Vec<(usize, f64, Option<f64>, usize)>,
}

#[inline]
fn record_directed_counts(acc: &mut DirectedCountAccumulator, q: usize, sol: &DirectedSolution) {
    for &v in sol.node_indices() {
        acc.node_counts[v] += 1;
    }
    for &e in sol.edge_indices() {
        acc.edge_counts[e] += 1;
    }
    acc.scalars
        .push((q, sol.objective(), sol.dual_bound(), sol.root()));
}

fn empty_directed_counts(num_nodes: usize, num_edges: usize) -> DirectedBatchCounts {
    DirectedBatchCounts {
        num_queries: 0,
        node_counts: vec![0u32; num_nodes],
        edge_counts: vec![0u32; num_edges],
        objectives: Vec::new(),
        dual_bounds: Vec::new(),
        roots: Vec::new(),
    }
}

fn finalize_directed_counts(
    num_queries: usize,
    acc: DirectedCountAccumulator,
) -> DirectedBatchCounts {
    let mut objectives = vec![0.0_f64; num_queries];
    let mut dual_bounds = vec![None; num_queries];
    let mut roots = vec![0usize; num_queries];
    for (q, obj, db, r) in acc.scalars {
        objectives[q] = obj;
        dual_bounds[q] = db;
        roots[q] = r;
    }
    DirectedBatchCounts {
        num_queries,
        node_counts: acc.node_counts,
        edge_counts: acc.edge_counts,
        objectives,
        dual_bounds,
        roots,
    }
}

enum ResolvedDirectedEdgeCosts<'a> {
    Default,
    SharedBorrowed(&'a [f64]),
    SharedOwned(Vec<f64>),
    PerQuery { flat: &'a [f64], num_edges: usize },
}

impl ResolvedDirectedEdgeCosts<'_> {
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

fn empty_directed_masks(num_nodes: usize, num_edges: usize) -> DirectedBatchMasks {
    DirectedBatchMasks {
        num_queries: 0,
        num_nodes,
        num_edges,
        node_mask: Vec::new(),
        edge_mask: Vec::new(),
        objectives: Vec::new(),
        dual_bounds: Vec::new(),
        roots: Vec::new(),
    }
}

fn collect_directed_masks(
    num_queries: usize,
    num_nodes: usize,
    num_edges: usize,
    node_mask: Vec<u8>,
    edge_mask: Vec<u8>,
    scalars: Vec<(f64, Option<f64>, usize)>,
) -> DirectedBatchMasks {
    let mut objectives = Vec::with_capacity(num_queries);
    let mut dual_bounds = Vec::with_capacity(num_queries);
    let mut roots = Vec::with_capacity(num_queries);
    for (obj, db, r) in scalars {
        objectives.push(obj);
        dual_bounds.push(db);
        roots.push(r);
    }
    DirectedBatchMasks {
        num_queries,
        num_nodes,
        num_edges,
        node_mask,
        edge_mask,
        objectives,
        dual_bounds,
        roots,
    }
}

fn collect_summary(rows: Vec<(f64, Option<f64>, usize, usize, usize)>) -> DirectedBatchSummary {
    let n = rows.len();
    let mut objectives = Vec::with_capacity(n);
    let mut dual_bounds = Vec::with_capacity(n);
    let mut roots = Vec::with_capacity(n);
    let mut node_counts = Vec::with_capacity(n);
    let mut edge_counts = Vec::with_capacity(n);
    for (obj, db, r, nc, ec) in rows {
        objectives.push(obj);
        dual_bounds.push(db);
        roots.push(r);
        node_counts.push(nc);
        edge_counts.push(ec);
    }
    DirectedBatchSummary {
        objectives,
        dual_bounds,
        roots,
        node_counts,
        edge_counts,
    }
}

fn map_shared_err(err: DirectedSolveError) -> DirectedBatchError {
    match err {
        DirectedSolveError::Problem(p) => DirectedBatchError::Problem(p),
        other => DirectedBatchError::QueryFailed {
            query_index: 0,
            source: other,
        },
    }
}

fn map_batch_run_err(err: BatchRunError<DirectedSolveError>) -> DirectedBatchError {
    match err {
        BatchRunError::Query {
            query_index,
            source,
        } => DirectedBatchError::QueryFailed {
            query_index,
            source,
        },
        BatchRunError::WorkerPanicked { query_index } => {
            DirectedBatchError::WorkerPanicked { query_index }
        }
    }
}
