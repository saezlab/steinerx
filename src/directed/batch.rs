use std::{fmt, sync::Arc};

use super::{
    DiSolver, DirectedProblemError, DirectedSolution, DirectedSolveError, DirectedSolveOptions,
    RootSpec,
    di_solver::{validate_root_spec, validate_terminals},
};
use crate::{
    DiGraph, Orientation, SparsePrizeBatch, TerminalBatch,
    execution::{BatchExecutor, BatchRunError},
};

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

    /// Returns the per-query certified dual bounds (`None` for heuristic unrooted solves).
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
/// `std::thread::scope` [`BatchExecutor`]. Guarantees exact input-order output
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

    /// Solves a CSR-encoded [`SparsePrizeBatch`] in parallel and returns full
    /// [`DirectedSolution`]s in exact input order.
    pub fn prize_collecting_arborescences_sparse(
        &mut self,
        batch: SparsePrizeBatch<'_>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Vec<DirectedSolution>, DirectedBatchError> {
        let num_queries = batch.num_queries();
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
        let num_queries = batch.num_queries();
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

    /// Solves a CSR-encoded [`TerminalBatch`] (mandatory terminals, zero prizes)
    /// in parallel and returns full [`DirectedSolution`]s in exact input order.
    pub fn steiner_arborescences(
        &mut self,
        batch: TerminalBatch<'_>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Vec<DirectedSolution>, DirectedBatchError> {
        let num_queries = batch.num_queries();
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
                worker.steiner_arborescence_with_validated_root(terminals, &root_spec, orientation)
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
        let num_queries = batch.num_queries();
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
