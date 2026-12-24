use std::sync::{Arc, Mutex};

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use steinerx::{BatchError, BatchSolver, EdgeCosts, Pruning, SparsePrizeBatch, TerminalBatch};

use crate::arrays::{copy_f64_2d_flat, copy_f64_vec, copy_usize_vec, extract_batch_edge_costs};
use crate::errors::{map_batch_err, with_locked_gil_released};
use crate::graph::CoreGraph;
use crate::results::{CoreBatchCounts, CoreBatchMasks, CoreBatchSummary, CoreSolution};
use crate::solver::parse_pruning;

/// Native reusable multi-worker batch solver bound to a shared [`CoreGraph`].
#[pyclass(name = "BatchSolver", module = "steinerx._core")]
pub(crate) struct CoreBatchSolver {
    num_nodes: usize,
    num_edges: usize,
    workers: usize,
    inner: Arc<Mutex<BatchSolver>>,
}

impl CoreBatchSolver {
    fn extract_dense_prizes(
        &self,
        prizes: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<(usize, Vec<f64>)> {
        let (rows, cols, flat) = copy_f64_2d_flat(prizes);
        if cols != self.num_nodes {
            return Err(PyValueError::new_err(format!(
                "received prize matrix with {cols} columns for {} vertices",
                self.num_nodes
            )));
        }
        Ok((rows, flat))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sparse_prizes<T, F>(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        edge_costs: Option<&Bound<'_, PyAny>>,
        pruning: &str,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(
                &mut BatchSolver,
                SparsePrizeBatch<'_>,
                EdgeCosts<'_>,
                Pruning,
            ) -> Result<T, BatchError>
            + Send,
    {
        let pruning = parse_pruning(pruning)?;
        let off = copy_usize_vec(offsets, "offsets")?;
        let nds = copy_usize_vec(nodes, "nodes")?;
        let pzs = copy_f64_vec(prizes);
        let extracted_costs = extract_batch_edge_costs(edge_costs)?;
        let batch_check = SparsePrizeBatch::new(&off, &nds, &pzs).map_err(map_batch_err)?;
        let num_queries = batch_check.num_queries();
        let num_edges = self.num_edges;
        extracted_costs
            .as_edge_costs(num_queries, num_edges)
            .map_err(PyValueError::new_err)?;
        with_locked_gil_released(
            py,
            &self.inner,
            "batch solver",
            move |guard| {
                let batch = SparsePrizeBatch::new(&off, &nds, &pzs)?;
                let costs = extracted_costs
                    .as_edge_costs(num_queries, num_edges)
                    .expect("edge_costs shape already validated");
                op(guard, batch, costs, pruning)
            },
            map_batch_err,
        )
    }

    fn run_dense_prizes<T, F>(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        edge_costs: Option<&Bound<'_, PyAny>>,
        pruning: &str,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(&mut BatchSolver, &[f64], usize, EdgeCosts<'_>, Pruning) -> Result<T, BatchError>
            + Send,
    {
        let pruning = parse_pruning(pruning)?;
        let (rows, flat) = self.extract_dense_prizes(prizes)?;
        let extracted_costs = extract_batch_edge_costs(edge_costs)?;
        let num_edges = self.num_edges;
        extracted_costs
            .as_edge_costs(rows, num_edges)
            .map_err(PyValueError::new_err)?;
        with_locked_gil_released(
            py,
            &self.inner,
            "batch solver",
            move |guard| {
                let costs = extracted_costs
                    .as_edge_costs(rows, num_edges)
                    .expect("edge_costs shape already validated");
                op(guard, &flat, rows, costs, pruning)
            },
            map_batch_err,
        )
    }

    fn run_terminals<T, F>(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        edge_costs: Option<&Bound<'_, PyAny>>,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(&mut BatchSolver, TerminalBatch<'_>, EdgeCosts<'_>) -> Result<T, BatchError>
            + Send,
    {
        let off = copy_usize_vec(offsets, "offsets")?;
        let terms = copy_usize_vec(terminals, "terminals")?;
        let extracted_costs = extract_batch_edge_costs(edge_costs)?;
        let batch_check = TerminalBatch::new(&off, &terms).map_err(map_batch_err)?;
        let num_queries = batch_check.num_queries();
        let num_edges = self.num_edges;
        extracted_costs
            .as_edge_costs(num_queries, num_edges)
            .map_err(PyValueError::new_err)?;
        with_locked_gil_released(
            py,
            &self.inner,
            "batch solver",
            move |guard| {
                let batch = TerminalBatch::new(&off, &terms)?;
                let costs = extracted_costs
                    .as_edge_costs(num_queries, num_edges)
                    .expect("edge_costs shape already validated");
                op(guard, batch, costs)
            },
            map_batch_err,
        )
    }
}

#[pymethods]
impl CoreBatchSolver {
    #[new]
    #[pyo3(signature = (graph, workers=1))]
    fn new(graph: &CoreGraph, workers: usize) -> PyResult<Self> {
        let num_nodes = graph.num_nodes();
        let num_edges = graph.inner_arc().num_edges();
        let solver = BatchSolver::new(graph.inner_arc(), workers).map_err(map_batch_err)?;
        Ok(Self {
            num_nodes,
            num_edges,
            workers,
            inner: Arc::new(Mutex::new(solver)),
        })
    }

    #[getter]
    fn workers(&self) -> usize {
        self.workers
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_node=None, pruning="strong", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn prize_collecting_trees_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            edge_costs,
            pruning,
            move |guard, batch, costs, pruning| {
                guard.prize_collecting_trees_sparse_with_edge_costs(
                    batch,
                    costs,
                    required_node,
                    pruning,
                )
            },
        )?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_node=None, pruning="strong", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn summarize_trees_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchSummary> {
        let summary = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            edge_costs,
            pruning,
            move |guard, batch, costs, pruning| {
                guard.summarize_trees_sparse_with_edge_costs(batch, costs, required_node, pruning)
            },
        )?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_node=None, pruning="strong", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn masks_trees_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchMasks> {
        let masks = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            edge_costs,
            pruning,
            move |guard, batch, costs, pruning| {
                guard.prize_collecting_trees_sparse_masks(batch, costs, required_node, pruning)
            },
        )?;
        CoreBatchMasks::from_masks(py, masks)
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_node=None, pruning="strong", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn counts_trees_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchCounts> {
        let counts = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            edge_costs,
            pruning,
            move |guard, batch, costs, pruning| {
                guard.prize_collecting_trees_sparse_counts(batch, costs, required_node, pruning)
            },
        )?;
        CoreBatchCounts::from_counts(py, counts)
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong", edge_costs=None))]
    fn prize_collecting_trees_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols = self.run_dense_prizes(
            py,
            prizes,
            edge_costs,
            pruning,
            move |guard, flat, rows, costs, pruning| {
                guard.prize_collecting_trees_dense_with_edge_costs(
                    flat,
                    rows,
                    costs,
                    required_node,
                    pruning,
                )
            },
        )?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong", edge_costs=None))]
    fn summarize_trees_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchSummary> {
        let summary = self.run_dense_prizes(
            py,
            prizes,
            edge_costs,
            pruning,
            move |guard, flat, rows, costs, pruning| {
                guard.summarize_trees_dense_with_edge_costs(
                    flat,
                    rows,
                    costs,
                    required_node,
                    pruning,
                )
            },
        )?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong", edge_costs=None))]
    fn masks_trees_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchMasks> {
        let masks = self.run_dense_prizes(
            py,
            prizes,
            edge_costs,
            pruning,
            move |guard, flat, rows, costs, pruning| {
                guard.prize_collecting_trees_dense_masks(flat, rows, costs, required_node, pruning)
            },
        )?;
        CoreBatchMasks::from_masks(py, masks)
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong", edge_costs=None))]
    fn counts_trees_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchCounts> {
        let counts = self.run_dense_prizes(
            py,
            prizes,
            edge_costs,
            pruning,
            move |guard, flat, rows, costs, pruning| {
                guard.prize_collecting_trees_dense_counts(flat, rows, costs, required_node, pruning)
            },
        )?;
        CoreBatchCounts::from_counts(py, counts)
    }

    #[pyo3(signature = (offsets, nodes, prizes, num_trees, pruning="strong", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn prize_collecting_forests_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            edge_costs,
            pruning,
            move |guard, batch, costs, pruning| {
                guard.prize_collecting_forests_sparse_with_edge_costs(
                    batch, costs, num_trees, pruning,
                )
            },
        )?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (offsets, nodes, prizes, num_trees, pruning="strong", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn summarize_forests_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchSummary> {
        let summary = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            edge_costs,
            pruning,
            move |guard, batch, costs, pruning| {
                guard.summarize_forests_sparse_with_edge_costs(batch, costs, num_trees, pruning)
            },
        )?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (offsets, nodes, prizes, num_trees, pruning="strong", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn masks_forests_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchMasks> {
        let masks = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            edge_costs,
            pruning,
            move |guard, batch, costs, pruning| {
                guard.prize_collecting_forests_sparse_masks(batch, costs, num_trees, pruning)
            },
        )?;
        CoreBatchMasks::from_masks(py, masks)
    }

    #[pyo3(signature = (offsets, nodes, prizes, num_trees, pruning="strong", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn counts_forests_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchCounts> {
        let counts = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            edge_costs,
            pruning,
            move |guard, batch, costs, pruning| {
                guard.prize_collecting_forests_sparse_counts(batch, costs, num_trees, pruning)
            },
        )?;
        CoreBatchCounts::from_counts(py, counts)
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong", edge_costs=None))]
    fn prize_collecting_forests_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols = self.run_dense_prizes(
            py,
            prizes,
            edge_costs,
            pruning,
            move |guard, flat, rows, costs, pruning| {
                guard.prize_collecting_forests_dense_with_edge_costs(
                    flat, rows, costs, num_trees, pruning,
                )
            },
        )?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong", edge_costs=None))]
    fn summarize_forests_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchSummary> {
        let summary = self.run_dense_prizes(
            py,
            prizes,
            edge_costs,
            pruning,
            move |guard, flat, rows, costs, pruning| {
                guard.summarize_forests_dense_with_edge_costs(flat, rows, costs, num_trees, pruning)
            },
        )?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong", edge_costs=None))]
    fn masks_forests_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchMasks> {
        let masks = self.run_dense_prizes(
            py,
            prizes,
            edge_costs,
            pruning,
            move |guard, flat, rows, costs, pruning| {
                guard.prize_collecting_forests_dense_masks(flat, rows, costs, num_trees, pruning)
            },
        )?;
        CoreBatchMasks::from_masks(py, masks)
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong", edge_costs=None))]
    fn counts_forests_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchCounts> {
        let counts = self.run_dense_prizes(
            py,
            prizes,
            edge_costs,
            pruning,
            move |guard, flat, rows, costs, pruning| {
                guard.prize_collecting_forests_dense_counts(flat, rows, costs, num_trees, pruning)
            },
        )?;
        CoreBatchCounts::from_counts(py, counts)
    }

    #[pyo3(signature = (offsets, terminals, edge_costs=None))]
    fn steiner_trees(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols =
            self.run_terminals(py, offsets, terminals, edge_costs, |guard, batch, costs| {
                guard.steiner_trees_with_edge_costs(batch, costs)
            })?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (offsets, terminals, edge_costs=None))]
    fn summarize_steiner_trees(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchSummary> {
        let summary =
            self.run_terminals(py, offsets, terminals, edge_costs, |guard, batch, costs| {
                guard.summarize_steiner_trees_with_edge_costs(batch, costs)
            })?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (offsets, terminals, edge_costs=None))]
    fn masks_steiner_trees(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchMasks> {
        let masks =
            self.run_terminals(py, offsets, terminals, edge_costs, |guard, batch, costs| {
                guard.steiner_trees_masks(batch, costs)
            })?;
        CoreBatchMasks::from_masks(py, masks)
    }

    #[pyo3(signature = (offsets, terminals, edge_costs=None))]
    fn counts_steiner_trees(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreBatchCounts> {
        let counts =
            self.run_terminals(py, offsets, terminals, edge_costs, |guard, batch, costs| {
                guard.steiner_trees_counts(batch, costs)
            })?;
        CoreBatchCounts::from_counts(py, counts)
    }
}
