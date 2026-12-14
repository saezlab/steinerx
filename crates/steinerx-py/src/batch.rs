use std::sync::{Arc, Mutex};

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use steinerx::{BatchError, BatchSolver, Pruning, SparsePrizeBatch, TerminalBatch};

use crate::arrays::{copy_f64_2d_flat, copy_f64_vec, copy_usize_vec};
use crate::errors::{map_batch_err, with_locked_gil_released};
use crate::graph::CoreGraph;
use crate::results::{CoreBatchSummary, CoreSolution};
use crate::solver::parse_pruning;

/// Native reusable multi-worker batch solver bound to a shared [`CoreGraph`].
#[pyclass(name = "BatchSolver", module = "steinerx._core")]
pub(crate) struct CoreBatchSolver {
    num_nodes: usize,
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

    fn run_sparse_prizes<T, F>(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        pruning: &str,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(&mut BatchSolver, SparsePrizeBatch<'_>, Pruning) -> Result<T, BatchError> + Send,
    {
        let pruning = parse_pruning(pruning)?;
        let off = copy_usize_vec(offsets, "offsets")?;
        let nds = copy_usize_vec(nodes, "nodes")?;
        let pzs = copy_f64_vec(prizes);
        with_locked_gil_released(
            py,
            &self.inner,
            "batch solver",
            move |guard| {
                let batch = SparsePrizeBatch::new(&off, &nds, &pzs)?;
                op(guard, batch, pruning)
            },
            map_batch_err,
        )
    }

    fn run_dense_prizes<T, F>(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        pruning: &str,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(&mut BatchSolver, &[f64], usize, Pruning) -> Result<T, BatchError> + Send,
    {
        let pruning = parse_pruning(pruning)?;
        let (rows, flat) = self.extract_dense_prizes(prizes)?;
        with_locked_gil_released(
            py,
            &self.inner,
            "batch solver",
            move |guard| op(guard, &flat, rows, pruning),
            map_batch_err,
        )
    }

    fn run_terminals<T, F>(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(&mut BatchSolver, TerminalBatch<'_>) -> Result<T, BatchError> + Send,
    {
        let off = copy_usize_vec(offsets, "offsets")?;
        let terms = copy_usize_vec(terminals, "terminals")?;
        with_locked_gil_released(
            py,
            &self.inner,
            "batch solver",
            move |guard| {
                let batch = TerminalBatch::new(&off, &terms)?;
                op(guard, batch)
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
        let solver = BatchSolver::new(graph.inner_arc(), workers).map_err(map_batch_err)?;
        Ok(Self {
            num_nodes,
            workers,
            inner: Arc::new(Mutex::new(solver)),
        })
    }

    #[getter]
    fn workers(&self) -> usize {
        self.workers
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_node=None, pruning="strong"))]
    fn prize_collecting_trees_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            pruning,
            move |guard, batch, pruning| {
                guard.prize_collecting_trees_sparse(batch, required_node, pruning)
            },
        )?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_node=None, pruning="strong"))]
    fn summarize_trees_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
    ) -> PyResult<CoreBatchSummary> {
        let summary = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            pruning,
            move |guard, batch, pruning| {
                guard.summarize_trees_sparse(batch, required_node, pruning)
            },
        )?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong"))]
    fn prize_collecting_trees_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols =
            self.run_dense_prizes(py, prizes, pruning, move |guard, flat, rows, pruning| {
                guard.prize_collecting_trees_dense(flat, rows, required_node, pruning)
            })?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong"))]
    fn summarize_trees_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
    ) -> PyResult<CoreBatchSummary> {
        let summary =
            self.run_dense_prizes(py, prizes, pruning, move |guard, flat, rows, pruning| {
                guard.summarize_trees_dense(flat, rows, required_node, pruning)
            })?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (offsets, nodes, prizes, num_trees, pruning="strong"))]
    fn prize_collecting_forests_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
        pruning: &str,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            pruning,
            move |guard, batch, pruning| {
                guard.prize_collecting_forests_sparse(batch, num_trees, pruning)
            },
        )?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (offsets, nodes, prizes, num_trees, pruning="strong"))]
    fn summarize_forests_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
        pruning: &str,
    ) -> PyResult<CoreBatchSummary> {
        let summary = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            pruning,
            move |guard, batch, pruning| guard.summarize_forests_sparse(batch, num_trees, pruning),
        )?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong"))]
    fn prize_collecting_forests_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        num_trees: usize,
        pruning: &str,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols =
            self.run_dense_prizes(py, prizes, pruning, move |guard, flat, rows, pruning| {
                guard.prize_collecting_forests_dense(flat, rows, num_trees, pruning)
            })?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong"))]
    fn summarize_forests_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        num_trees: usize,
        pruning: &str,
    ) -> PyResult<CoreBatchSummary> {
        let summary =
            self.run_dense_prizes(py, prizes, pruning, move |guard, flat, rows, pruning| {
                guard.summarize_forests_dense(flat, rows, num_trees, pruning)
            })?;
        Ok(CoreBatchSummary::from_summary(summary))
    }

    fn steiner_trees(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Vec<CoreSolution>> {
        let sols = self.run_terminals(py, offsets, terminals, |guard, batch| {
            guard.steiner_trees(batch)
        })?;
        Ok(CoreSolution::wrap_solutions(sols))
    }

    fn summarize_steiner_trees(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<CoreBatchSummary> {
        let summary = self.run_terminals(py, offsets, terminals, |guard, batch| {
            guard.summarize_steiner_trees(batch)
        })?;
        Ok(CoreBatchSummary::from_summary(summary))
    }
}
