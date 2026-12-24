use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use steinerx::experimental::GrowthResult;
use steinerx::{BatchCounts, BatchMasks, BatchSummary, Forest, MultiSourceDistances, Solution};

use crate::arrays::{
    copy_usize_vec, readonly_f64_array, readonly_f64_vec, readonly_i64_array,
    readonly_optional_i64_array, readonly_u8_matrix, readonly_u32_vec,
};
use crate::errors::map_forest_err;
use crate::graph::CoreGraph;

pub(crate) type DistanceArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);

pub(crate) fn distance_arrays<'py>(
    py: Python<'py>,
    result: &MultiSourceDistances,
) -> PyResult<DistanceArrays<'py>> {
    let distances = readonly_f64_array(py, result.distances())?;
    let nearest = readonly_optional_i64_array(py, result.nearest_sources_raw())?;
    Ok((distances, nearest))
}

#[derive(Clone)]
pub(crate) enum ForestInner {
    Owned(Arc<Forest>),
    GrowthCandidate(Arc<GrowthResult>),
    SolutionForest(Arc<Solution>),
}

impl ForestInner {
    pub(crate) fn as_forest(&self) -> &Forest {
        match self {
            Self::Owned(forest) => forest.as_ref(),
            Self::GrowthCandidate(growth) => growth.candidate(),
            Self::SolutionForest(solution) => solution.forest(),
        }
    }
}

/// Native validated acyclic vertex/edge selection into a [`CoreGraph`].
#[pyclass(frozen, name = "Forest", module = "steinerx._core")]
pub(crate) struct CoreForest {
    pub(crate) inner: ForestInner,
}

impl CoreForest {
    pub(crate) fn from_forest(forest: Forest) -> Self {
        Self {
            inner: ForestInner::Owned(Arc::new(forest)),
        }
    }

    pub(crate) fn from_growth_candidate(growth: Arc<GrowthResult>) -> Self {
        Self {
            inner: ForestInner::GrowthCandidate(growth),
        }
    }
}

#[pymethods]
impl CoreForest {
    #[staticmethod]
    fn from_indices(
        graph: &CoreGraph,
        node_indices: PyReadonlyArray1<'_, i64>,
        edge_indices: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Self> {
        let nodes = copy_usize_vec(node_indices, "node_indices")?;
        let edges = copy_usize_vec(edge_indices, "edge_indices")?;
        let forest = Forest::new(graph.inner_arc(), nodes, edges).map_err(map_forest_err)?;
        Ok(Self::from_forest(forest))
    }

    #[getter]
    fn node_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.as_forest().node_indices())
    }

    #[getter]
    fn edge_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.as_forest().edge_indices())
    }

    #[getter]
    fn num_components(&self) -> usize {
        self.inner.as_forest().num_components()
    }
}

/// Native result of a high-level prize-collecting Steiner solve.
#[pyclass(frozen, name = "Solution", module = "steinerx._core")]
pub(crate) struct CoreSolution {
    inner: Arc<Solution>,
}

impl CoreSolution {
    pub(crate) fn from_solution(solution: Solution) -> Self {
        Self {
            inner: Arc::new(solution),
        }
    }

    pub(crate) fn wrap_solutions(solutions: Vec<Solution>) -> Vec<Self> {
        solutions.into_iter().map(Self::from_solution).collect()
    }
}

#[pymethods]
impl CoreSolution {
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective()
    }

    #[getter]
    fn forest(&self) -> CoreForest {
        CoreForest {
            inner: ForestInner::SolutionForest(Arc::clone(&self.inner)),
        }
    }

    #[getter]
    fn node_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.node_indices())
    }

    #[getter]
    fn edge_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.edge_indices())
    }

    #[getter]
    fn num_components(&self) -> usize {
        self.inner.num_components()
    }
}

/// Native aggregated statistics returned by [`crate::batch::CoreBatchSolver`] when `return_solution=False`.
#[pyclass(frozen, name = "BatchSummary", module = "steinerx._core")]
pub(crate) struct CoreBatchSummary {
    inner: BatchSummary,
}

impl CoreBatchSummary {
    pub(crate) fn from_summary(summary: BatchSummary) -> Self {
        Self { inner: summary }
    }
}

#[pymethods]
impl CoreBatchSummary {
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn objectives<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        readonly_f64_array(py, self.inner.objectives())
    }

    #[getter]
    fn node_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.node_counts())
    }

    #[getter]
    fn edge_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.edge_counts())
    }

    #[getter]
    fn component_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.component_counts())
    }
}

/// Native dense binary indicator masks returned by [`crate::batch::CoreBatchSolver`].
#[pyclass(frozen, name = "BatchMasks", module = "steinerx._core")]
pub(crate) struct CoreBatchMasks {
    len: usize,
    node_mask: Py<PyArray2<u8>>,
    edge_mask: Py<PyArray2<u8>>,
    objectives: Py<PyArray1<f64>>,
    component_counts: Py<PyArray1<i64>>,
}

impl CoreBatchMasks {
    pub(crate) fn from_masks(py: Python<'_>, masks: BatchMasks) -> PyResult<Self> {
        let len = masks.len();
        let num_nodes = masks.num_nodes();
        let num_edges = masks.num_edges();
        let (node_vec, edge_vec, obj_vec, comp_vec) = masks.into_parts();
        let node_mask = readonly_u8_matrix(py, node_vec, len, num_nodes)?.unbind();
        let edge_mask = readonly_u8_matrix(py, edge_vec, len, num_edges)?.unbind();
        let objectives = readonly_f64_vec(py, obj_vec)?.unbind();
        let component_counts = readonly_i64_array(py, &comp_vec)?.unbind();
        Ok(Self {
            len,
            node_mask,
            edge_mask,
            objectives,
            component_counts,
        })
    }
}

#[pymethods]
impl CoreBatchMasks {
    fn __len__(&self) -> usize {
        self.len
    }

    #[getter]
    fn node_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        self.node_mask.bind(py).clone()
    }

    #[getter]
    fn edge_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        self.edge_mask.bind(py).clone()
    }

    #[getter]
    fn objectives<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.objectives.bind(py).clone()
    }

    #[getter]
    fn component_counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.component_counts.bind(py).clone()
    }
}

/// Native streaming per-vertex and per-edge selection counts returned by
/// [`crate::batch::CoreBatchSolver`].
#[pyclass(frozen, name = "BatchCounts", module = "steinerx._core")]
pub(crate) struct CoreBatchCounts {
    len: usize,
    node_counts: Py<PyArray1<u32>>,
    edge_counts: Py<PyArray1<u32>>,
    objectives: Py<PyArray1<f64>>,
    component_counts: Py<PyArray1<i64>>,
}

impl CoreBatchCounts {
    pub(crate) fn from_counts(py: Python<'_>, counts: BatchCounts) -> PyResult<Self> {
        let len = counts.len();
        let (node_vec, edge_vec, obj_vec, comp_vec) = counts.into_parts();
        let node_counts = readonly_u32_vec(py, node_vec)?.unbind();
        let edge_counts = readonly_u32_vec(py, edge_vec)?.unbind();
        let objectives = readonly_f64_vec(py, obj_vec)?.unbind();
        let component_counts = readonly_i64_array(py, &comp_vec)?.unbind();
        Ok(Self {
            len,
            node_counts,
            edge_counts,
            objectives,
            component_counts,
        })
    }
}

#[pymethods]
impl CoreBatchCounts {
    fn __len__(&self) -> usize {
        self.len
    }

    #[getter]
    fn node_counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.node_counts.bind(py).clone()
    }

    #[getter]
    fn edge_counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.edge_counts.bind(py).clone()
    }

    #[getter]
    fn objectives<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.objectives.bind(py).clone()
    }

    #[getter]
    fn component_counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.component_counts.bind(py).clone()
    }
}
