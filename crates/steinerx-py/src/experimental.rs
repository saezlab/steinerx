use std::sync::Arc;

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use steinerx::experimental::{GrowthResult, Problem, grow_moats, gw_prune, score, strong_prune};

use crate::arrays::copy_f64_vec;
use crate::errors::{map_growth_err, map_problem_err, map_prune_err, map_score_err};
use crate::graph::CoreGraph;
use crate::results::CoreForest;

/// Native immutable prize-collecting Steiner problem bound to a [`CoreGraph`].
#[pyclass(frozen, name = "Problem", module = "steinerx._core")]
pub(crate) struct CoreProblem {
    inner: Arc<Problem>,
}

#[pymethods]
impl CoreProblem {
    #[staticmethod]
    #[pyo3(signature = (graph, prizes, required_node=None))]
    fn tree(
        graph: &CoreGraph,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
    ) -> PyResult<Self> {
        let prize_vec = copy_f64_vec(prizes);
        let problem =
            Problem::tree(graph.inner_arc(), prize_vec, required_node).map_err(map_problem_err)?;
        Ok(Self {
            inner: Arc::new(problem),
        })
    }

    #[staticmethod]
    fn forest(
        graph: &CoreGraph,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
    ) -> PyResult<Self> {
        let prize_vec = copy_f64_vec(prizes);
        let problem =
            Problem::forest(graph.inner_arc(), prize_vec, num_trees).map_err(map_problem_err)?;
        Ok(Self {
            inner: Arc::new(problem),
        })
    }

    #[getter]
    fn required_node(&self) -> Option<usize> {
        self.inner.required_node()
    }

    #[getter]
    fn num_trees(&self) -> usize {
        self.inner.num_trees()
    }
}

/// Native immutable output of adaptive Goemans-Williamson moat growth.
#[pyclass(frozen, name = "GrowthResult", module = "steinerx._core")]
pub(crate) struct CoreGrowthResult {
    inner: Arc<GrowthResult>,
}

#[pymethods]
impl CoreGrowthResult {
    #[getter]
    fn candidate(&self) -> CoreForest {
        CoreForest::from_growth_candidate(Arc::clone(&self.inner))
    }
}

#[pyfunction]
#[pyo3(name = "grow_moats")]
pub(crate) fn py_grow_moats(py: Python<'_>, problem: &CoreProblem) -> PyResult<CoreGrowthResult> {
    let problem_arc = Arc::clone(&problem.inner);
    let result = py
        .allow_threads(move || grow_moats(&problem_arc))
        .map_err(map_growth_err)?;
    Ok(CoreGrowthResult {
        inner: Arc::new(result),
    })
}

#[pyfunction]
#[pyo3(name = "gw_prune")]
pub(crate) fn py_gw_prune(py: Python<'_>, growth: &CoreGrowthResult) -> PyResult<CoreForest> {
    let growth_arc = Arc::clone(&growth.inner);
    let forest = py
        .allow_threads(move || gw_prune(&growth_arc))
        .map_err(map_prune_err)?;
    Ok(CoreForest::from_forest(forest))
}

#[pyfunction]
#[pyo3(name = "strong_prune")]
pub(crate) fn py_strong_prune(
    py: Python<'_>,
    candidate: &CoreForest,
    problem: &CoreProblem,
) -> PyResult<CoreForest> {
    let candidate_inner = candidate.inner.clone();
    let problem_arc = Arc::clone(&problem.inner);
    let forest = py
        .allow_threads(move || strong_prune(candidate_inner.as_forest(), &problem_arc))
        .map_err(map_prune_err)?;
    Ok(CoreForest::from_forest(forest))
}

#[pyfunction]
#[pyo3(name = "score")]
pub(crate) fn py_score(
    py: Python<'_>,
    selection: &CoreForest,
    problem: &CoreProblem,
) -> PyResult<f64> {
    let selection_inner = selection.inner.clone();
    let problem_arc = Arc::clone(&problem.inner);
    py.allow_threads(move || score(selection_inner.as_forest(), &problem_arc))
        .map_err(map_score_err)
}
