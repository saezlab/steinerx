//! PyO3 + `rust-numpy` extension module (`steinerx._core`).
//!
//! Configured with PyO3 0.23 (`abi3-py311`) and `rust-numpy` 0.23 to target the
//! Python 3.11+ limited API and NumPy 1.26+ / 2.x. All native solver work runs
//! inside `Python::allow_threads` so the GIL is released during computation.

use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple};
use steinerx::{
    BatchError, BatchSolver, BatchSummary, Forest, ForestError, Graph, GraphError, GrowthError,
    GrowthResult, Problem, ProblemError, PruneError, Pruning, ScoreError, ShortestPathError,
    Solution, SolveError, Solver, SparsePrizeBatch, SteinerTreeError, TerminalBatch, grow_moats,
    gw_prune, multi_source_distances, score, solve, steiner_tree, strong_prune,
};

fn map_graph_err(err: GraphError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn map_forest_err(err: ForestError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn map_problem_err(err: ProblemError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn map_growth_err(err: GrowthError) -> PyErr {
    match err {
        GrowthError::NonFinitePrizeSum { .. }
        | GrowthError::NonFiniteMoat { .. }
        | GrowthError::NonFiniteDeactivationTime { .. }
        | GrowthError::NonFiniteEventTime { .. } => PyOverflowError::new_err(err.to_string()),
        GrowthError::NoPendingEvent | GrowthError::CandidateForest(_) => {
            PyValueError::new_err(err.to_string())
        }
    }
}

fn map_prune_err(err: PruneError) -> PyErr {
    match err {
        PruneError::PayoffOverflow(_) => PyOverflowError::new_err(err.to_string()),
        PruneError::GraphMismatch
        | PruneError::ComponentCountMismatch { .. }
        | PruneError::MissingRequiredNode(_) => PyValueError::new_err(err.to_string()),
    }
}

fn map_score_err(err: ScoreError) -> PyErr {
    match err {
        ScoreError::ObjectiveOverflow => PyOverflowError::new_err(err.to_string()),
        ScoreError::GraphMismatch
        | ScoreError::ComponentCountMismatch { .. }
        | ScoreError::MissingRequiredNode(_) => PyValueError::new_err(err.to_string()),
    }
}

fn map_steiner_tree_err(err: SteinerTreeError) -> PyErr {
    match err {
        SteinerTreeError::CostOverflow => PyOverflowError::new_err(err.to_string()),
        SteinerTreeError::EmptyGraph
        | SteinerTreeError::EmptyTerminals
        | SteinerTreeError::TerminalOutOfRange { .. }
        | SteinerTreeError::DisconnectedTerminals => PyValueError::new_err(err.to_string()),
    }
}

fn map_shortest_path_err(err: ShortestPathError) -> PyErr {
    match err {
        ShortestPathError::DistanceOverflow { .. } => PyOverflowError::new_err(err.to_string()),
        ShortestPathError::EmptyGraph
        | ShortestPathError::EmptySources
        | ShortestPathError::SourceOutOfRange { .. }
        | ShortestPathError::TargetOutOfRange { .. }
        | ShortestPathError::InvalidCutoff { .. } => PyValueError::new_err(err.to_string()),
    }
}

fn map_solve_err(err: SolveError) -> PyErr {
    match err {
        SolveError::Problem(e) => map_problem_err(e),
        SolveError::Growth(e) => map_growth_err(e),
        SolveError::Prune(e) => map_prune_err(e),
        SolveError::Score(e) => map_score_err(e),
        SolveError::SteinerTree(e) => map_steiner_tree_err(e),
    }
}

fn map_batch_err(err: BatchError) -> PyErr {
    match &err {
        BatchError::QueryFailed {
            source:
                SolveError::Growth(
                    GrowthError::NonFinitePrizeSum { .. }
                    | GrowthError::NonFiniteMoat { .. }
                    | GrowthError::NonFiniteDeactivationTime { .. }
                    | GrowthError::NonFiniteEventTime { .. },
                )
                | SolveError::Prune(PruneError::PayoffOverflow(_))
                | SolveError::Score(ScoreError::ObjectiveOverflow)
                | SolveError::SteinerTree(SteinerTreeError::CostOverflow),
            ..
        } => PyOverflowError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

fn readonly_f64_array<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let array = PyArray1::from_slice(py, values);
    let kwargs = [("write", false)].into_py_dict(py)?;
    array.call_method("setflags", (), Some(&kwargs))?;
    Ok(array)
}

fn readonly_i64_array<'py>(
    py: Python<'py>,
    values: &[usize],
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        let converted = i64::try_from(v).map_err(|_| {
            PyOverflowError::new_err(format!("index {v} exceeds signed 64-bit integer range"))
        })?;
        out.push(converted);
    }
    let array = PyArray1::from_vec(py, out);
    let kwargs = [("write", false)].into_py_dict(py)?;
    array.call_method("setflags", (), Some(&kwargs))?;
    Ok(array)
}

fn readonly_optional_i64_array<'py>(
    py: Python<'py>,
    values: &[usize],
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        if v == usize::MAX {
            out.push(-1);
        } else {
            let converted = i64::try_from(v).map_err(|_| {
                PyOverflowError::new_err(format!("index {v} exceeds signed 64-bit integer range"))
            })?;
            out.push(converted);
        }
    }
    let array = PyArray1::from_vec(py, out);
    let kwargs = [("write", false)].into_py_dict(py)?;
    array.call_method("setflags", (), Some(&kwargs))?;
    Ok(array)
}

fn copy_f64_vec(array: PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    array
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|_| array.as_array().iter().copied().collect())
}

fn copy_usize_vec(array: PyReadonlyArray1<'_, i64>, name: &str) -> PyResult<Vec<usize>> {
    if let Ok(slice) = array.as_slice() {
        let mut out = Vec::with_capacity(slice.len());
        for (i, &v) in slice.iter().enumerate() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "{name}[{i}] must be nonnegative, got {v}"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    let view = array.as_array();
    let mut out = Vec::with_capacity(view.len());
    for (i, &v) in view.iter().enumerate() {
        if v < 0 {
            return Err(PyValueError::new_err(format!(
                "{name}[{i}] must be nonnegative, got {v}"
            )));
        }
        out.push(v as usize);
    }
    Ok(out)
}

fn copy_edges_vec(edges: PyReadonlyArray2<'_, i64>) -> PyResult<Vec<[usize; 2]>> {
    let shape = edges.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err(format!(
            "edges must have shape (m, 2), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    if let Ok(slice) = edges.as_slice() {
        let mut out = Vec::with_capacity(shape[0]);
        for (i, pair) in slice.chunks_exact(2).enumerate() {
            let u = pair[0];
            let v = pair[1];
            if u < 0 || v < 0 {
                return Err(PyValueError::new_err(format!(
                    "edge {i} has negative endpoint ({u}, {v})"
                )));
            }
            out.push([u as usize, v as usize]);
        }
        return Ok(out);
    }
    let view = edges.as_array();
    let mut out = Vec::with_capacity(shape[0]);
    for i in 0..shape[0] {
        let u = view[[i, 0]];
        let v = view[[i, 1]];
        if u < 0 || v < 0 {
            return Err(PyValueError::new_err(format!(
                "edge {i} has negative endpoint ({u}, {v})"
            )));
        }
        out.push([u as usize, v as usize]);
    }
    Ok(out)
}

#[derive(Clone)]
enum ForestInner {
    Owned(Arc<Forest>),
    GrowthCandidate(Arc<GrowthResult>),
    SolutionForest(Arc<Solution>),
}

impl ForestInner {
    fn as_forest(&self) -> &Forest {
        match self {
            Self::Owned(forest) => forest.as_ref(),
            Self::GrowthCandidate(growth) => growth.candidate(),
            Self::SolutionForest(solution) => solution.forest(),
        }
    }
}

/// Native immutable weighted undirected multigraph.
#[pyclass(frozen, name = "Graph", module = "steinerx._core")]
struct CoreGraph {
    inner: Arc<Graph>,
}

fn extract_nonneg_finite_cost<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyAny>,
    edge_idx: usize,
    real_abc_cache: &mut Option<Bound<'py, PyAny>>,
) -> PyResult<f64> {
    let cost = if let Ok(f) = raw.downcast::<PyFloat>() {
        f.value()
    } else if raw.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "edge {edge_idx} cost must be a real number, got {raw:?}"
        )));
    } else if raw.is_instance_of::<PyInt>() {
        raw.extract::<f64>().map_err(|_| {
            PyValueError::new_err(format!(
                "edge {edge_idx} cost must be finite and nonnegative, got {raw:?}"
            ))
        })?
    } else {
        let real_abc = match real_abc_cache {
            Some(abc) => abc,
            None => {
                let abc = py.import("numbers")?.getattr("Real")?;
                real_abc_cache.insert(abc)
            }
        };
        if !raw.is_instance(real_abc)? {
            return Err(PyValueError::new_err(format!(
                "edge {edge_idx} cost must be a real number, got {raw:?}"
            )));
        }
        raw.extract::<f64>().map_err(|_| {
            PyValueError::new_err(format!(
                "edge {edge_idx} cost must be a real number, got {raw:?}"
            ))
        })?
    };
    if !cost.is_finite() || cost < 0.0 {
        return Err(PyValueError::new_err(format!(
            "edge {edge_idx} cost must be finite and nonnegative, got {cost}"
        )));
    }
    Ok(cost)
}

#[pymethods]
impl CoreGraph {
    #[staticmethod]
    fn from_arrays(
        edges: PyReadonlyArray2<'_, i64>,
        edge_costs: PyReadonlyArray1<'_, f64>,
        num_nodes: usize,
    ) -> PyResult<Self> {
        let endpoints = copy_edges_vec(edges)?;
        let costs = copy_f64_vec(edge_costs);
        let graph = Graph::new(num_nodes, endpoints, costs).map_err(map_graph_err)?;
        Ok(Self {
            inner: Arc::new(graph),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (edges, nodes=None))]
    fn from_labeled_edges<'py>(
        py: Python<'py>,
        edges: &Bound<'py, PyAny>,
        nodes: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Self, Py<PyTuple>, Py<PyDict>)> {
        let label_to_index = PyDict::new(py);
        let initial_nodes = nodes.and_then(|n| n.len().ok()).unwrap_or(0);
        let mut labels: Vec<Py<PyAny>> = Vec::with_capacity(initial_nodes);

        if let Some(nodes_iter) = nodes {
            for item in nodes_iter.try_iter()? {
                let label = item?;
                if label.is_none() {
                    return Err(PyValueError::new_err("None cannot be a vertex label"));
                }
                if label_to_index.get_item(&label)?.is_none() {
                    let idx = labels.len();
                    label_to_index.set_item(&label, idx)?;
                    labels.push(label.unbind());
                }
            }
        }

        let initial_edges = edges.len().unwrap_or(0);
        let mut endpoints: Vec<[usize; 2]> = Vec::with_capacity(initial_edges);
        let mut costs: Vec<f64> = Vec::with_capacity(initial_edges);
        let mut real_abc_cache: Option<Bound<'py, PyAny>> = None;

        for (edge_idx, item_res) in edges.try_iter()?.enumerate() {
            let item = item_res?;
            let (u_label, v_label, raw_cost) = if let Ok(tup) = item.downcast::<PyTuple>() {
                if tup.len() != 3 {
                    return Err(PyValueError::new_err(format!(
                        "edge {edge_idx} must be a (u, v, cost) triple, got {item:?}"
                    )));
                }
                (tup.get_item(0)?, tup.get_item(1)?, tup.get_item(2)?)
            } else if let Ok(lst) = item.downcast::<PyList>() {
                if lst.len() != 3 {
                    return Err(PyValueError::new_err(format!(
                        "edge {edge_idx} must be a (u, v, cost) triple, got {item:?}"
                    )));
                }
                (lst.get_item(0)?, lst.get_item(1)?, lst.get_item(2)?)
            } else {
                return Err(PyValueError::new_err(format!(
                    "edge {edge_idx} must be a (u, v, cost) triple, got {item:?}"
                )));
            };

            if u_label.is_none() || v_label.is_none() {
                return Err(PyValueError::new_err("None cannot be a vertex label"));
            }

            let cost = extract_nonneg_finite_cost(py, &raw_cost, edge_idx, &mut real_abc_cache)?;

            let u_idx = match label_to_index.get_item(&u_label)? {
                Some(existing) => existing.extract::<usize>()?,
                None => {
                    let idx = labels.len();
                    label_to_index.set_item(&u_label, idx)?;
                    labels.push(u_label.unbind());
                    idx
                }
            };
            let v_idx = match label_to_index.get_item(&v_label)? {
                Some(existing) => existing.extract::<usize>()?,
                None => {
                    let idx = labels.len();
                    label_to_index.set_item(&v_label, idx)?;
                    labels.push(v_label.unbind());
                    idx
                }
            };

            endpoints.push([u_idx, v_idx]);
            costs.push(cost);
        }

        let graph = Graph::new(labels.len(), endpoints, costs).map_err(map_graph_err)?;
        let node_labels = PyTuple::new(py, &labels)?.unbind();
        Ok((
            Self {
                inner: Arc::new(graph),
            },
            node_labels,
            label_to_index.unbind(),
        ))
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    fn endpoint(&self, edge_index: usize) -> PyResult<(usize, usize)> {
        let &[u, v] = self.inner.endpoints().get(edge_index).ok_or_else(|| {
            PyIndexError::new_err(format!("edge index {edge_index} out of range"))
        })?;
        Ok((u, v))
    }

    fn edge_cost(&self, edge_index: usize) -> PyResult<f64> {
        self.inner
            .edge_costs()
            .get(edge_index)
            .copied()
            .ok_or_else(|| PyIndexError::new_err(format!("edge index {edge_index} out of range")))
    }

    fn edge_triple(&self, edge_index: usize) -> PyResult<(usize, usize, f64)> {
        let &[u, v] = self.inner.endpoints().get(edge_index).ok_or_else(|| {
            PyIndexError::new_err(format!("edge index {edge_index} out of range"))
        })?;
        let cost = self.inner.edge_costs()[edge_index];
        Ok((u, v, cost))
    }
}

/// Native validated acyclic vertex/edge selection into a [`CoreGraph`].
#[pyclass(frozen, name = "Forest", module = "steinerx._core")]
struct CoreForest {
    inner: ForestInner,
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
        let forest = Forest::new(Arc::clone(&graph.inner), nodes, edges).map_err(map_forest_err)?;
        Ok(Self {
            inner: ForestInner::Owned(Arc::new(forest)),
        })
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
struct CoreSolution {
    inner: Arc<Solution>,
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

/// Native immutable prize-collecting Steiner problem bound to a [`CoreGraph`].
#[pyclass(frozen, name = "Problem", module = "steinerx._core")]
struct CoreProblem {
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
        let problem = Problem::tree(Arc::clone(&graph.inner), prize_vec, required_node)
            .map_err(map_problem_err)?;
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
        let problem = Problem::forest(Arc::clone(&graph.inner), prize_vec, num_trees)
            .map_err(map_problem_err)?;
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
struct CoreGrowthResult {
    inner: Arc<GrowthResult>,
}

#[pymethods]
impl CoreGrowthResult {
    #[getter]
    fn candidate(&self) -> CoreForest {
        CoreForest {
            inner: ForestInner::GrowthCandidate(Arc::clone(&self.inner)),
        }
    }
}

#[pyfunction]
#[pyo3(name = "grow_moats")]
fn py_grow_moats(py: Python<'_>, problem: &CoreProblem) -> PyResult<CoreGrowthResult> {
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
fn py_gw_prune(py: Python<'_>, growth: &CoreGrowthResult) -> PyResult<CoreForest> {
    let growth_arc = Arc::clone(&growth.inner);
    let forest = py
        .allow_threads(move || gw_prune(&growth_arc))
        .map_err(map_prune_err)?;
    Ok(CoreForest {
        inner: ForestInner::Owned(Arc::new(forest)),
    })
}

#[pyfunction]
#[pyo3(name = "strong_prune")]
fn py_strong_prune(
    py: Python<'_>,
    candidate: &CoreForest,
    problem: &CoreProblem,
) -> PyResult<CoreForest> {
    let candidate_inner = candidate.inner.clone();
    let problem_arc = Arc::clone(&problem.inner);
    let forest = py
        .allow_threads(move || strong_prune(candidate_inner.as_forest(), &problem_arc))
        .map_err(map_prune_err)?;
    Ok(CoreForest {
        inner: ForestInner::Owned(Arc::new(forest)),
    })
}

#[pyfunction]
#[pyo3(name = "score")]
fn py_score(py: Python<'_>, selection: &CoreForest, problem: &CoreProblem) -> PyResult<f64> {
    let selection_inner = selection.inner.clone();
    let problem_arc = Arc::clone(&problem.inner);
    py.allow_threads(move || score(selection_inner.as_forest(), &problem_arc))
        .map_err(map_score_err)
}

fn parse_pruning(pruning: &str) -> PyResult<Pruning> {
    match pruning {
        "strong" => Ok(Pruning::Strong),
        "gw" => Ok(Pruning::Gw),
        other => Err(PyValueError::new_err(format!(
            "pruning must be 'strong' or 'gw', got {other:?}"
        ))),
    }
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_tree",
    signature = (graph, prizes, required_node=None, pruning="strong")
)]
fn py_prize_collecting_tree(
    py: Python<'_>,
    graph: &CoreGraph,
    prizes: PyReadonlyArray1<'_, f64>,
    required_node: Option<usize>,
    pruning: &str,
) -> PyResult<CoreSolution> {
    let pruning = parse_pruning(pruning)?;
    let graph_arc = Arc::clone(&graph.inner);
    let prize_vec = copy_f64_vec(prizes);
    let solution = py
        .allow_threads(move || {
            let problem = Problem::tree(graph_arc, prize_vec, required_node)?;
            solve(&problem, pruning)
        })
        .map_err(map_solve_err)?;
    Ok(CoreSolution {
        inner: Arc::new(solution),
    })
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_tree_sparse",
    signature = (graph, prizes, required_node=None, pruning="strong")
)]
fn py_prize_collecting_tree_sparse(
    py: Python<'_>,
    graph: &CoreGraph,
    prizes: Vec<(usize, f64)>,
    required_node: Option<usize>,
    pruning: &str,
) -> PyResult<CoreSolution> {
    let pruning = parse_pruning(pruning)?;
    let graph_arc = Arc::clone(&graph.inner);
    let solution = py
        .allow_threads(move || {
            let mut solver = Solver::new(graph_arc);
            solver.prize_collecting_tree_sparse(&prizes, required_node, pruning)
        })
        .map_err(map_solve_err)?;
    Ok(CoreSolution {
        inner: Arc::new(solution),
    })
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_forest",
    signature = (graph, prizes, num_trees, pruning="strong")
)]
fn py_prize_collecting_forest(
    py: Python<'_>,
    graph: &CoreGraph,
    prizes: PyReadonlyArray1<'_, f64>,
    num_trees: usize,
    pruning: &str,
) -> PyResult<CoreSolution> {
    let pruning = parse_pruning(pruning)?;
    let graph_arc = Arc::clone(&graph.inner);
    let prize_vec = copy_f64_vec(prizes);
    let solution = py
        .allow_threads(move || {
            let problem = Problem::forest(graph_arc, prize_vec, num_trees)?;
            solve(&problem, pruning)
        })
        .map_err(map_solve_err)?;
    Ok(CoreSolution {
        inner: Arc::new(solution),
    })
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_forest_sparse",
    signature = (graph, prizes, num_trees, pruning="strong")
)]
fn py_prize_collecting_forest_sparse(
    py: Python<'_>,
    graph: &CoreGraph,
    prizes: Vec<(usize, f64)>,
    num_trees: usize,
    pruning: &str,
) -> PyResult<CoreSolution> {
    let pruning = parse_pruning(pruning)?;
    let graph_arc = Arc::clone(&graph.inner);
    let solution = py
        .allow_threads(move || {
            let mut solver = Solver::new(graph_arc);
            solver.prize_collecting_forest_sparse(&prizes, num_trees, pruning)
        })
        .map_err(map_solve_err)?;
    Ok(CoreSolution {
        inner: Arc::new(solution),
    })
}

#[pyfunction]
#[pyo3(name = "steiner_tree")]
fn py_steiner_tree(
    py: Python<'_>,
    graph: &CoreGraph,
    terminals: PyReadonlyArray1<'_, i64>,
) -> PyResult<CoreSolution> {
    let terms = copy_usize_vec(terminals, "terminals")?;
    let graph_arc = Arc::clone(&graph.inner);
    let solution = py
        .allow_threads(move || steiner_tree(graph_arc, &terms))
        .map_err(map_steiner_tree_err)?;
    Ok(CoreSolution {
        inner: Arc::new(solution),
    })
}

#[pyfunction]
#[pyo3(
    name = "multi_source_distances",
    signature = (graph, sources, targets=None, cutoff=None)
)]
fn py_multi_source_distances<'py>(
    py: Python<'py>,
    graph: &CoreGraph,
    sources: PyReadonlyArray1<'_, i64>,
    targets: Option<PyReadonlyArray1<'_, i64>>,
    cutoff: Option<f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let src = copy_usize_vec(sources, "sources")?;
    let tgts = match targets {
        Some(arr) => Some(copy_usize_vec(arr, "targets")?),
        None => None,
    };
    let graph_arc = Arc::clone(&graph.inner);
    let result = py
        .allow_threads(move || multi_source_distances(&graph_arc, &src, tgts.as_deref(), cutoff))
        .map_err(map_shortest_path_err)?;
    let distances = readonly_f64_array(py, result.distances())?;
    let nearest = readonly_optional_i64_array(py, result.nearest_sources_raw())?;
    Ok((distances, nearest))
}

enum ExtractedPrizes {
    Dense(Vec<f64>),
    Sparse(Vec<(usize, f64)>),
}

fn extract_dense_or_sparse_prizes(
    array: PyReadonlyArray1<'_, f64>,
    num_nodes: usize,
) -> PyResult<ExtractedPrizes> {
    if let Ok(slice) = array.as_slice() {
        if slice.len() != num_nodes {
            return Err(map_problem_err(ProblemError::PrizeLengthMismatch {
                num_nodes,
                num_prizes: slice.len(),
            }));
        }
        let sparse_limit = num_nodes / 4;
        let mut sparse = Vec::new();
        for (node_index, &val) in slice.iter().enumerate() {
            if !val.is_finite() || val < 0.0 {
                return Err(map_problem_err(ProblemError::InvalidPrize {
                    node_index,
                    prize: val,
                }));
            }
            if val > 0.0 {
                if sparse.len() >= sparse_limit {
                    return Ok(ExtractedPrizes::Dense(slice.to_vec()));
                }
                sparse.push((node_index, val));
            }
        }
        return Ok(ExtractedPrizes::Sparse(sparse));
    }
    Ok(ExtractedPrizes::Dense(
        array.as_array().iter().copied().collect(),
    ))
}

/// Native reusable solver workspace bound to a shared [`CoreGraph`].
#[pyclass(name = "Solver", module = "steinerx._core")]
struct CoreSolver {
    num_nodes: usize,
    inner: Arc<Mutex<Solver>>,
}

#[pymethods]
impl CoreSolver {
    #[new]
    fn new(graph: &CoreGraph) -> Self {
        let num_nodes = graph.inner.num_nodes();
        let solver = Solver::new(Arc::clone(&graph.inner));
        Self {
            num_nodes,
            inner: Arc::new(Mutex::new(solver)),
        }
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong"))]
    fn prize_collecting_tree(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
    ) -> PyResult<CoreSolution> {
        let pruning = parse_pruning(pruning)?;
        let extracted = extract_dense_or_sparse_prizes(prizes, self.num_nodes)?;
        let solver_arc = Arc::clone(&self.inner);
        let solution = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("solver mutex poisoned");
                match extracted {
                    ExtractedPrizes::Sparse(entries) => {
                        guard.prize_collecting_tree_sparse(&entries, required_node, pruning)
                    }
                    ExtractedPrizes::Dense(dense) => {
                        guard.prize_collecting_tree(&dense, required_node, pruning)
                    }
                }
            })
            .map_err(map_solve_err)?;
        Ok(CoreSolution {
            inner: Arc::new(solution),
        })
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong"))]
    fn prize_collecting_tree_sparse(
        &self,
        py: Python<'_>,
        prizes: Vec<(usize, f64)>,
        required_node: Option<usize>,
        pruning: &str,
    ) -> PyResult<CoreSolution> {
        let pruning = parse_pruning(pruning)?;
        let solver_arc = Arc::clone(&self.inner);
        let solution = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("solver mutex poisoned");
                guard.prize_collecting_tree_sparse(&prizes, required_node, pruning)
            })
            .map_err(map_solve_err)?;
        Ok(CoreSolution {
            inner: Arc::new(solution),
        })
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong"))]
    fn prize_collecting_forest(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
        pruning: &str,
    ) -> PyResult<CoreSolution> {
        let pruning = parse_pruning(pruning)?;
        let extracted = extract_dense_or_sparse_prizes(prizes, self.num_nodes)?;
        let solver_arc = Arc::clone(&self.inner);
        let solution = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("solver mutex poisoned");
                match extracted {
                    ExtractedPrizes::Sparse(entries) => {
                        guard.prize_collecting_forest_sparse(&entries, num_trees, pruning)
                    }
                    ExtractedPrizes::Dense(dense) => {
                        guard.prize_collecting_forest(&dense, num_trees, pruning)
                    }
                }
            })
            .map_err(map_solve_err)?;
        Ok(CoreSolution {
            inner: Arc::new(solution),
        })
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong"))]
    fn prize_collecting_forest_sparse(
        &self,
        py: Python<'_>,
        prizes: Vec<(usize, f64)>,
        num_trees: usize,
        pruning: &str,
    ) -> PyResult<CoreSolution> {
        let pruning = parse_pruning(pruning)?;
        let solver_arc = Arc::clone(&self.inner);
        let solution = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("solver mutex poisoned");
                guard.prize_collecting_forest_sparse(&prizes, num_trees, pruning)
            })
            .map_err(map_solve_err)?;
        Ok(CoreSolution {
            inner: Arc::new(solution),
        })
    }

    fn steiner_tree(
        &self,
        py: Python<'_>,
        terminals: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<CoreSolution> {
        let terms = copy_usize_vec(terminals, "terminals")?;
        let solver_arc = Arc::clone(&self.inner);
        let solution = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("solver mutex poisoned");
                guard.steiner_tree(&terms)
            })
            .map_err(map_steiner_tree_err)?;
        Ok(CoreSolution {
            inner: Arc::new(solution),
        })
    }

    #[pyo3(signature = (sources, targets=None, cutoff=None))]
    fn multi_source_distances<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'_, i64>,
        targets: Option<PyReadonlyArray1<'_, i64>>,
        cutoff: Option<f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
        let src = copy_usize_vec(sources, "sources")?;
        let tgts = match targets {
            Some(arr) => Some(copy_usize_vec(arr, "targets")?),
            None => None,
        };
        let solver_arc = Arc::clone(&self.inner);
        let result = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("solver mutex poisoned");
                guard.multi_source_distances(&src, tgts.as_deref(), cutoff)
            })
            .map_err(map_shortest_path_err)?;
        let distances = readonly_f64_array(py, result.distances())?;
        let nearest = readonly_optional_i64_array(py, result.nearest_sources_raw())?;
        Ok((distances, nearest))
    }
}

fn copy_f64_2d_flat(array: PyReadonlyArray2<'_, f64>) -> (usize, usize, Vec<f64>) {
    let shape = array.shape();
    let rows = shape[0];
    let cols = shape[1];
    let flat = array
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|_| array.as_array().iter().copied().collect());
    (rows, cols, flat)
}

/// Native aggregated statistics returned by [`CoreBatchSolver`] when `return_solution=False`.
#[pyclass(frozen, name = "BatchSummary", module = "steinerx._core")]
struct CoreBatchSummary {
    inner: BatchSummary,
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

/// Native reusable multi-worker batch solver bound to a shared [`CoreGraph`].
#[pyclass(name = "BatchSolver", module = "steinerx._core")]
struct CoreBatchSolver {
    num_nodes: usize,
    workers: usize,
    inner: Arc<Mutex<BatchSolver>>,
}

#[pymethods]
impl CoreBatchSolver {
    #[new]
    #[pyo3(signature = (graph, workers=1))]
    fn new(graph: &CoreGraph, workers: usize) -> PyResult<Self> {
        let num_nodes = graph.inner.num_nodes();
        let solver = BatchSolver::new(Arc::clone(&graph.inner), workers).map_err(map_batch_err)?;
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
        let pruning = parse_pruning(pruning)?;
        let off = copy_usize_vec(offsets, "offsets")?;
        let nds = copy_usize_vec(nodes, "nodes")?;
        let pzs = copy_f64_vec(prizes);
        let solver_arc = Arc::clone(&self.inner);
        let sols = py
            .allow_threads(move || {
                let batch = SparsePrizeBatch::new(&off, &nds, &pzs)?;
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.prize_collecting_trees_sparse(batch, required_node, pruning)
            })
            .map_err(map_batch_err)?;
        Ok(sols
            .into_iter()
            .map(|s| CoreSolution { inner: Arc::new(s) })
            .collect())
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
        let pruning = parse_pruning(pruning)?;
        let off = copy_usize_vec(offsets, "offsets")?;
        let nds = copy_usize_vec(nodes, "nodes")?;
        let pzs = copy_f64_vec(prizes);
        let solver_arc = Arc::clone(&self.inner);
        let summary = py
            .allow_threads(move || {
                let batch = SparsePrizeBatch::new(&off, &nds, &pzs)?;
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.summarize_trees_sparse(batch, required_node, pruning)
            })
            .map_err(map_batch_err)?;
        Ok(CoreBatchSummary { inner: summary })
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong"))]
    fn prize_collecting_trees_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
    ) -> PyResult<Vec<CoreSolution>> {
        let pruning = parse_pruning(pruning)?;
        let (rows, cols, flat) = copy_f64_2d_flat(prizes);
        if cols != self.num_nodes {
            return Err(PyValueError::new_err(format!(
                "received prize matrix with {cols} columns for {} vertices",
                self.num_nodes
            )));
        }
        let solver_arc = Arc::clone(&self.inner);
        let sols = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.prize_collecting_trees_dense(&flat, rows, required_node, pruning)
            })
            .map_err(map_batch_err)?;
        Ok(sols
            .into_iter()
            .map(|s| CoreSolution { inner: Arc::new(s) })
            .collect())
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong"))]
    fn summarize_trees_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
    ) -> PyResult<CoreBatchSummary> {
        let pruning = parse_pruning(pruning)?;
        let (rows, cols, flat) = copy_f64_2d_flat(prizes);
        if cols != self.num_nodes {
            return Err(PyValueError::new_err(format!(
                "received prize matrix with {cols} columns for {} vertices",
                self.num_nodes
            )));
        }
        let solver_arc = Arc::clone(&self.inner);
        let summary = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.summarize_trees_dense(&flat, rows, required_node, pruning)
            })
            .map_err(map_batch_err)?;
        Ok(CoreBatchSummary { inner: summary })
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
        let pruning = parse_pruning(pruning)?;
        let off = copy_usize_vec(offsets, "offsets")?;
        let nds = copy_usize_vec(nodes, "nodes")?;
        let pzs = copy_f64_vec(prizes);
        let solver_arc = Arc::clone(&self.inner);
        let sols = py
            .allow_threads(move || {
                let batch = SparsePrizeBatch::new(&off, &nds, &pzs)?;
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.prize_collecting_forests_sparse(batch, num_trees, pruning)
            })
            .map_err(map_batch_err)?;
        Ok(sols
            .into_iter()
            .map(|s| CoreSolution { inner: Arc::new(s) })
            .collect())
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
        let pruning = parse_pruning(pruning)?;
        let off = copy_usize_vec(offsets, "offsets")?;
        let nds = copy_usize_vec(nodes, "nodes")?;
        let pzs = copy_f64_vec(prizes);
        let solver_arc = Arc::clone(&self.inner);
        let summary = py
            .allow_threads(move || {
                let batch = SparsePrizeBatch::new(&off, &nds, &pzs)?;
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.summarize_forests_sparse(batch, num_trees, pruning)
            })
            .map_err(map_batch_err)?;
        Ok(CoreBatchSummary { inner: summary })
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong"))]
    fn prize_collecting_forests_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        num_trees: usize,
        pruning: &str,
    ) -> PyResult<Vec<CoreSolution>> {
        let pruning = parse_pruning(pruning)?;
        let (rows, cols, flat) = copy_f64_2d_flat(prizes);
        if cols != self.num_nodes {
            return Err(PyValueError::new_err(format!(
                "received prize matrix with {cols} columns for {} vertices",
                self.num_nodes
            )));
        }
        let solver_arc = Arc::clone(&self.inner);
        let sols = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.prize_collecting_forests_dense(&flat, rows, num_trees, pruning)
            })
            .map_err(map_batch_err)?;
        Ok(sols
            .into_iter()
            .map(|s| CoreSolution { inner: Arc::new(s) })
            .collect())
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong"))]
    fn summarize_forests_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        num_trees: usize,
        pruning: &str,
    ) -> PyResult<CoreBatchSummary> {
        let pruning = parse_pruning(pruning)?;
        let (rows, cols, flat) = copy_f64_2d_flat(prizes);
        if cols != self.num_nodes {
            return Err(PyValueError::new_err(format!(
                "received prize matrix with {cols} columns for {} vertices",
                self.num_nodes
            )));
        }
        let solver_arc = Arc::clone(&self.inner);
        let summary = py
            .allow_threads(move || {
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.summarize_forests_dense(&flat, rows, num_trees, pruning)
            })
            .map_err(map_batch_err)?;
        Ok(CoreBatchSummary { inner: summary })
    }

    fn steiner_trees(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Vec<CoreSolution>> {
        let off = copy_usize_vec(offsets, "offsets")?;
        let terms = copy_usize_vec(terminals, "terminals")?;
        let solver_arc = Arc::clone(&self.inner);
        let sols = py
            .allow_threads(move || {
                let batch = TerminalBatch::new(&off, &terms)?;
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.steiner_trees(batch)
            })
            .map_err(map_batch_err)?;
        Ok(sols
            .into_iter()
            .map(|s| CoreSolution { inner: Arc::new(s) })
            .collect())
    }

    fn summarize_steiner_trees(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<CoreBatchSummary> {
        let off = copy_usize_vec(offsets, "offsets")?;
        let terms = copy_usize_vec(terminals, "terminals")?;
        let solver_arc = Arc::clone(&self.inner);
        let summary = py
            .allow_threads(move || {
                let batch = TerminalBatch::new(&off, &terms)?;
                let mut guard = solver_arc.lock().expect("batch solver mutex poisoned");
                guard.summarize_steiner_trees(batch)
            })
            .map_err(map_batch_err)?;
        Ok(CoreBatchSummary { inner: summary })
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CoreGraph>()?;
    m.add_class::<CoreForest>()?;
    m.add_class::<CoreSolution>()?;
    m.add_class::<CoreSolver>()?;
    m.add_class::<CoreBatchSummary>()?;
    m.add_class::<CoreBatchSolver>()?;
    m.add_class::<CoreProblem>()?;
    m.add_class::<CoreGrowthResult>()?;
    m.add_function(wrap_pyfunction!(py_grow_moats, m)?)?;
    m.add_function(wrap_pyfunction!(py_gw_prune, m)?)?;
    m.add_function(wrap_pyfunction!(py_strong_prune, m)?)?;
    m.add_function(wrap_pyfunction!(py_score, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_tree, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_tree_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_forest, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_forest_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(py_steiner_tree, m)?)?;
    m.add_function(wrap_pyfunction!(py_multi_source_distances, m)?)?;
    Ok(())
}
