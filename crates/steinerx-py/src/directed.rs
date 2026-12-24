use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use steinerx::experimental::{
    DirectedProblem, DualAscentResult, directed_strong_prune, dual_ascent, extract_arborescence,
    score_directed, solve_directed_with_options,
};
use steinerx::{
    Arborescence, DiBatchSolver, DiGraph, DiSolver, DirectedBatchCounts, DirectedBatchError,
    DirectedBatchMasks, DirectedBatchSummary, DirectedSolution, DirectedSolveOptions, EdgeCosts,
    Extractor, Orientation, RootSpec, SparsePrizeBatch, TerminalBatch,
    directed_multi_source_distances,
};

use crate::arrays::{
    ExtractedPrizes, copy_edges_vec, copy_f64_2d_flat, copy_f64_vec, copy_usize_vec,
    extract_batch_edge_costs, extract_dense_or_sparse_prizes, readonly_f64_array, readonly_f64_vec,
    readonly_i64_array, readonly_u8_matrix, readonly_u32_vec,
};
use crate::errors::{
    map_arborescence_err, map_batch_err, map_directed_batch_err, map_directed_problem_err,
    map_directed_prune_err, map_directed_score_err, map_directed_solve_err, map_dual_ascent_err,
    map_extract_err, map_graph_err, map_shortest_path_err, with_locked_gil_released,
};
use crate::graph::{CoreGraph, extract_nonneg_finite_cost, intern_label};
use crate::results::{DistanceArrays, distance_arrays};

pub(crate) fn parse_orientation(orientation: &str) -> PyResult<Orientation> {
    match orientation {
        "out" => Ok(Orientation::Out),
        "in" => Ok(Orientation::In),
        other => Err(PyValueError::new_err(format!(
            "orientation must be 'out' or 'in', got {other:?}"
        ))),
    }
}

pub(crate) fn format_orientation(orientation: Orientation) -> &'static str {
    match orientation {
        Orientation::Out => "out",
        Orientation::In => "in",
    }
}

pub(crate) fn parse_extractor(extractor: &str) -> PyResult<Extractor> {
    match extractor {
        "reverse_sph" => Ok(Extractor::ReverseSph),
        "edmonds" => Ok(Extractor::Edmonds),
        "shortest_path" => Ok(Extractor::ShortestPath),
        "best" => Ok(Extractor::Best),
        other => Err(PyValueError::new_err(format!(
            "extractor must be 'reverse_sph', 'edmonds', 'shortest_path', or 'best', got {other:?}"
        ))),
    }
}

fn parse_root_spec(
    root: Option<usize>,
    candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<RootSpec> {
    match (root, candidate_roots) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "root and candidate_roots are mutually exclusive",
        )),
        (Some(r), None) => Ok(RootSpec::Fixed(r)),
        (None, Some(cands)) => Ok(RootSpec::Candidates(copy_usize_vec(
            cands,
            "candidate_roots",
        )?)),
        (None, None) => Ok(RootSpec::Any),
    }
}

fn build_options(extractor: &str, top_k_roots: Option<usize>) -> PyResult<DirectedSolveOptions> {
    let ext = parse_extractor(extractor)?;
    if top_k_roots == Some(0) {
        return Err(PyValueError::new_err(
            "top_k_roots must be a positive integer or None",
        ));
    }
    Ok(DirectedSolveOptions::default()
        .with_extractor(ext)
        .with_top_k_roots(top_k_roots))
}

/// Native immutable weighted directed multigraph.
#[pyclass(frozen, name = "DiGraph", module = "steinerx._core")]
pub(crate) struct CoreDiGraph {
    inner: Arc<DiGraph>,
}

impl CoreDiGraph {
    pub(crate) fn inner_arc(&self) -> Arc<DiGraph> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl CoreDiGraph {
    #[staticmethod]
    fn from_arrays(
        edges: PyReadonlyArray2<'_, i64>,
        edge_costs: PyReadonlyArray1<'_, f64>,
        num_nodes: usize,
    ) -> PyResult<Self> {
        let endpoints = copy_edges_vec(edges)?;
        let costs = copy_f64_vec(edge_costs);
        let digraph = DiGraph::new(num_nodes, endpoints, costs).map_err(map_graph_err)?;
        Ok(Self {
            inner: Arc::new(digraph),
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
                let _ = intern_label(label, &label_to_index, &mut labels)?;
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
            let u_idx = intern_label(u_label, &label_to_index, &mut labels)?;
            let v_idx = intern_label(v_label, &label_to_index, &mut labels)?;

            endpoints.push([u_idx, v_idx]);
            costs.push(cost);
        }

        let digraph = DiGraph::new(labels.len(), endpoints, costs).map_err(map_graph_err)?;
        let node_labels = PyTuple::new(py, &labels)?.unbind();
        Ok((
            Self {
                inner: Arc::new(digraph),
            },
            node_labels,
            label_to_index.unbind(),
        ))
    }

    #[staticmethod]
    fn from_undirected<'py>(
        py: Python<'py>,
        graph: &CoreGraph,
    ) -> PyResult<(Self, Bound<'py, PyArray1<i64>>)> {
        let graph_arc = graph.inner_arc();
        let (digraph, src_ids) = py.allow_threads(move || DiGraph::from_undirected(&graph_arc));
        let src_arr = readonly_i64_array(py, &src_ids)?;
        Ok((
            Self {
                inner: Arc::new(digraph),
            },
            src_arr,
        ))
    }

    #[getter]
    pub(crate) fn num_nodes(&self) -> usize {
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

    fn out_degree(&self, node: usize) -> PyResult<usize> {
        if node >= self.inner.num_nodes() {
            return Err(PyIndexError::new_err(format!(
                "node index {node} out of range"
            )));
        }
        Ok(self.inner.out_degree(node))
    }

    fn in_degree(&self, node: usize) -> PyResult<usize> {
        if node >= self.inner.num_nodes() {
            return Err(PyIndexError::new_err(format!(
                "node index {node} out of range"
            )));
        }
        Ok(self.inner.in_degree(node))
    }

    #[getter]
    fn out_degrees<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let degs = self.inner.out_degrees();
        readonly_i64_array(py, &degs)
    }

    #[getter]
    fn in_degrees<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let degs = self.inner.in_degrees();
        readonly_i64_array(py, &degs)
    }
}

#[derive(Clone)]
pub(crate) enum ArborescenceInner {
    Owned(Arc<Arborescence>),
    Solution(Arc<DirectedSolution>),
}

impl ArborescenceInner {
    pub(crate) fn as_arborescence(&self) -> &Arborescence {
        match self {
            Self::Owned(a) => a.as_ref(),
            Self::Solution(s) => s.arborescence(),
        }
    }
}

/// Native validated arborescence selection into a [`CoreDiGraph`].
#[pyclass(frozen, name = "Arborescence", module = "steinerx._core")]
pub(crate) struct CoreArborescence {
    pub(crate) inner: ArborescenceInner,
}

impl CoreArborescence {
    pub(crate) fn from_arborescence(arb: Arborescence) -> Self {
        Self {
            inner: ArborescenceInner::Owned(Arc::new(arb)),
        }
    }
}

#[pymethods]
impl CoreArborescence {
    #[staticmethod]
    #[pyo3(signature = (graph, root, orientation, node_indices, edge_indices))]
    fn from_indices(
        graph: &CoreDiGraph,
        root: usize,
        orientation: &str,
        node_indices: PyReadonlyArray1<'_, i64>,
        edge_indices: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Self> {
        let orient = parse_orientation(orientation)?;
        let nodes = copy_usize_vec(node_indices, "node_indices")?;
        let edges = copy_usize_vec(edge_indices, "edge_indices")?;
        let arb = Arborescence::new(graph.inner_arc(), root, orient, nodes, edges)
            .map_err(map_arborescence_err)?;
        Ok(Self::from_arborescence(arb))
    }

    #[getter]
    fn root(&self) -> usize {
        self.inner.as_arborescence().root()
    }

    #[getter]
    fn orientation(&self) -> &'static str {
        format_orientation(self.inner.as_arborescence().orientation())
    }

    #[getter]
    fn node_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.as_arborescence().node_indices())
    }

    #[getter]
    fn edge_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.as_arborescence().edge_indices())
    }
}

/// Native result of a directed Steiner arborescence solve.
#[pyclass(frozen, name = "DirectedSolution", module = "steinerx._core")]
pub(crate) struct CoreDirectedSolution {
    inner: Arc<DirectedSolution>,
}

impl CoreDirectedSolution {
    pub(crate) fn from_solution(sol: DirectedSolution) -> Self {
        Self {
            inner: Arc::new(sol),
        }
    }

    pub(crate) fn wrap_solutions(sols: Vec<DirectedSolution>) -> Vec<Self> {
        sols.into_iter().map(Self::from_solution).collect()
    }
}

#[pymethods]
impl CoreDirectedSolution {
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective()
    }

    #[getter]
    fn dual_bound(&self) -> Option<f64> {
        self.inner.dual_bound()
    }

    #[getter]
    fn root(&self) -> usize {
        self.inner.root()
    }

    #[getter]
    fn orientation(&self) -> &'static str {
        format_orientation(self.inner.orientation())
    }

    #[getter]
    fn arborescence(&self) -> CoreArborescence {
        CoreArborescence {
            inner: ArborescenceInner::Solution(Arc::clone(&self.inner)),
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
}

/// Native aggregated statistics returned by [`CoreDiBatchSolver`] when `return_solution=False`.
#[pyclass(frozen, name = "DirectedBatchSummary", module = "steinerx._core")]
pub(crate) struct CoreDirectedBatchSummary {
    inner: DirectedBatchSummary,
}

impl CoreDirectedBatchSummary {
    pub(crate) fn from_summary(summary: DirectedBatchSummary) -> Self {
        Self { inner: summary }
    }
}

#[pymethods]
impl CoreDirectedBatchSummary {
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn objectives<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        readonly_f64_array(py, self.inner.objectives())
    }

    #[getter]
    fn dual_bounds(&self) -> Vec<Option<f64>> {
        self.inner.dual_bounds().to_vec()
    }

    #[getter]
    fn roots<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.roots())
    }

    #[getter]
    fn node_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.node_counts())
    }

    #[getter]
    fn edge_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.edge_counts())
    }
}

/// Native immutable directed Steiner problem bound to a [`CoreDiGraph`].
#[pyclass(frozen, name = "DirectedProblem", module = "steinerx._core")]
pub(crate) struct CoreDirectedProblem {
    inner: Arc<DirectedProblem>,
}

#[pymethods]
impl CoreDirectedProblem {
    #[new]
    #[pyo3(signature = (graph, prizes, required_terminals, root=None, candidate_roots=None, orientation="out"))]
    fn new(
        graph: &CoreDiGraph,
        prizes: PyReadonlyArray1<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
    ) -> PyResult<Self> {
        let orient = parse_orientation(orientation)?;
        let root_spec = parse_root_spec(root, candidate_roots)?;
        let prize_vec = copy_f64_vec(prizes);
        let req_vec = copy_usize_vec(required_terminals, "required_terminals")?;
        let prob = DirectedProblem::new(graph.inner_arc(), prize_vec, req_vec, root_spec, orient)
            .map_err(map_directed_problem_err)?;
        Ok(Self {
            inner: Arc::new(prob),
        })
    }

    #[getter]
    fn orientation(&self) -> &'static str {
        format_orientation(self.inner.orientation())
    }

    #[getter]
    fn required_terminals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.required_terminals())
    }

    #[getter]
    fn fixed_root(&self) -> Option<usize> {
        match self.inner.root() {
            RootSpec::Fixed(r) => Some(*r),
            _ => None,
        }
    }

    #[getter]
    fn candidate_roots<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
        match self.inner.root() {
            RootSpec::Candidates(cands) => Ok(Some(readonly_i64_array(py, cands)?)),
            _ => Ok(None),
        }
    }
}

/// Native certified output of causal-diamond Wong dual ascent.
#[pyclass(frozen, name = "DualAscentResult", module = "steinerx._core")]
pub(crate) struct CoreDualAscentResult {
    inner: Arc<DualAscentResult>,
}

#[pymethods]
impl CoreDualAscentResult {
    #[getter]
    fn root(&self) -> usize {
        self.inner.root()
    }

    #[getter]
    fn orientation(&self) -> &'static str {
        format_orientation(self.inner.orientation())
    }

    #[getter]
    fn reduced_costs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        readonly_f64_array(py, self.inner.reduced_costs())
    }

    #[getter]
    fn dual_bound(&self) -> f64 {
        self.inner.dual_bound()
    }

    #[getter]
    fn satisfied_terminals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.satisfied_terminals())
    }

    #[getter]
    fn deactivated_terminals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        readonly_i64_array(py, self.inner.deactivated_terminals())
    }

    fn gap_upper_bound(&self, upper_bound: f64) -> f64 {
        self.inner.gap_upper_bound(upper_bound)
    }
}

#[pyfunction]
#[pyo3(name = "dual_ascent")]
pub(crate) fn py_dual_ascent(
    py: Python<'_>,
    problem: &CoreDirectedProblem,
) -> PyResult<CoreDualAscentResult> {
    let prob_arc = Arc::clone(&problem.inner);
    let result = py
        .allow_threads(move || dual_ascent(&prob_arc))
        .map_err(map_dual_ascent_err)?;
    Ok(CoreDualAscentResult {
        inner: Arc::new(result),
    })
}

#[pyfunction]
#[pyo3(
    name = "extract_arborescence",
    signature = (dual, problem, extractor="reverse_sph")
)]
pub(crate) fn py_extract_arborescence(
    py: Python<'_>,
    dual: &CoreDualAscentResult,
    problem: &CoreDirectedProblem,
    extractor: &str,
) -> PyResult<CoreArborescence> {
    let ext = parse_extractor(extractor)?;
    let dual_arc = Arc::clone(&dual.inner);
    let prob_arc = Arc::clone(&problem.inner);
    let arb = py
        .allow_threads(move || extract_arborescence(&dual_arc, &prob_arc, ext))
        .map_err(map_extract_err)?;
    Ok(CoreArborescence::from_arborescence(arb))
}

#[pyfunction]
#[pyo3(name = "directed_strong_prune")]
pub(crate) fn py_directed_strong_prune(
    py: Python<'_>,
    candidate: &CoreArborescence,
    problem: &CoreDirectedProblem,
) -> PyResult<CoreArborescence> {
    let cand_inner = candidate.inner.clone();
    let prob_arc = Arc::clone(&problem.inner);
    let arb = py
        .allow_threads(move || directed_strong_prune(cand_inner.as_arborescence(), &prob_arc))
        .map_err(map_directed_prune_err)?;
    Ok(CoreArborescence::from_arborescence(arb))
}

#[pyfunction]
#[pyo3(name = "score_directed")]
pub(crate) fn py_score_directed(
    py: Python<'_>,
    selection: &CoreArborescence,
    problem: &CoreDirectedProblem,
) -> PyResult<f64> {
    let sel_inner = selection.inner.clone();
    let prob_arc = Arc::clone(&problem.inner);
    py.allow_threads(move || score_directed(sel_inner.as_arborescence(), &prob_arc))
        .map_err(map_directed_score_err)
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_arborescence",
    signature = (
        graph,
        prizes,
        required_terminals,
        root=None,
        candidate_roots=None,
        orientation="out",
        extractor="reverse_sph",
        top_k_roots=64
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_prize_collecting_arborescence(
    py: Python<'_>,
    graph: &CoreDiGraph,
    prizes: PyReadonlyArray1<'_, f64>,
    required_terminals: PyReadonlyArray1<'_, i64>,
    root: Option<usize>,
    candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
    orientation: &str,
    extractor: &str,
    top_k_roots: Option<usize>,
) -> PyResult<CoreDirectedSolution> {
    let orient = parse_orientation(orientation)?;
    let root_spec = parse_root_spec(root, candidate_roots)?;
    let options = build_options(extractor, top_k_roots)?;
    let prize_vec = copy_f64_vec(prizes);
    let req_vec = copy_usize_vec(required_terminals, "required_terminals")?;
    let graph_arc = graph.inner_arc();

    let sol = py
        .allow_threads(move || {
            let prob = DirectedProblem::new(graph_arc, prize_vec, req_vec, root_spec, orient)?;
            solve_directed_with_options(&prob, options)
        })
        .map_err(map_directed_solve_err)?;
    Ok(CoreDirectedSolution::from_solution(sol))
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_arborescence_sparse",
    signature = (
        graph,
        prizes,
        required_terminals,
        root=None,
        candidate_roots=None,
        orientation="out",
        extractor="reverse_sph",
        top_k_roots=64
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_prize_collecting_arborescence_sparse(
    py: Python<'_>,
    graph: &CoreDiGraph,
    prizes: Vec<(usize, f64)>,
    required_terminals: PyReadonlyArray1<'_, i64>,
    root: Option<usize>,
    candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
    orientation: &str,
    extractor: &str,
    top_k_roots: Option<usize>,
) -> PyResult<CoreDirectedSolution> {
    let orient = parse_orientation(orientation)?;
    let root_spec = parse_root_spec(root, candidate_roots)?;
    let options = build_options(extractor, top_k_roots)?;
    let req_vec = copy_usize_vec(required_terminals, "required_terminals")?;
    let graph_arc = graph.inner_arc();

    let sol = py
        .allow_threads(move || {
            // Leave workers automatic (None) on one-shot sparse calls so unrooted sweeps parallelize.
            let mut solver = DiSolver::new(graph_arc).with_options(options);
            solver.prize_collecting_arborescence_sparse(&prizes, &req_vec, root_spec, orient)
        })
        .map_err(map_directed_solve_err)?;
    Ok(CoreDirectedSolution::from_solution(sol))
}

#[pyfunction]
#[pyo3(
    name = "steiner_arborescence",
    signature = (
        graph,
        terminals,
        root=None,
        candidate_roots=None,
        orientation="out",
        extractor="reverse_sph",
        top_k_roots=64
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn py_steiner_arborescence(
    py: Python<'_>,
    graph: &CoreDiGraph,
    terminals: PyReadonlyArray1<'_, i64>,
    root: Option<usize>,
    candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
    orientation: &str,
    extractor: &str,
    top_k_roots: Option<usize>,
) -> PyResult<CoreDirectedSolution> {
    let orient = parse_orientation(orientation)?;
    let root_spec = parse_root_spec(root, candidate_roots)?;
    let options = build_options(extractor, top_k_roots)?;
    let terms = copy_usize_vec(terminals, "terminals")?;
    let graph_arc = graph.inner_arc();

    let sol = py
        .allow_threads(move || {
            let mut solver = DiSolver::new(graph_arc).with_options(options);
            solver.steiner_arborescence(&terms, root_spec, orient)
        })
        .map_err(map_directed_solve_err)?;
    Ok(CoreDirectedSolution::from_solution(sol))
}

#[pyfunction]
#[pyo3(
    name = "directed_multi_source_distances",
    signature = (graph, sources, targets=None, cutoff=None, orientation="out")
)]
pub(crate) fn py_directed_multi_source_distances<'py>(
    py: Python<'py>,
    graph: &CoreDiGraph,
    sources: PyReadonlyArray1<'_, i64>,
    targets: Option<PyReadonlyArray1<'_, i64>>,
    cutoff: Option<f64>,
    orientation: &str,
) -> PyResult<DistanceArrays<'py>> {
    let orient = parse_orientation(orientation)?;
    let src = copy_usize_vec(sources, "sources")?;
    let tgts = match targets {
        Some(arr) => Some(copy_usize_vec(arr, "targets")?),
        None => None,
    };
    let graph_arc = graph.inner_arc();
    let result = py
        .allow_threads(move || {
            directed_multi_source_distances(&graph_arc, &src, tgts.as_deref(), cutoff, orient)
        })
        .map_err(map_shortest_path_err)?;
    distance_arrays(py, &result)
}

/// Native reusable directed solver workspace bound to a shared [`CoreDiGraph`].
#[pyclass(name = "DiSolver", module = "steinerx._core")]
pub(crate) struct CoreDiSolver {
    num_nodes: usize,
    inner: Arc<Mutex<DiSolver>>,
}

#[pymethods]
impl CoreDiSolver {
    #[new]
    #[pyo3(signature = (graph, extractor="reverse_sph", top_k_roots=64))]
    fn new(graph: &CoreDiGraph, extractor: &str, top_k_roots: Option<usize>) -> PyResult<Self> {
        let options = build_options(extractor, top_k_roots)?.with_workers(Some(1));
        let num_nodes = graph.num_nodes();
        let solver = DiSolver::new(graph.inner_arc()).with_options(options);
        Ok(Self {
            num_nodes,
            inner: Arc::new(Mutex::new(solver)),
        })
    }

    #[pyo3(signature = (prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn prize_collecting_arborescence(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<CoreDirectedSolution> {
        let orient = parse_orientation(orientation)?;
        let root_spec = parse_root_spec(root, candidate_roots)?;
        let req_vec = copy_usize_vec(required_terminals, "required_terminals")?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let extracted = extract_dense_or_sparse_prizes(prizes, self.num_nodes)?;
        let sol = with_locked_gil_released(
            py,
            &self.inner,
            "directed solver",
            move |guard| match extracted {
                ExtractedPrizes::Sparse(entries) => guard
                    .prize_collecting_arborescence_sparse_with_edge_costs(
                        &entries,
                        costs_vec.as_deref(),
                        &req_vec,
                        root_spec,
                        orient,
                    ),
                ExtractedPrizes::Dense(dense) => guard
                    .prize_collecting_arborescence_with_edge_costs(
                        &dense,
                        costs_vec.as_deref(),
                        &req_vec,
                        root_spec,
                        orient,
                    ),
            },
            map_directed_solve_err,
        )?;
        Ok(CoreDirectedSolution::from_solution(sol))
    }

    #[pyo3(signature = (prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn prize_collecting_arborescence_sparse(
        &self,
        py: Python<'_>,
        prizes: Vec<(usize, f64)>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<CoreDirectedSolution> {
        let orient = parse_orientation(orientation)?;
        let root_spec = parse_root_spec(root, candidate_roots)?;
        let req_vec = copy_usize_vec(required_terminals, "required_terminals")?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let sol = with_locked_gil_released(
            py,
            &self.inner,
            "directed solver",
            move |guard| {
                guard.prize_collecting_arborescence_sparse_with_edge_costs(
                    &prizes,
                    costs_vec.as_deref(),
                    &req_vec,
                    root_spec,
                    orient,
                )
            },
            map_directed_solve_err,
        )?;
        Ok(CoreDirectedSolution::from_solution(sol))
    }

    #[pyo3(signature = (terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    fn steiner_arborescence(
        &self,
        py: Python<'_>,
        terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<CoreDirectedSolution> {
        let orient = parse_orientation(orientation)?;
        let root_spec = parse_root_spec(root, candidate_roots)?;
        let terms = copy_usize_vec(terminals, "terminals")?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let sol = with_locked_gil_released(
            py,
            &self.inner,
            "directed solver",
            move |guard| {
                guard.steiner_arborescence_with_edge_costs(
                    &terms,
                    costs_vec.as_deref(),
                    root_spec,
                    orient,
                )
            },
            map_directed_solve_err,
        )?;
        Ok(CoreDirectedSolution::from_solution(sol))
    }

    #[pyo3(signature = (sources, targets=None, cutoff=None, orientation="out", edge_costs=None))]
    fn multi_source_distances<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'_, i64>,
        targets: Option<PyReadonlyArray1<'_, i64>>,
        cutoff: Option<f64>,
        orientation: &str,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<DistanceArrays<'py>> {
        let orient = parse_orientation(orientation)?;
        let src = copy_usize_vec(sources, "sources")?;
        let tgts = match targets {
            Some(arr) => Some(copy_usize_vec(arr, "targets")?),
            None => None,
        };
        let costs_vec = edge_costs.map(copy_f64_vec);
        let result = with_locked_gil_released(
            py,
            &self.inner,
            "directed solver",
            move |guard| {
                guard.multi_source_distances_with_edge_costs(
                    &src,
                    tgts.as_deref(),
                    cutoff,
                    orient,
                    costs_vec.as_deref(),
                )
            },
            map_shortest_path_err,
        )?;
        distance_arrays(py, &result)
    }
}

/// Native dense binary indicator masks returned by [`CoreDiBatchSolver`].
#[pyclass(frozen, name = "DirectedBatchMasks", module = "steinerx._core")]
pub(crate) struct CoreDirectedBatchMasks {
    len: usize,
    node_mask: Py<PyArray2<u8>>,
    edge_mask: Py<PyArray2<u8>>,
    objectives: Py<PyArray1<f64>>,
    dual_bounds: Vec<Option<f64>>,
    roots: Py<PyArray1<i64>>,
}

impl CoreDirectedBatchMasks {
    pub(crate) fn from_masks(py: Python<'_>, masks: DirectedBatchMasks) -> PyResult<Self> {
        let len = masks.len();
        let num_nodes = masks.num_nodes();
        let num_edges = masks.num_edges();
        let (node_vec, edge_vec, obj_vec, dual_bounds, roots_vec) = masks.into_parts();
        let node_mask = readonly_u8_matrix(py, node_vec, len, num_nodes)?.unbind();
        let edge_mask = readonly_u8_matrix(py, edge_vec, len, num_edges)?.unbind();
        let objectives = readonly_f64_vec(py, obj_vec)?.unbind();
        let roots = readonly_i64_array(py, &roots_vec)?.unbind();
        Ok(Self {
            len,
            node_mask,
            edge_mask,
            objectives,
            dual_bounds,
            roots,
        })
    }
}

#[pymethods]
impl CoreDirectedBatchMasks {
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
    fn dual_bounds(&self) -> Vec<Option<f64>> {
        self.dual_bounds.clone()
    }

    #[getter]
    fn roots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.roots.bind(py).clone()
    }
}

/// Native streaming per-vertex and per-arc selection counts returned by
/// [`CoreDiBatchSolver`].
#[pyclass(frozen, name = "DirectedBatchCounts", module = "steinerx._core")]
pub(crate) struct CoreDirectedBatchCounts {
    len: usize,
    node_counts: Py<PyArray1<u32>>,
    edge_counts: Py<PyArray1<u32>>,
    objectives: Py<PyArray1<f64>>,
    dual_bounds: Vec<Option<f64>>,
    roots: Py<PyArray1<i64>>,
}

impl CoreDirectedBatchCounts {
    pub(crate) fn from_counts(py: Python<'_>, counts: DirectedBatchCounts) -> PyResult<Self> {
        let len = counts.len();
        let (node_vec, edge_vec, obj_vec, dual_bounds, roots_vec) = counts.into_parts();
        let node_counts = readonly_u32_vec(py, node_vec)?.unbind();
        let edge_counts = readonly_u32_vec(py, edge_vec)?.unbind();
        let objectives = readonly_f64_vec(py, obj_vec)?.unbind();
        let roots = readonly_i64_array(py, &roots_vec)?.unbind();
        Ok(Self {
            len,
            node_counts,
            edge_counts,
            objectives,
            dual_bounds,
            roots,
        })
    }
}

#[pymethods]
impl CoreDirectedBatchCounts {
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
    fn dual_bounds(&self) -> Vec<Option<f64>> {
        self.dual_bounds.clone()
    }

    #[getter]
    fn roots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.roots.bind(py).clone()
    }
}

/// Native reusable multi-worker directed batch solver bound to a shared [`CoreDiGraph`].
#[pyclass(name = "DiBatchSolver", module = "steinerx._core")]
pub(crate) struct CoreDiBatchSolver {
    num_nodes: usize,
    num_edges: usize,
    workers: usize,
    inner: Arc<Mutex<DiBatchSolver>>,
}

impl CoreDiBatchSolver {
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
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(
                &mut DiBatchSolver,
                SparsePrizeBatch<'_>,
                EdgeCosts<'_>,
                &[usize],
                RootSpec,
                Orientation,
            ) -> Result<T, DirectedBatchError>
            + Send,
    {
        let orient = parse_orientation(orientation)?;
        let root_spec = parse_root_spec(root, candidate_roots)?;
        let off = copy_usize_vec(offsets, "offsets")?;
        let nds = copy_usize_vec(nodes, "nodes")?;
        let pzs = copy_f64_vec(prizes);
        let req = copy_usize_vec(required_terminals, "required_terminals")?;
        let extracted_costs = extract_batch_edge_costs(edge_costs)?;
        // Validate CSR structural invariants up front (maps to PyValueError cleanly).
        let batch_check = SparsePrizeBatch::new(&off, &nds, &pzs).map_err(map_batch_err)?;
        let num_queries = batch_check.num_queries();
        let num_edges = self.num_edges;
        extracted_costs
            .as_edge_costs(num_queries, num_edges)
            .map_err(PyValueError::new_err)?;
        with_locked_gil_released(
            py,
            &self.inner,
            "directed batch solver",
            move |guard| {
                let batch =
                    SparsePrizeBatch::new(&off, &nds, &pzs).expect("CSR batch already validated");
                let costs = extracted_costs
                    .as_edge_costs(num_queries, num_edges)
                    .expect("edge_costs shape already validated");
                op(guard, batch, costs, &req, root_spec, orient)
            },
            map_directed_batch_err,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dense_prizes<T, F>(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(
                &mut DiBatchSolver,
                &[f64],
                usize,
                EdgeCosts<'_>,
                &[usize],
                RootSpec,
                Orientation,
            ) -> Result<T, DirectedBatchError>
            + Send,
    {
        let orient = parse_orientation(orientation)?;
        let root_spec = parse_root_spec(root, candidate_roots)?;
        let (rows, flat) = self.extract_dense_prizes(prizes)?;
        let req = copy_usize_vec(required_terminals, "required_terminals")?;
        let extracted_costs = extract_batch_edge_costs(edge_costs)?;
        let num_edges = self.num_edges;
        extracted_costs
            .as_edge_costs(rows, num_edges)
            .map_err(PyValueError::new_err)?;
        with_locked_gil_released(
            py,
            &self.inner,
            "directed batch solver",
            move |guard| {
                let costs = extracted_costs
                    .as_edge_costs(rows, num_edges)
                    .expect("edge_costs shape already validated");
                op(guard, &flat, rows, costs, &req, root_spec, orient)
            },
            map_directed_batch_err,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_terminals<T, F>(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
        op: F,
    ) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(
                &mut DiBatchSolver,
                TerminalBatch<'_>,
                EdgeCosts<'_>,
                RootSpec,
                Orientation,
            ) -> Result<T, DirectedBatchError>
            + Send,
    {
        let orient = parse_orientation(orientation)?;
        let root_spec = parse_root_spec(root, candidate_roots)?;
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
            "directed batch solver",
            move |guard| {
                let batch =
                    TerminalBatch::new(&off, &terms).expect("CSR terminal batch already validated");
                let costs = extracted_costs
                    .as_edge_costs(num_queries, num_edges)
                    .expect("edge_costs shape already validated");
                op(guard, batch, costs, root_spec, orient)
            },
            map_directed_batch_err,
        )
    }
}

#[pymethods]
impl CoreDiBatchSolver {
    #[new]
    #[pyo3(signature = (graph, workers=1, extractor="reverse_sph", top_k_roots=64))]
    fn new(
        graph: &CoreDiGraph,
        workers: usize,
        extractor: &str,
        top_k_roots: Option<usize>,
    ) -> PyResult<Self> {
        let options = build_options(extractor, top_k_roots)?;
        let num_nodes = graph.num_nodes();
        let num_edges = graph.inner_arc().num_edges();
        let solver = DiBatchSolver::with_options(graph.inner_arc(), workers, options)
            .map_err(map_directed_batch_err)?;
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

    #[pyo3(signature = (offsets, nodes, prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn prize_collecting_arborescences_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<CoreDirectedSolution>> {
        let sols = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            required_terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, batch, costs, req, root_spec, orient| {
                guard.prize_collecting_arborescences_sparse_with_edge_costs(
                    batch, costs, req, root_spec, orient,
                )
            },
        )?;
        Ok(CoreDirectedSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn summarize_arborescences_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchSummary> {
        let summary = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            required_terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, batch, costs, req, root_spec, orient| {
                guard.prize_collecting_arborescences_sparse_summary_with_edge_costs(
                    batch, costs, req, root_spec, orient,
                )
            },
        )?;
        Ok(CoreDirectedBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn masks_arborescences_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchMasks> {
        let masks = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            required_terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, batch, costs, req, root_spec, orient| {
                guard.prize_collecting_arborescences_sparse_masks(
                    batch, costs, req, root_spec, orient,
                )
            },
        )?;
        CoreDirectedBatchMasks::from_masks(py, masks)
    }

    #[pyo3(signature = (offsets, nodes, prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn counts_arborescences_sparse(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        nodes: PyReadonlyArray1<'_, i64>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchCounts> {
        let counts = self.run_sparse_prizes(
            py,
            offsets,
            nodes,
            prizes,
            required_terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, batch, costs, req, root_spec, orient| {
                guard.prize_collecting_arborescences_sparse_counts(
                    batch, costs, req, root_spec, orient,
                )
            },
        )?;
        CoreDirectedBatchCounts::from_counts(py, counts)
    }

    #[pyo3(signature = (prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn prize_collecting_arborescences_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<CoreDirectedSolution>> {
        let sols = self.run_dense_prizes(
            py,
            prizes,
            required_terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, flat, rows, costs, req, root_spec, orient| {
                guard.prize_collecting_arborescences_dense_with_edge_costs(
                    flat, rows, costs, req, root_spec, orient,
                )
            },
        )?;
        Ok(CoreDirectedSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn summarize_arborescences_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchSummary> {
        let summary = self.run_dense_prizes(
            py,
            prizes,
            required_terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, flat, rows, costs, req, root_spec, orient| {
                guard.prize_collecting_arborescences_dense_summary_with_edge_costs(
                    flat, rows, costs, req, root_spec, orient,
                )
            },
        )?;
        Ok(CoreDirectedBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn masks_arborescences_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchMasks> {
        let masks = self.run_dense_prizes(
            py,
            prizes,
            required_terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, flat, rows, costs, req, root_spec, orient| {
                guard.prize_collecting_arborescences_dense_masks(
                    flat, rows, costs, req, root_spec, orient,
                )
            },
        )?;
        CoreDirectedBatchMasks::from_masks(py, masks)
    }

    #[pyo3(signature = (prizes, required_terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn counts_arborescences_dense(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray2<'_, f64>,
        required_terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchCounts> {
        let counts = self.run_dense_prizes(
            py,
            prizes,
            required_terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, flat, rows, costs, req, root_spec, orient| {
                guard.prize_collecting_arborescences_dense_counts(
                    flat, rows, costs, req, root_spec, orient,
                )
            },
        )?;
        CoreDirectedBatchCounts::from_counts(py, counts)
    }

    #[pyo3(signature = (offsets, terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn steiner_arborescences(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<CoreDirectedSolution>> {
        let sols = self.run_terminals(
            py,
            offsets,
            terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, batch, costs, root_spec, orient| {
                guard.steiner_arborescences_with_edge_costs(batch, costs, root_spec, orient)
            },
        )?;
        Ok(CoreDirectedSolution::wrap_solutions(sols))
    }

    #[pyo3(signature = (offsets, terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn summarize_steiner_arborescences(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchSummary> {
        let summary = self.run_terminals(
            py,
            offsets,
            terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, batch, costs, root_spec, orient| {
                guard.steiner_arborescences_summary_with_edge_costs(batch, costs, root_spec, orient)
            },
        )?;
        Ok(CoreDirectedBatchSummary::from_summary(summary))
    }

    #[pyo3(signature = (offsets, terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn masks_steiner_arborescences(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchMasks> {
        let masks = self.run_terminals(
            py,
            offsets,
            terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, batch, costs, root_spec, orient| {
                guard.steiner_arborescences_masks(batch, costs, root_spec, orient)
            },
        )?;
        CoreDirectedBatchMasks::from_masks(py, masks)
    }

    #[pyo3(signature = (offsets, terminals, root=None, candidate_roots=None, orientation="out", edge_costs=None))]
    #[allow(clippy::too_many_arguments)]
    fn counts_steiner_arborescences(
        &self,
        py: Python<'_>,
        offsets: PyReadonlyArray1<'_, i64>,
        terminals: PyReadonlyArray1<'_, i64>,
        root: Option<usize>,
        candidate_roots: Option<PyReadonlyArray1<'_, i64>>,
        orientation: &str,
        edge_costs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<CoreDirectedBatchCounts> {
        let counts = self.run_terminals(
            py,
            offsets,
            terminals,
            root,
            candidate_roots,
            orientation,
            edge_costs,
            |guard, batch, costs, root_spec, orient| {
                guard.steiner_arborescences_counts(batch, costs, root_spec, orient)
            },
        )?;
        CoreDirectedBatchCounts::from_counts(py, counts)
    }
}
