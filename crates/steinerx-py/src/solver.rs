use std::sync::{Arc, Mutex};

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use steinerx::experimental::{Problem, solve};
use steinerx::{Pruning, Solver, multi_source_distances, steiner_tree};

use crate::arrays::{
    ExtractedPrizes, copy_f64_vec, copy_usize_vec, extract_dense_or_sparse_prizes,
};
use crate::errors::{
    map_shortest_path_err, map_solve_err, map_steiner_tree_err, with_locked_gil_released,
};
use crate::graph::CoreGraph;
use crate::results::{CoreSolution, DistanceArrays, distance_arrays};

pub(crate) fn parse_pruning(pruning: &str) -> PyResult<Pruning> {
    match pruning {
        "strong" => Ok(Pruning::Strong),
        "gw" => Ok(Pruning::Gw),
        other => Err(PyValueError::new_err(format!(
            "pruning must be 'strong' or 'gw', got {other:?}"
        ))),
    }
}

fn extract_distance_inputs(
    sources: PyReadonlyArray1<'_, i64>,
    targets: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<(Vec<usize>, Option<Vec<usize>>)> {
    let src = copy_usize_vec(sources, "sources")?;
    let tgts = match targets {
        Some(arr) => Some(copy_usize_vec(arr, "targets")?),
        None => None,
    };
    Ok((src, tgts))
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_tree",
    signature = (graph, prizes, required_node=None, pruning="strong")
)]
pub(crate) fn py_prize_collecting_tree(
    py: Python<'_>,
    graph: &CoreGraph,
    prizes: PyReadonlyArray1<'_, f64>,
    required_node: Option<usize>,
    pruning: &str,
) -> PyResult<CoreSolution> {
    let pruning = parse_pruning(pruning)?;
    let graph_arc = graph.inner_arc();
    let num_nodes = graph.num_nodes();
    let constraint_ok = num_nodes > 0 && required_node.is_none_or(|r| r < num_nodes);
    let extracted = if constraint_ok {
        extract_dense_or_sparse_prizes(prizes, num_nodes)?
    } else {
        ExtractedPrizes::Dense(copy_f64_vec(prizes))
    };
    let solution = py
        .allow_threads(move || match extracted {
            ExtractedPrizes::Sparse(entries) => {
                let mut solver = Solver::new(graph_arc);
                solver.prize_collecting_tree_sparse(&entries, required_node, pruning)
            }
            ExtractedPrizes::Dense(prize_vec) => {
                let problem = Problem::tree(graph_arc, prize_vec, required_node)?;
                solve(&problem, pruning)
            }
        })
        .map_err(map_solve_err)?;
    Ok(CoreSolution::from_solution(solution))
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_tree_sparse",
    signature = (graph, prizes, required_node=None, pruning="strong")
)]
pub(crate) fn py_prize_collecting_tree_sparse(
    py: Python<'_>,
    graph: &CoreGraph,
    prizes: Vec<(usize, f64)>,
    required_node: Option<usize>,
    pruning: &str,
) -> PyResult<CoreSolution> {
    let pruning = parse_pruning(pruning)?;
    let graph_arc = graph.inner_arc();
    let solution = py
        .allow_threads(move || {
            let mut solver = Solver::new(graph_arc);
            solver.prize_collecting_tree_sparse(&prizes, required_node, pruning)
        })
        .map_err(map_solve_err)?;
    Ok(CoreSolution::from_solution(solution))
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_forest",
    signature = (graph, prizes, num_trees, pruning="strong")
)]
pub(crate) fn py_prize_collecting_forest(
    py: Python<'_>,
    graph: &CoreGraph,
    prizes: PyReadonlyArray1<'_, f64>,
    num_trees: usize,
    pruning: &str,
) -> PyResult<CoreSolution> {
    let pruning = parse_pruning(pruning)?;
    let graph_arc = graph.inner_arc();
    let num_nodes = graph.num_nodes();
    let constraint_ok = num_nodes > 0 && num_trees >= 1 && num_trees <= num_nodes;
    let extracted = if constraint_ok {
        extract_dense_or_sparse_prizes(prizes, num_nodes)?
    } else {
        ExtractedPrizes::Dense(copy_f64_vec(prizes))
    };
    let solution = py
        .allow_threads(move || match extracted {
            ExtractedPrizes::Sparse(entries) => {
                let mut solver = Solver::new(graph_arc);
                solver.prize_collecting_forest_sparse(&entries, num_trees, pruning)
            }
            ExtractedPrizes::Dense(prize_vec) => {
                let problem = Problem::forest(graph_arc, prize_vec, num_trees)?;
                solve(&problem, pruning)
            }
        })
        .map_err(map_solve_err)?;
    Ok(CoreSolution::from_solution(solution))
}

#[pyfunction]
#[pyo3(
    name = "prize_collecting_forest_sparse",
    signature = (graph, prizes, num_trees, pruning="strong")
)]
pub(crate) fn py_prize_collecting_forest_sparse(
    py: Python<'_>,
    graph: &CoreGraph,
    prizes: Vec<(usize, f64)>,
    num_trees: usize,
    pruning: &str,
) -> PyResult<CoreSolution> {
    let pruning = parse_pruning(pruning)?;
    let graph_arc = graph.inner_arc();
    let solution = py
        .allow_threads(move || {
            let mut solver = Solver::new(graph_arc);
            solver.prize_collecting_forest_sparse(&prizes, num_trees, pruning)
        })
        .map_err(map_solve_err)?;
    Ok(CoreSolution::from_solution(solution))
}

#[pyfunction]
#[pyo3(name = "steiner_tree")]
pub(crate) fn py_steiner_tree(
    py: Python<'_>,
    graph: &CoreGraph,
    terminals: PyReadonlyArray1<'_, i64>,
) -> PyResult<CoreSolution> {
    let terms = copy_usize_vec(terminals, "terminals")?;
    let graph_arc = graph.inner_arc();
    let solution = py
        .allow_threads(move || steiner_tree(graph_arc, &terms))
        .map_err(map_steiner_tree_err)?;
    Ok(CoreSolution::from_solution(solution))
}

#[pyfunction]
#[pyo3(
    name = "multi_source_distances",
    signature = (graph, sources, targets=None, cutoff=None)
)]
pub(crate) fn py_multi_source_distances<'py>(
    py: Python<'py>,
    graph: &CoreGraph,
    sources: PyReadonlyArray1<'_, i64>,
    targets: Option<PyReadonlyArray1<'_, i64>>,
    cutoff: Option<f64>,
) -> PyResult<DistanceArrays<'py>> {
    let (src, tgts) = extract_distance_inputs(sources, targets)?;
    let graph_arc = graph.inner_arc();
    let result = py
        .allow_threads(move || multi_source_distances(&graph_arc, &src, tgts.as_deref(), cutoff))
        .map_err(map_shortest_path_err)?;
    distance_arrays(py, &result)
}

/// Native reusable solver workspace bound to a shared [`CoreGraph`].
#[pyclass(name = "Solver", module = "steinerx._core")]
pub(crate) struct CoreSolver {
    num_nodes: usize,
    inner: Arc<Mutex<Solver>>,
}

#[pymethods]
impl CoreSolver {
    #[new]
    fn new(graph: &CoreGraph) -> Self {
        let num_nodes = graph.num_nodes();
        let solver = Solver::new(graph.inner_arc());
        Self {
            num_nodes,
            inner: Arc::new(Mutex::new(solver)),
        }
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong", edge_costs=None))]
    fn prize_collecting_tree(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray1<'_, f64>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<CoreSolution> {
        let pruning = parse_pruning(pruning)?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let constraint_ok = self.num_nodes > 0 && required_node.is_none_or(|r| r < self.num_nodes);
        let extracted = if constraint_ok {
            extract_dense_or_sparse_prizes(prizes, self.num_nodes)?
        } else {
            ExtractedPrizes::Dense(copy_f64_vec(prizes))
        };
        let solution = with_locked_gil_released(
            py,
            &self.inner,
            "solver",
            move |guard| match extracted {
                ExtractedPrizes::Sparse(entries) => guard
                    .prize_collecting_tree_sparse_with_edge_costs(
                        &entries,
                        costs_vec.as_deref(),
                        required_node,
                        pruning,
                    ),
                ExtractedPrizes::Dense(dense) => guard.prize_collecting_tree_with_edge_costs(
                    &dense,
                    costs_vec.as_deref(),
                    required_node,
                    pruning,
                ),
            },
            map_solve_err,
        )?;
        Ok(CoreSolution::from_solution(solution))
    }

    #[pyo3(signature = (prizes, required_node=None, pruning="strong", edge_costs=None))]
    fn prize_collecting_tree_sparse(
        &self,
        py: Python<'_>,
        prizes: Vec<(usize, f64)>,
        required_node: Option<usize>,
        pruning: &str,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<CoreSolution> {
        let pruning = parse_pruning(pruning)?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let solution = with_locked_gil_released(
            py,
            &self.inner,
            "solver",
            move |guard| {
                guard.prize_collecting_tree_sparse_with_edge_costs(
                    &prizes,
                    costs_vec.as_deref(),
                    required_node,
                    pruning,
                )
            },
            map_solve_err,
        )?;
        Ok(CoreSolution::from_solution(solution))
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong", edge_costs=None))]
    fn prize_collecting_forest(
        &self,
        py: Python<'_>,
        prizes: PyReadonlyArray1<'_, f64>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<CoreSolution> {
        let pruning = parse_pruning(pruning)?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let constraint_ok = self.num_nodes > 0 && num_trees >= 1 && num_trees <= self.num_nodes;
        let extracted = if constraint_ok {
            extract_dense_or_sparse_prizes(prizes, self.num_nodes)?
        } else {
            ExtractedPrizes::Dense(copy_f64_vec(prizes))
        };
        let solution = with_locked_gil_released(
            py,
            &self.inner,
            "solver",
            move |guard| match extracted {
                ExtractedPrizes::Sparse(entries) => guard
                    .prize_collecting_forest_sparse_with_edge_costs(
                        &entries,
                        costs_vec.as_deref(),
                        num_trees,
                        pruning,
                    ),
                ExtractedPrizes::Dense(dense) => guard.prize_collecting_forest_with_edge_costs(
                    &dense,
                    costs_vec.as_deref(),
                    num_trees,
                    pruning,
                ),
            },
            map_solve_err,
        )?;
        Ok(CoreSolution::from_solution(solution))
    }

    #[pyo3(signature = (prizes, num_trees, pruning="strong", edge_costs=None))]
    fn prize_collecting_forest_sparse(
        &self,
        py: Python<'_>,
        prizes: Vec<(usize, f64)>,
        num_trees: usize,
        pruning: &str,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<CoreSolution> {
        let pruning = parse_pruning(pruning)?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let solution = with_locked_gil_released(
            py,
            &self.inner,
            "solver",
            move |guard| {
                guard.prize_collecting_forest_sparse_with_edge_costs(
                    &prizes,
                    costs_vec.as_deref(),
                    num_trees,
                    pruning,
                )
            },
            map_solve_err,
        )?;
        Ok(CoreSolution::from_solution(solution))
    }

    #[pyo3(signature = (terminals, edge_costs=None))]
    fn steiner_tree(
        &self,
        py: Python<'_>,
        terminals: PyReadonlyArray1<'_, i64>,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<CoreSolution> {
        let terms = copy_usize_vec(terminals, "terminals")?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let solution = with_locked_gil_released(
            py,
            &self.inner,
            "solver",
            move |guard| guard.steiner_tree_with_edge_costs(&terms, costs_vec.as_deref()),
            map_steiner_tree_err,
        )?;
        Ok(CoreSolution::from_solution(solution))
    }

    #[pyo3(signature = (sources, targets=None, cutoff=None, edge_costs=None))]
    fn multi_source_distances<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'_, i64>,
        targets: Option<PyReadonlyArray1<'_, i64>>,
        cutoff: Option<f64>,
        edge_costs: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<DistanceArrays<'py>> {
        let (src, tgts) = extract_distance_inputs(sources, targets)?;
        let costs_vec = edge_costs.map(copy_f64_vec);
        let result = with_locked_gil_released(
            py,
            &self.inner,
            "solver",
            move |guard| {
                guard.multi_source_distances_with_edge_costs(
                    &src,
                    tgts.as_deref(),
                    cutoff,
                    costs_vec.as_deref(),
                )
            },
            map_shortest_path_err,
        )?;
        distance_arrays(py, &result)
    }
}
