//! PyO3 + `rust-numpy` extension module (`steinerx._core`).
//!
//! Configured with PyO3 0.23 (`abi3-py311`) and `rust-numpy` 0.23 to target the
//! Python 3.11+ limited API and NumPy 1.26+ / 2.x. All native solver work runs
//! inside `Python::allow_threads` so the GIL is released during computation.

mod arrays;
mod batch;
mod directed;
mod errors;
mod experimental;
mod graph;
mod results;
mod solver;

use pyo3::prelude::*;

use crate::batch::CoreBatchSolver;
use crate::directed::{
    CoreArborescence, CoreDiBatchSolver, CoreDiGraph, CoreDiSolver, CoreDirectedBatchCounts,
    CoreDirectedBatchMasks, CoreDirectedBatchSummary, CoreDirectedProblem, CoreDirectedSolution,
    CoreDualAscentResult, py_directed_multi_source_distances, py_directed_strong_prune,
    py_dual_ascent, py_extract_arborescence, py_prize_collecting_arborescence,
    py_prize_collecting_arborescence_sparse, py_score_directed, py_steiner_arborescence,
};
use crate::errors::InfeasibleError;
use crate::experimental::{
    CoreGrowthResult, CoreProblem, py_grow_moats, py_gw_prune, py_score, py_strong_prune,
};
use crate::graph::CoreGraph;
use crate::results::{CoreBatchCounts, CoreBatchMasks, CoreBatchSummary, CoreForest, CoreSolution};
use crate::solver::{
    CoreSolver, py_multi_source_distances, py_prize_collecting_forest,
    py_prize_collecting_forest_sparse, py_prize_collecting_tree, py_prize_collecting_tree_sparse,
    py_steiner_tree,
};

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("InfeasibleError", m.py().get_type::<InfeasibleError>())?;
    m.add_class::<CoreGraph>()?;
    m.add_class::<CoreDiGraph>()?;
    m.add_class::<CoreForest>()?;
    m.add_class::<CoreArborescence>()?;
    m.add_class::<CoreSolution>()?;
    m.add_class::<CoreDirectedSolution>()?;
    m.add_class::<CoreSolver>()?;
    m.add_class::<CoreDiSolver>()?;
    m.add_class::<CoreBatchSummary>()?;
    m.add_class::<CoreBatchMasks>()?;
    m.add_class::<CoreBatchCounts>()?;
    m.add_class::<CoreDirectedBatchSummary>()?;
    m.add_class::<CoreDirectedBatchMasks>()?;
    m.add_class::<CoreDirectedBatchCounts>()?;
    m.add_class::<CoreBatchSolver>()?;
    m.add_class::<CoreDiBatchSolver>()?;
    m.add_class::<CoreProblem>()?;
    m.add_class::<CoreDirectedProblem>()?;
    m.add_class::<CoreGrowthResult>()?;
    m.add_class::<CoreDualAscentResult>()?;
    m.add_function(wrap_pyfunction!(py_grow_moats, m)?)?;
    m.add_function(wrap_pyfunction!(py_gw_prune, m)?)?;
    m.add_function(wrap_pyfunction!(py_strong_prune, m)?)?;
    m.add_function(wrap_pyfunction!(py_score, m)?)?;
    m.add_function(wrap_pyfunction!(py_dual_ascent, m)?)?;
    m.add_function(wrap_pyfunction!(py_extract_arborescence, m)?)?;
    m.add_function(wrap_pyfunction!(py_directed_strong_prune, m)?)?;
    m.add_function(wrap_pyfunction!(py_score_directed, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_tree, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_tree_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_forest, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_forest_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(py_steiner_tree, m)?)?;
    m.add_function(wrap_pyfunction!(py_multi_source_distances, m)?)?;
    m.add_function(wrap_pyfunction!(py_prize_collecting_arborescence, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_prize_collecting_arborescence_sparse,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_steiner_arborescence, m)?)?;
    m.add_function(wrap_pyfunction!(py_directed_multi_source_distances, m)?)?;
    Ok(())
}
