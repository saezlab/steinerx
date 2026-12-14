use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use steinerx::experimental::{GrowthError, ProblemError, PruneError, ScoreError};
use steinerx::{
    BatchError, ForestError, GraphError, ShortestPathError, SolveError, SteinerTreeError,
};

fn is_growth_overflow(err: &GrowthError) -> bool {
    matches!(
        err,
        GrowthError::NonFinitePrizeSum { .. }
            | GrowthError::NonFiniteMoat { .. }
            | GrowthError::NonFiniteDeactivationTime { .. }
            | GrowthError::NonFiniteEventTime { .. }
            | GrowthError::CapacityExceeded { .. }
    )
}

pub(crate) fn is_solve_overflow(err: &SolveError) -> bool {
    match err {
        SolveError::Growth(e) => is_growth_overflow(e),
        SolveError::Prune(PruneError::PayoffOverflow(_)) => true,
        SolveError::Score(ScoreError::ObjectiveOverflow) => true,
        SolveError::SteinerTree(
            SteinerTreeError::CostOverflow | SteinerTreeError::CapacityExceeded { .. },
        ) => true,
        _ => false,
    }
}

pub(crate) fn map_graph_err(err: GraphError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub(crate) fn map_forest_err(err: ForestError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub(crate) fn map_problem_err(err: ProblemError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub(crate) fn map_growth_err(err: GrowthError) -> PyErr {
    if is_growth_overflow(&err) {
        PyOverflowError::new_err(err.to_string())
    } else {
        PyValueError::new_err(err.to_string())
    }
}

pub(crate) fn map_prune_err(err: PruneError) -> PyErr {
    match err {
        PruneError::PayoffOverflow(_) => PyOverflowError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

pub(crate) fn map_score_err(err: ScoreError) -> PyErr {
    match err {
        ScoreError::ObjectiveOverflow => PyOverflowError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

pub(crate) fn map_steiner_tree_err(err: SteinerTreeError) -> PyErr {
    match err {
        SteinerTreeError::CostOverflow | SteinerTreeError::CapacityExceeded { .. } => {
            PyOverflowError::new_err(err.to_string())
        }
        _ => PyValueError::new_err(err.to_string()),
    }
}

pub(crate) fn map_shortest_path_err(err: ShortestPathError) -> PyErr {
    match err {
        ShortestPathError::DistanceOverflow { .. } | ShortestPathError::CapacityExceeded { .. } => {
            PyOverflowError::new_err(err.to_string())
        }
        _ => PyValueError::new_err(err.to_string()),
    }
}

pub(crate) fn map_solve_err(err: SolveError) -> PyErr {
    if is_solve_overflow(&err) {
        PyOverflowError::new_err(err.to_string())
    } else {
        PyValueError::new_err(err.to_string())
    }
}

pub(crate) fn map_batch_err(err: BatchError) -> PyErr {
    match &err {
        BatchError::QueryFailed { source, .. } if is_solve_overflow(source) => {
            PyOverflowError::new_err(err.to_string())
        }
        BatchError::WorkerPanicked { .. } => PyRuntimeError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

pub(crate) fn with_locked_gil_released<S, T, E, F, M>(
    py: Python<'_>,
    mutex: &Arc<Mutex<S>>,
    label: &'static str,
    op: F,
    map_err: M,
) -> PyResult<T>
where
    S: Send,
    T: Send,
    E: Send,
    F: FnOnce(&mut S) -> Result<T, E> + Send,
    M: FnOnce(E) -> PyErr,
{
    let mutex_arc = Arc::clone(mutex);
    let locked_result: Result<Result<T, E>, &'static str> = py.allow_threads(move || {
        let mut guard = mutex_arc.lock().map_err(|_| label)?;
        Ok(op(&mut guard))
    });
    match locked_result {
        Ok(res) => res.map_err(map_err),
        Err(name) => Err(PyRuntimeError::new_err(format!("{name} mutex poisoned"))),
    }
}
