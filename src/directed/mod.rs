//! Directed Steiner arborescence types and composable solver stages.

mod arborescence;
mod batch;
mod di_solver;
mod dual_ascent;
mod extract;
mod problem;
mod pruning;
mod score;
mod screening;
mod solver;
mod workspace;

#[cfg(test)]
mod tests;

pub use arborescence::{Arborescence, ArborescenceError};
pub use batch::{
    DiBatchSolver, DirectedBatchCounts, DirectedBatchError, DirectedBatchMasks,
    DirectedBatchSummary,
};
pub use di_solver::DiSolver;
pub use dual_ascent::{DualAscentError, DualAscentResult, dual_ascent};
pub use extract::{ExtractError, Extractor, extract_arborescence};
pub use problem::{DirectedProblem, DirectedProblemError, RootSpec};
pub use pruning::{DirectedPruneError, directed_strong_prune};
pub use score::{DirectedScoreError, score_directed};
pub use solver::{
    DirectedSolution, DirectedSolveError, DirectedSolveOptions, prize_collecting_arborescence,
    solve_directed, solve_directed_with_extractor, solve_directed_with_options,
    steiner_arborescence,
};

pub(crate) use dual_ascent::dual_ascent_fixed_in_workspace;
pub(crate) use extract::extract_arborescence_in_workspace;
pub(crate) use pruning::directed_strong_prune_validated;
pub(crate) use score::{
    score_directed_sparse_validated, score_directed_sparse_validated_with_floor,
};
pub(crate) use workspace::DirectedWorkspace;
