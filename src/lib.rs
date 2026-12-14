//! Native graph construction and prize-collecting Steiner routines for SteinerX.

mod batch;
mod collections;
mod execution;
mod forest;
mod graph;
mod growth;
mod problem;
mod score;
mod shortest_path;
mod solver;
mod steiner_tree;
mod storage;

#[cfg(test)]
mod growth_tests;

pub use batch::{BatchError, BatchSolver, BatchSummary, SparsePrizeBatch, TerminalBatch};
pub use forest::{Forest, ForestError, PruneError, gw_prune, strong_prune};
pub use graph::{Graph, GraphError};
pub use growth::{GrowthError, GrowthResult, grow_moats};
pub use problem::{Constraint, Problem, ProblemError};
pub use score::{ScoreError, score};
pub use shortest_path::{MultiSourceDistances, ShortestPathError, multi_source_distances};
pub use solver::{
    Pruning, Solution, SolveError, Solver, prize_collecting_forest, prize_collecting_tree, solve,
};
#[doc(hidden)]
pub use steiner_tree::SteinerTreeStats;
pub use steiner_tree::{SteinerTreeError, steiner_tree};
