//! Fast Steiner tree, prize-collecting Steiner tree/forest, directed Steiner
//! arborescence, and multi-source shortest-path routines on weighted undirected
//! and directed graphs.
//!
//! # Quick Start
//!
//! Build an immutable [`Graph`] (undirected) or [`DiGraph`] (directed) once and
//! run one-shot solves or reuse a [`Solver`] / [`DiSolver`] workspace across
//! repeated queries:
//!
//! ```
//! use std::sync::Arc;
//! use steinerx::{
//!     DiGraph, Graph, Pruning, RootSpec, Solver, multi_source_distances,
//!     prize_collecting_arborescence, steiner_tree,
//! };
//!
//! let graph = Arc::new(Graph::new(
//!     4,
//!     vec![[0, 1], [1, 2], [2, 3], [0, 3]],
//!     vec![1.0, 1.5, 1.0, 4.0],
//! )?);
//!
//! // Reusable workspace for prize-collecting trees, Steiner trees, and distances.
//! let mut solver = Solver::new(Arc::clone(&graph));
//! let pcst = solver.prize_collecting_tree_sparse(&[(0, 5.0), (2, 5.0)], None, Pruning::Strong)?;
//! assert_eq!(pcst.node_indices(), &[0, 1, 2]);
//! assert_eq!(pcst.objective(), 2.5);
//!
//! // Mandatory-terminal Steiner tree (Mehlhorn 2-approximation; exact for 2 terminals).
//! let st = steiner_tree(Arc::clone(&graph), &[0, 2, 3])?;
//! assert_eq!(st.objective(), 3.5);
//!
//! // Multi-source shortest distances and Voronoi nearest-source labels.
//! let dists = multi_source_distances(&graph, &[0, 3], None, None)?;
//! assert_eq!(dists.distances(), &[0.0, 1.0, 1.0, 0.0]);
//!
//! // Directed prize-collecting Steiner arborescence with certified dual lower bound.
//! let dg = Arc::new(DiGraph::new(
//!     4,
//!     vec![[0, 1], [1, 2], [1, 3]],
//!     vec![1.0, 1.0, 1.0],
//! )?);
//! let arb = prize_collecting_arborescence(
//!     dg,
//!     vec![0.0, 0.0, 5.0, 5.0],
//!     vec![],
//!     RootSpec::Fixed(0),
//!     Default::default(),
//! )?;
//! assert_eq!(arb.objective(), 3.0);
//! assert_eq!(arb.dual_bound(), Some(3.0));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Feature Flags
//!
//! - Default build (`default = []`): zero external crate dependencies.
//! - `petgraph`: enables `PetgraphSnapshot`, `PetgraphDiSnapshot`, and
//!   `PetgraphMapError` for converting undirected and directed
//!   `petgraph::Graph` and `petgraph::stable_graph::StableGraph` instances into
//!   immutable [`Graph`] / [`DiGraph`] snapshots and fallibly mapping solutions
//!   back to source indices.
//! - `bench-internals`: exposes internal Mehlhorn exploration diagnostics for
//!   benchmark harnesses.
//!
//! Low-level composable undirected (`Constraint`, `Problem`, `grow_moats`,
//! `strong_prune`, `gw_prune`, `score`, `solve`) and directed (`DirectedProblem`,
//! `DualAscentResult`, `dual_ascent`, `extract_arborescence`,
//! `directed_strong_prune`, `score_directed`) stages live in [`experimental`].
//! All public error enums are `#[non_exhaustive]`.

#![warn(missing_docs)]

mod batch;
mod collections;
mod digraph;
mod directed;
mod execution;
mod forest;
mod graph;
mod growth;
#[cfg(feature = "petgraph")]
mod petgraph_adapter;
mod problem;
mod score;
mod shortest_path;
mod solver;
mod steiner_tree;
mod storage;

#[cfg(test)]
mod growth_tests;

pub use batch::{
    BatchCounts, BatchError, BatchMasks, BatchSolver, BatchSummary, SparsePrizeBatch, TerminalBatch,
};
pub use digraph::{DiGraph, Orientation};
pub use directed::{
    Arborescence, ArborescenceError, DiBatchSolver, DiSolver, DirectedBatchCounts,
    DirectedBatchError, DirectedBatchMasks, DirectedBatchSummary, DirectedSolution,
    DirectedSolveError, DirectedSolveOptions, Extractor, RootSpec, prize_collecting_arborescence,
    steiner_arborescence,
};
pub use forest::{Forest, ForestError};
pub use graph::{EdgeCosts, Graph, GraphError};
#[cfg(feature = "petgraph")]
pub use petgraph_adapter::{PetgraphDiSnapshot, PetgraphMapError, PetgraphSnapshot};
pub use shortest_path::{
    MultiSourceDistances, ShortestPathError, directed_multi_source_distances,
    multi_source_distances,
};
pub use solver::{
    Pruning, Solution, SolveError, Solver, prize_collecting_forest, prize_collecting_tree,
};
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub use steiner_tree::SteinerTreeStats;
pub use steiner_tree::{SteinerTreeError, steiner_tree};

// Crate-internal re-exports so core submodules keep resolving these paths without churn.
pub(crate) use forest::{PruneError, gw_prune, strong_prune};
pub(crate) use growth::{GrowthError, GrowthResult, grow_moats};
pub(crate) use problem::{Constraint, Problem, ProblemError};
pub(crate) use score::{ScoreError, score};
#[cfg(test)]
pub(crate) use solver::solve;

/// Low-level composable prize-collecting Steiner pipeline stages.
///
/// Mirrors Python's `steinerx.experimental` module for callers that want direct
/// access to problem construction, adaptive Goemans–Williamson moat growth,
/// pruning, and exact objective scoring as separate steps.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::Graph;
/// use steinerx::experimental::{Problem, grow_moats, gw_prune, score, strong_prune};
///
/// let graph = Arc::new(Graph::new(3, vec![[0, 1], [1, 2]], vec![1.0, 3.0])?);
/// let problem = Problem::tree(Arc::clone(&graph), vec![5.0, 0.0, 2.0], None)?;
///
/// let growth = grow_moats(&problem)?;
/// let strong = strong_prune(growth.candidate(), &problem)?;
/// let gw = gw_prune(&growth)?;
///
/// let strong_obj = score(&strong, &problem)?;
/// let gw_obj = score(&gw, &problem)?;
/// assert!(strong_obj <= gw_obj);
/// assert_eq!(strong.node_indices(), &[0]);
/// assert_eq!(strong_obj, 2.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod experimental {
    pub use crate::directed::{
        DirectedProblem, DirectedProblemError, DirectedPruneError, DirectedScoreError,
        DualAscentError, DualAscentResult, ExtractError, directed_strong_prune, dual_ascent,
        extract_arborescence, score_directed, solve_directed, solve_directed_with_extractor,
        solve_directed_with_options,
    };
    pub use crate::forest::{PruneError, gw_prune, strong_prune};
    pub use crate::growth::{GrowthError, GrowthResult, grow_moats};
    pub use crate::problem::{Constraint, Problem, ProblemError};
    pub use crate::score::{ScoreError, score};
    pub use crate::solver::solve;
}
