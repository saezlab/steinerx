use std::{fmt, sync::Arc};

use crate::{
    Forest, Graph, GrowthError, Problem, ProblemError, PruneError, ScoreError, grow_moats, score,
    strong_prune,
};

/// Result of a high-level prize-collecting Steiner solve.
#[derive(Debug)]
pub struct Solution {
    forest: Forest,
    objective: f64,
}

impl Solution {
    pub fn forest(&self) -> &Forest {
        &self.forest
    }

    pub fn into_forest(self) -> Forest {
        self.forest
    }

    pub fn node_indices(&self) -> &[usize] {
        self.forest.node_indices()
    }

    pub fn edge_indices(&self) -> &[usize] {
        self.forest.edge_indices()
    }

    pub fn num_components(&self) -> usize {
        self.forest.num_components()
    }

    pub fn objective(&self) -> f64 {
        self.objective
    }
}

/// Solves the prize-collecting Steiner tree problem with adaptive GW growth
/// followed by strong pruning.
pub fn prize_collecting_tree(
    graph: Arc<Graph>,
    prizes: Vec<f64>,
    required_node: Option<usize>,
) -> Result<Solution, SolveError> {
    let problem = Problem::tree(graph, prizes, required_node)?;
    solve(&problem)
}

/// Solves the prize-collecting Steiner forest problem for exactly `num_trees`
/// components with adaptive GW growth followed by strong pruning.
pub fn prize_collecting_forest(
    graph: Arc<Graph>,
    prizes: Vec<f64>,
    num_trees: usize,
) -> Result<Solution, SolveError> {
    let problem = Problem::forest(graph, prizes, num_trees)?;
    solve(&problem)
}

fn solve(problem: &Problem) -> Result<Solution, SolveError> {
    let growth = grow_moats(problem)?;
    let forest = strong_prune(growth.candidate(), problem)?;
    let objective = score(&forest, problem)?;
    Ok(Solution { forest, objective })
}

/// Error returned by the high-level Steiner solvers.
#[derive(Debug)]
pub enum SolveError {
    Problem(ProblemError),
    Growth(GrowthError),
    Prune(PruneError),
    Score(ScoreError),
}

impl From<ProblemError> for SolveError {
    fn from(error: ProblemError) -> Self {
        Self::Problem(error)
    }
}

impl From<GrowthError> for SolveError {
    fn from(error: GrowthError) -> Self {
        Self::Growth(error)
    }
}

impl From<PruneError> for SolveError {
    fn from(error: PruneError) -> Self {
        Self::Prune(error)
    }
}

impl From<ScoreError> for SolveError {
    fn from(error: ScoreError) -> Self {
        Self::Score(error)
    }
}

impl fmt::Display for SolveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Problem(error) => error.fmt(formatter),
            Self::Growth(error) => error.fmt(formatter),
            Self::Prune(error) => error.fmt(formatter),
            Self::Score(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for SolveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Problem(error) => Some(error),
            Self::Growth(error) => Some(error),
            Self::Prune(error) => Some(error),
            Self::Score(error) => Some(error),
        }
    }
}
