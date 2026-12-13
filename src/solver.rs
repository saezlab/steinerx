use std::{fmt, sync::Arc};

use crate::{
    Constraint, Forest, Graph, GrowthError, Problem, ProblemError, PruneError, ScoreError,
    grow_moats, growth::GrowthWorkspace, gw_prune, score, strong_prune,
};

/// Pruning strategy applied after adaptive Goemans-Williamson moat growth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pruning {
    /// Exact optimal subtree DP inside each surviving component (default).
    #[default]
    Strong,
    /// Goemans-Williamson reverse-delete pruning.
    Gw,
}

/// Result of a high-level prize-collecting Steiner solve.
#[derive(Debug)]
pub struct Solution {
    forest: Forest,
    objective: f64,
}

impl Solution {
    pub(crate) fn from_parts(forest: Forest, objective: f64) -> Self {
        Self { forest, objective }
    }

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

/// Reusable solver workspace bound to a shared immutable [`Graph`].
///
/// Retains generation-stamped scratch storage across repeated queries so
/// sparse-prize solves avoid per-query O(n + m) allocation and dense array
/// initialization, scaling with the explored region of the graph.
#[derive(Debug)]
pub struct Solver {
    graph: Arc<Graph>,
    workspace: GrowthWorkspace,
}

impl Solver {
    /// Creates a reusable solver workspace for `graph`.
    pub fn new(graph: Arc<Graph>) -> Self {
        let workspace = GrowthWorkspace::new(&graph);
        Self { graph, workspace }
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn graph_arc(&self) -> &Arc<Graph> {
        &self.graph
    }

    /// Solves a prize-collecting Steiner tree problem with a dense prize slice.
    pub fn prize_collecting_tree(
        &mut self,
        prizes: &[f64],
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        self.workspace.solve_dense(
            &self.graph,
            prizes,
            Constraint::Tree { required_node },
            pruning,
        )
    }

    /// Solves a prize-collecting Steiner tree problem with sparse `(node_index, prize)` entries.
    ///
    /// Unlisted vertices have prize `0.0`. Duplicate or out-of-range vertex IDs
    /// return [`SolveError::Problem`].
    pub fn prize_collecting_tree_sparse(
        &mut self,
        prizes: &[(usize, f64)],
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        self.workspace.solve_sparse(
            &self.graph,
            prizes,
            Constraint::Tree { required_node },
            pruning,
        )
    }

    /// Solves a prize-collecting Steiner forest problem with a dense prize slice.
    pub fn prize_collecting_forest(
        &mut self,
        prizes: &[f64],
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        self.workspace.solve_dense(
            &self.graph,
            prizes,
            Constraint::Forest { num_trees },
            pruning,
        )
    }

    /// Solves a prize-collecting Steiner forest problem with sparse `(node_index, prize)` entries.
    pub fn prize_collecting_forest_sparse(
        &mut self,
        prizes: &[(usize, f64)],
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        self.workspace.solve_sparse(
            &self.graph,
            prizes,
            Constraint::Forest { num_trees },
            pruning,
        )
    }

    pub(crate) fn prize_collecting_tree_sparse_slices(
        &mut self,
        nodes: &[usize],
        prizes: &[f64],
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        self.workspace.solve_sparse_slices(
            &self.graph,
            nodes,
            prizes,
            Constraint::Tree { required_node },
            pruning,
        )
    }

    pub(crate) fn prize_collecting_forest_sparse_slices(
        &mut self,
        nodes: &[usize],
        prizes: &[f64],
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        self.workspace.solve_sparse_slices(
            &self.graph,
            nodes,
            prizes,
            Constraint::Forest { num_trees },
            pruning,
        )
    }

    #[cfg(test)]
    pub(crate) fn force_generation_near_wrap(&mut self) {
        self.workspace.force_generation_near_wrap();
    }
}

/// Solves a prize-collecting Steiner problem using adaptive GW growth followed
/// by the requested pruning strategy.
pub fn solve(problem: &Problem, pruning: Pruning) -> Result<Solution, SolveError> {
    let growth = grow_moats(problem)?;
    let forest = match pruning {
        Pruning::Strong => strong_prune(growth.candidate(), problem)?,
        Pruning::Gw => gw_prune(&growth)?,
    };
    let objective = score(&forest, problem)?;
    Ok(Solution { forest, objective })
}

/// Solves the prize-collecting Steiner tree problem with adaptive GW growth
/// followed by strong pruning.
pub fn prize_collecting_tree(
    graph: Arc<Graph>,
    prizes: Vec<f64>,
    required_node: Option<usize>,
) -> Result<Solution, SolveError> {
    let problem = Problem::tree(graph, prizes, required_node)?;
    solve(&problem, Pruning::Strong)
}

/// Solves the prize-collecting Steiner forest problem for exactly `num_trees`
/// components with adaptive GW growth followed by strong pruning.
pub fn prize_collecting_forest(
    graph: Arc<Graph>,
    prizes: Vec<f64>,
    num_trees: usize,
) -> Result<Solution, SolveError> {
    let problem = Problem::forest(graph, prizes, num_trees)?;
    solve(&problem, Pruning::Strong)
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{Pruning, prize_collecting_tree, solve};
    use crate::{Graph, Problem};

    #[test]
    fn solve_supports_strong_and_gw_pruning() {
        // Two active clusters merge at t = 1.5 (< p1 = 2.0):
        // GW pruning retains both (obj = 3.0), while strong pruning drops node 1 (obj = 2.0).
        let graph = Arc::new(Graph::new(2, vec![[0, 1]], vec![3.0]).unwrap());
        let problem = Problem::tree(Arc::clone(&graph), vec![10.0, 2.0], None).unwrap();

        let strong = solve(&problem, Pruning::Strong).unwrap();
        let gw = solve(&problem, Pruning::Gw).unwrap();
        let default_tree = prize_collecting_tree(graph, vec![10.0, 2.0], None).unwrap();

        assert_eq!(strong.node_indices(), &[0]);
        assert!(strong.edge_indices().is_empty());
        assert_eq!(strong.objective(), 2.0);
        assert_eq!(default_tree.node_indices(), strong.node_indices());
        assert_eq!(default_tree.objective(), strong.objective());

        assert_eq!(gw.node_indices(), &[0, 1]);
        assert_eq!(gw.edge_indices(), &[0]);
        assert_eq!(gw.objective(), 3.0);
    }
}
