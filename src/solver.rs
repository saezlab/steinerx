use std::{fmt, sync::Arc};

use crate::{
    Constraint, Forest, Graph, GrowthError, MultiSourceDistances, Problem, ProblemError,
    PruneError, ScoreError, ShortestPathError, SteinerTreeError, SteinerTreeStats, grow_moats,
    growth::GrowthWorkspace, gw_prune, score, shortest_path::DijkstraWorkspace,
    steiner_tree::MehlhornScratch, strong_prune,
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
/// Lazily allocates only the scratch buffers needed by the algorithms actually
/// invoked (PCST growth, multi-source Dijkstra, Mehlhorn Steiner tree) and
/// shares the Dijkstra workspace between distance queries and Mehlhorn solves.
#[derive(Debug)]
pub struct Solver {
    graph: Arc<Graph>,
    growth: Option<Box<GrowthWorkspace>>,
    dijkstra: Option<Box<DijkstraWorkspace>>,
    mehlhorn: Option<Box<MehlhornScratch>>,
}

impl Solver {
    /// Creates a reusable solver bound to `graph`.
    pub fn new(graph: Arc<Graph>) -> Self {
        Self {
            graph,
            growth: None,
            dijkstra: None,
            mehlhorn: None,
        }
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
        let graph = &self.graph;
        let ws = self
            .growth
            .get_or_insert_with(|| Box::new(GrowthWorkspace::new(graph)));
        ws.solve_dense(graph, prizes, Constraint::Tree { required_node }, pruning)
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
        let graph = &self.graph;
        let ws = self
            .growth
            .get_or_insert_with(|| Box::new(GrowthWorkspace::new(graph)));
        ws.solve_sparse(graph, prizes, Constraint::Tree { required_node }, pruning)
    }

    /// Solves a prize-collecting Steiner forest problem with a dense prize slice.
    pub fn prize_collecting_forest(
        &mut self,
        prizes: &[f64],
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let graph = &self.graph;
        let ws = self
            .growth
            .get_or_insert_with(|| Box::new(GrowthWorkspace::new(graph)));
        ws.solve_dense(graph, prizes, Constraint::Forest { num_trees }, pruning)
    }

    /// Solves a prize-collecting Steiner forest problem with sparse `(node_index, prize)` entries.
    pub fn prize_collecting_forest_sparse(
        &mut self,
        prizes: &[(usize, f64)],
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let graph = &self.graph;
        let ws = self
            .growth
            .get_or_insert_with(|| Box::new(GrowthWorkspace::new(graph)));
        ws.solve_sparse(graph, prizes, Constraint::Forest { num_trees }, pruning)
    }

    pub(crate) fn prize_collecting_tree_sparse_slices(
        &mut self,
        nodes: &[usize],
        prizes: &[f64],
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let graph = &self.graph;
        let ws = self
            .growth
            .get_or_insert_with(|| Box::new(GrowthWorkspace::new(graph)));
        ws.solve_sparse_slices(
            graph,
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
        let graph = &self.graph;
        let ws = self
            .growth
            .get_or_insert_with(|| Box::new(GrowthWorkspace::new(graph)));
        ws.solve_sparse_slices(
            graph,
            nodes,
            prizes,
            Constraint::Forest { num_trees },
            pruning,
        )
    }

    fn ensure_dijkstra_workspace<'a>(
        graph: &Graph,
        slot: &'a mut Option<Box<DijkstraWorkspace>>,
    ) -> Result<&'a mut DijkstraWorkspace, ShortestPathError> {
        if slot.is_none() {
            *slot = Some(Box::new(DijkstraWorkspace::try_new(graph.num_nodes())?));
        }
        Ok(slot.as_mut().expect("dijkstra workspace initialized"))
    }

    /// Solves a mandatory-terminal Steiner tree problem using Mehlhorn's algorithm
    /// (or an exact bidirectional shortest-path search for two distinct terminals),
    /// sharing the lazily initialized Dijkstra workspace with [`Solver::multi_source_distances`].
    pub fn steiner_tree(&mut self, terminals: &[usize]) -> Result<Solution, SteinerTreeError> {
        let graph = &self.graph;
        let dijkstra = Self::ensure_dijkstra_workspace(graph, &mut self.dijkstra)
            .map_err(crate::steiner_tree::map_capacity_err)?;
        let scratch = self
            .mehlhorn
            .get_or_insert_with(|| Box::new(MehlhornScratch::new(graph)));
        scratch.solve(graph, dijkstra, terminals)
    }

    /// Solves a mandatory-terminal Steiner tree problem and returns exploration
    /// counters (`settled_vertices`, `scanned_edges`) alongside the solution.
    ///
    /// Intended for benchmarks and diagnostics; adds no overhead to [`Solver::steiner_tree`].
    #[doc(hidden)]
    pub fn steiner_tree_with_stats(
        &mut self,
        terminals: &[usize],
    ) -> Result<(Solution, SteinerTreeStats), SteinerTreeError> {
        let solution = self.steiner_tree(terminals)?;
        let stats = self
            .mehlhorn
            .as_ref()
            .zip(self.dijkstra.as_ref())
            .map(|(scratch, dijkstra)| scratch.last_stats(&self.graph, dijkstra))
            .unwrap_or(SteinerTreeStats {
                settled_vertices: 0,
                dijkstra_scanned_edges: 0,
                boundary_scanned_edges: 0,
                scanned_edges: 0,
            });
        Ok((solution, stats))
    }

    /// Computes multi-source shortest distances and Voronoi nearest-source labels
    /// from `sources`, reusing the lazily initialized Dijkstra workspace.
    ///
    /// - When `targets` is `Some`, terminates early once all targets settle and
    ///   returns entries aligned with `targets`.
    /// - When `cutoff` is `Some(limit)` (finite and `>= 0.0`), a vertex is
    ///   included iff its correctly rounded IEEE-754 `f64` shortest-path
    ///   distance is `<= limit` (vertices beyond `limit` report `f64::INFINITY`
    ///   and `None`). Passing a returned finite distance back as `cutoff`
    ///   always includes that vertex.
    /// - Exported distances are correctly rounded to nearest-even `f64` and
    ///   nearest-source labels reflect exact path-cost ordering.
    pub fn multi_source_distances(
        &mut self,
        sources: &[usize],
        targets: Option<&[usize]>,
        cutoff: Option<f64>,
    ) -> Result<MultiSourceDistances, ShortestPathError> {
        let graph = &self.graph;
        let dijkstra = Self::ensure_dijkstra_workspace(graph, &mut self.dijkstra)?;
        dijkstra.search(graph, sources, targets, cutoff, true)?;
        let costs = graph.edge_costs();
        Ok(match targets {
            Some(tgts) => dijkstra.export_for_targets(tgts, costs),
            None => dijkstra.export_dense(costs),
        })
    }

    #[cfg(test)]
    pub(crate) fn force_generation_near_wrap(&mut self) {
        let graph = &self.graph;
        self.growth
            .get_or_insert_with(|| Box::new(GrowthWorkspace::new(graph)))
            .force_generation_near_wrap();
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
    SteinerTree(SteinerTreeError),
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

impl From<SteinerTreeError> for SolveError {
    fn from(error: SteinerTreeError) -> Self {
        Self::SteinerTree(error)
    }
}

impl fmt::Display for SolveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Problem(error) => error.fmt(formatter),
            Self::Growth(error) => error.fmt(formatter),
            Self::Prune(error) => error.fmt(formatter),
            Self::Score(error) => error.fmt(formatter),
            Self::SteinerTree(error) => error.fmt(formatter),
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
            Self::SteinerTree(error) => Some(error),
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
