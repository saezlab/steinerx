use std::{fmt, sync::Arc};

#[cfg(any(test, feature = "bench-internals"))]
use crate::steiner_tree::SteinerTreeStats;
use crate::{
    Constraint, Forest, Graph, GrowthError, MultiSourceDistances, Problem, ProblemError,
    PruneError, ScoreError, ShortestPathError, SteinerTreeError, grow_moats,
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

    /// Returns the selected acyclic subgraph as a [`Forest`].
    pub fn forest(&self) -> &Forest {
        &self.forest
    }

    /// Consumes the solution and returns its underlying [`Forest`].
    pub fn into_forest(self) -> Forest {
        self.forest
    }

    /// Returns the selected dense vertex IDs in strictly ascending order.
    pub fn node_indices(&self) -> &[usize] {
        self.forest.node_indices()
    }

    /// Returns the selected original edge IDs.
    pub fn edge_indices(&self) -> &[usize] {
        self.forest.edge_indices()
    }

    /// Returns the number of connected components (including singleton vertices).
    pub fn num_components(&self) -> usize {
        self.forest.num_components()
    }

    /// Returns the solution objective (selected edge costs plus omitted prizes for
    /// prize-collecting solves, or selected edge cost sum for mandatory-terminal
    /// Steiner trees).
    pub fn objective(&self) -> f64 {
        self.objective
    }
}

/// Reusable solver workspace bound to a shared immutable [`Graph`].
///
/// Lazily allocates only the scratch buffers needed by the algorithms actually
/// invoked (PCST growth, multi-source Dijkstra, Mehlhorn Steiner tree) and
/// shares the Dijkstra workspace between distance queries and Mehlhorn solves.
/// Generation-stamped scratch tables avoid `O(|V| + |E|)` clears between sparse
/// queries.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{Graph, Pruning, Solver};
///
/// let graph = Arc::new(Graph::new(
///     5,
///     vec![[0, 1], [1, 2], [2, 3], [3, 4]],
///     vec![1.0, 1.0, 1.0, 1.0],
/// )?);
/// let mut solver = Solver::new(graph);
///
/// // Consecutive disjoint sparse queries reuse internal buffers cleanly.
/// let first = solver.prize_collecting_tree_sparse(&[(0, 4.0), (1, 4.0)], None, Pruning::Strong)?;
/// assert_eq!(first.node_indices(), &[0, 1]);
/// assert_eq!(first.objective(), 1.0);
///
/// let second = solver.prize_collecting_tree_sparse(&[(3, 5.0), (4, 5.0)], None, Pruning::Strong)?;
/// assert_eq!(second.node_indices(), &[3, 4]);
/// assert_eq!(second.objective(), 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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

    /// Returns a reference to the bound [`Graph`].
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns the shared [`Arc<Graph>`] bound to this solver.
    pub fn graph_arc(&self) -> &Arc<Graph> {
        &self.graph
    }

    fn ensure_growth_workspace<'a>(
        graph: &Graph,
        slot: &'a mut Option<Box<GrowthWorkspace>>,
    ) -> Result<&'a mut GrowthWorkspace, SolveError> {
        if slot.is_none() {
            *slot = Some(Box::new(GrowthWorkspace::try_new(graph)?));
        }
        Ok(slot.as_mut().expect("growth workspace initialized"))
    }

    /// Solves a prize-collecting Steiner tree problem with a dense prize slice.
    pub fn prize_collecting_tree(
        &mut self,
        prizes: &[f64],
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_dense(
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
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_sparse(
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
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_dense(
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
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_sparse(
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
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_sparse_slices(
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
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_sparse_slices(
            &self.graph,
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
    #[cfg(any(test, feature = "bench-internals"))]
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
        Self::ensure_growth_workspace(&self.graph, &mut self.growth)
            .expect("test graph fits workspace capacity")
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
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{Graph, prize_collecting_tree};
///
/// let graph = Arc::new(Graph::new(3, vec![[0, 1], [1, 2]], vec![1.0, 4.0])?);
/// let sol = prize_collecting_tree(graph, vec![5.0, 5.0, 1.0], None)?;
/// assert_eq!(sol.node_indices(), &[0, 1]);
/// assert_eq!(sol.edge_indices(), &[0]);
/// assert_eq!(sol.objective(), 2.0); // edge (0, 1) cost 1.0 + omitted prize 1.0
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{Graph, prize_collecting_forest};
///
/// let graph = Arc::new(Graph::new(3, vec![[0, 1], [1, 2]], vec![1.0, 5.0])?);
/// let sol = prize_collecting_forest(graph, vec![4.0, 4.0, 4.0], 2)?;
/// assert_eq!(sol.num_components(), 2);
/// assert_eq!(sol.node_indices(), &[0, 1, 2]);
/// assert_eq!(sol.edge_indices(), &[0]);
/// assert_eq!(sol.objective(), 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn prize_collecting_forest(
    graph: Arc<Graph>,
    prizes: Vec<f64>,
    num_trees: usize,
) -> Result<Solution, SolveError> {
    let problem = Problem::forest(graph, prizes, num_trees)?;
    solve(&problem, Pruning::Strong)
}

/// Error returned by the high-level Steiner solvers.
#[non_exhaustive]
#[derive(Debug)]
pub enum SolveError {
    /// Invalid problem specification (prize values, constraints, or vertex indices).
    Problem(ProblemError),
    /// Failure during adaptive Goemans–Williamson moat growth.
    Growth(GrowthError),
    /// Failure during Goemans–Williamson or strong pruning.
    Prune(PruneError),
    /// Failure while scoring the resulting forest objective.
    Score(ScoreError),
    /// Failure during mandatory-terminal Steiner tree construction.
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

    #[test]
    fn consecutive_disjoint_workspace_queries_after_errors_match_fresh_solves() {
        use super::{SolveError, Solver};
        use crate::ProblemError;

        let graph = Arc::new(
            Graph::new(
                6,
                vec![[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]],
                vec![1.0, 2.0, 1.5, 1.0, 2.5, 3.0],
            )
            .unwrap(),
        );
        let mut solver = Solver::new(Arc::clone(&graph));

        // 1. Constraint error before prize error.
        assert!(matches!(
            solver.prize_collecting_tree(&[f64::NAN], Some(99), Pruning::Strong),
            Err(SolveError::Problem(ProblemError::RequiredNodeOutOfRange {
                node: 99,
                num_nodes: 6
            }))
        ));
        // 2. Sparse out-of-range node before invalid prize.
        assert!(matches!(
            solver.prize_collecting_tree_sparse(&[(99, -1.0)], None, Pruning::Strong),
            Err(SolveError::Problem(ProblemError::PrizeNodeOutOfRange {
                node_index: 99,
                num_nodes: 6
            }))
        ));
        // 3. Sparse duplicate node after valid entry.
        assert!(matches!(
            solver.prize_collecting_tree_sparse(&[(1, 5.0), (1, 2.0)], None, Pruning::Strong),
            Err(SolveError::Problem(ProblemError::DuplicatePrizeNode {
                node_index: 1
            }))
        ));

        // 4. Consecutive disjoint valid queries (including zero-prize singletons) match fresh solves.
        type SparseTreeQuery<'a> = (&'a [(usize, f64)], Option<usize>);
        let queries: &[SparseTreeQuery<'_>] = &[
            (&[(0, 5.0), (1, 4.0)], None),
            (&[(4, 6.0), (5, 7.0)], None),
            (&[], None),
            (&[(2, -0.0)], Some(2)),
            (&[(3, 10.0)], Some(0)),
        ];
        for &(sparse, req) in queries {
            let mut dense = vec![0.0; 6];
            for &(u, p) in sparse {
                dense[u] = if p == 0.0 { 0.0 } else { p };
            }
            let reused = solver
                .prize_collecting_tree_sparse(sparse, req, Pruning::Strong)
                .unwrap();
            let fresh = solve(
                &Problem::tree(Arc::clone(&graph), dense, req).unwrap(),
                Pruning::Strong,
            )
            .unwrap();
            assert_eq!(reused.node_indices(), fresh.node_indices());
            assert_eq!(reused.edge_indices(), fresh.edge_indices());
            assert_eq!(reused.objective().to_bits(), fresh.objective().to_bits());
        }
    }
}
