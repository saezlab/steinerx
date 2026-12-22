use std::{fmt, sync::Arc};

#[cfg(any(test, feature = "bench-internals"))]
use crate::steiner_tree::SteinerTreeStats;
use crate::{
    Constraint, Forest, Graph, GrowthError, MultiSourceDistances, Problem, ProblemError,
    PruneError, ScoreError, ShortestPathError, SteinerTreeError,
    graph::{CostSlice, EdgeCostError, WeightedAdjacency, validate_and_canonicalize_edge_costs},
    grow_moats,
    growth::{GrowthWorkspace, InternalPruning, RawSelection, policy::lazy_csr_eligible},
    gw_prune,
    problem::{validate_and_canonicalize_prize, validate_dense_prize_len},
    score,
    shortest_path::DijkstraWorkspace,
    steiner_tree::MehlhornScratch,
    strong_prune,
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
    ///
    /// Note that for solves using per-query or shared edge-cost overrides
    /// (`*_with_edge_costs`), `forest().graph().edge_costs()` still refers to
    /// the base graph's default costs, while [`Solution::objective`] reflects
    /// the overridden costs used for the solve.
    pub fn forest(&self) -> &Forest {
        &self.forest
    }

    /// Consumes the solution and returns its underlying [`Forest`].
    ///
    /// See [`Solution::forest`] regarding overridden edge costs.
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
    canonical_costs: Vec<f64>,
}

impl Solver {
    /// Creates a reusable solver bound to `graph`.
    pub fn new(graph: Arc<Graph>) -> Self {
        Self {
            graph,
            growth: None,
            dijkstra: None,
            mehlhorn: None,
            canonical_costs: Vec::new(),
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
        self.prize_collecting_tree_with_edge_costs(prizes, None, required_node, pruning)
    }

    /// Solves a prize-collecting Steiner tree problem with a dense prize slice
    /// and optional per-query edge-cost overrides.
    pub fn prize_collecting_tree_with_edge_costs(
        &mut self,
        prizes: &[f64],
        edge_costs: Option<&[f64]>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_dense_with_costs(
            &self.graph,
            CostSlice::from_optional(edge_costs),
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
        self.prize_collecting_tree_sparse_with_edge_costs(prizes, None, required_node, pruning)
    }

    /// Solves a prize-collecting Steiner tree problem with sparse `(node_index, prize)` entries
    /// and optional per-query edge-cost overrides.
    pub fn prize_collecting_tree_sparse_with_edge_costs(
        &mut self,
        prizes: &[(usize, f64)],
        edge_costs: Option<&[f64]>,
        required_node: Option<usize>,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_sparse_with_costs(
            &self.graph,
            CostSlice::from_optional(edge_costs),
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
        self.prize_collecting_forest_with_edge_costs(prizes, None, num_trees, pruning)
    }

    /// Solves a prize-collecting Steiner forest problem with a dense prize slice
    /// and optional per-query edge-cost overrides.
    pub fn prize_collecting_forest_with_edge_costs(
        &mut self,
        prizes: &[f64],
        edge_costs: Option<&[f64]>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_dense_with_costs(
            &self.graph,
            CostSlice::from_optional(edge_costs),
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
        self.prize_collecting_forest_sparse_with_edge_costs(prizes, None, num_trees, pruning)
    }

    /// Solves a prize-collecting Steiner forest problem with sparse `(node_index, prize)` entries
    /// and optional per-query edge-cost overrides.
    pub fn prize_collecting_forest_sparse_with_edge_costs(
        &mut self,
        prizes: &[(usize, f64)],
        edge_costs: Option<&[f64]>,
        num_trees: usize,
        pruning: Pruning,
    ) -> Result<Solution, SolveError> {
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_sparse_with_costs(
            &self.graph,
            CostSlice::from_optional(edge_costs),
            prizes,
            Constraint::Forest { num_trees },
            pruning,
        )
    }

    pub(crate) fn prize_collecting_dense_to_scratch(
        &mut self,
        edge_costs: CostSlice<'_>,
        prizes: &[f64],
        constraint: Constraint,
        pruning: InternalPruning,
    ) -> Result<RawSelection<'_>, SolveError> {
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_dense_to_scratch(self.graph.as_ref(), edge_costs, prizes, constraint, pruning)
    }

    pub(crate) fn prize_collecting_sparse_slices_to_scratch(
        &mut self,
        edge_costs: CostSlice<'_>,
        nodes: &[usize],
        prizes: &[f64],
        constraint: Constraint,
        pruning: InternalPruning,
    ) -> Result<RawSelection<'_>, SolveError> {
        let ws = Self::ensure_growth_workspace(&self.graph, &mut self.growth)?;
        ws.solve_sparse_slices_to_scratch(
            self.graph.as_ref(),
            edge_costs,
            nodes,
            prizes,
            constraint,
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
        self.steiner_tree_with_edge_costs(terminals, None)
    }

    /// Solves a mandatory-terminal Steiner tree problem with optional per-query
    /// edge-cost overrides.
    pub fn steiner_tree_with_edge_costs(
        &mut self,
        terminals: &[usize],
        edge_costs: Option<&[f64]>,
    ) -> Result<Solution, SteinerTreeError> {
        let graph = &self.graph;
        let dijkstra = Self::ensure_dijkstra_workspace(graph, &mut self.dijkstra)
            .map_err(crate::steiner_tree::map_capacity_err)?;
        let scratch = self
            .mehlhorn
            .get_or_insert_with(|| Box::new(MehlhornScratch::new(graph)));
        scratch.solve_with_costs(
            graph,
            CostSlice::from_optional(edge_costs),
            dijkstra,
            terminals,
        )
    }

    pub(crate) fn steiner_tree_to_scratch(
        &mut self,
        terminals: &[usize],
        edge_costs: CostSlice<'_>,
    ) -> Result<RawSelection<'_>, SteinerTreeError> {
        let graph = &self.graph;
        let dijkstra = Self::ensure_dijkstra_workspace(graph, &mut self.dijkstra)
            .map_err(crate::steiner_tree::map_capacity_err)?;
        let scratch = self
            .mehlhorn
            .get_or_insert_with(|| Box::new(MehlhornScratch::new(graph)));
        scratch.solve_to_scratch(graph.as_ref(), edge_costs, dijkstra, terminals)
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
        self.multi_source_distances_with_edge_costs(sources, targets, cutoff, None)
    }

    /// Computes multi-source shortest distances and Voronoi nearest-source labels
    /// with optional per-query edge-cost overrides.
    pub fn multi_source_distances_with_edge_costs(
        &mut self,
        sources: &[usize],
        targets: Option<&[usize]>,
        cutoff: Option<f64>,
        edge_costs: Option<&[f64]>,
    ) -> Result<MultiSourceDistances, ShortestPathError> {
        let graph = &self.graph;
        let dijkstra = Self::ensure_dijkstra_workspace(graph, &mut self.dijkstra)?;
        let costs = match edge_costs {
            None => graph.edge_costs(),
            Some(override_costs) => validate_and_canonicalize_edge_costs(
                override_costs,
                graph.num_edges(),
                &mut self.canonical_costs,
            )
            .map_err(|err| match err {
                EdgeCostError::LengthMismatch {
                    num_edges,
                    num_costs,
                } => ShortestPathError::EdgeCostLengthMismatch {
                    num_edges,
                    num_costs,
                },
                EdgeCostError::InvalidCost { edge_index, cost } => {
                    ShortestPathError::InvalidEdgeCost { edge_index, cost }
                }
            })?,
        };
        let view = WeightedAdjacency::new(graph.as_ref(), costs);
        dijkstra.search(&view, sources, targets, cutoff, true)?;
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

/// Extracts sparse positive `(node_index, prize)` entries from a dense slice if
/// the positive count stays below `num_nodes / 4`, returning `Ok(None)` when
/// the input is dense. Validates all entries before returning `Ok(Some(_))`.
fn try_extract_sparse_prizes(
    num_nodes: usize,
    prizes: &[f64],
) -> Result<Option<Vec<(usize, f64)>>, ProblemError> {
    const SIGN_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;

    validate_dense_prize_len(num_nodes, prizes.len())?;
    let sparse_limit = num_nodes / 4;
    let mut sparse = Vec::new();
    let chunks = prizes.chunks_exact(8);
    let rem_start = chunks.len() * 8;
    for (chunk_idx, chunk) in chunks.enumerate() {
        let any_nonzero = (chunk[0].to_bits()
            | chunk[1].to_bits()
            | chunk[2].to_bits()
            | chunk[3].to_bits()
            | chunk[4].to_bits()
            | chunk[5].to_bits()
            | chunk[6].to_bits()
            | chunk[7].to_bits())
            & SIGN_MASK;
        if any_nonzero == 0 {
            continue;
        }
        let base = chunk_idx * 8;
        for (offset, &raw) in chunk.iter().enumerate() {
            if raw == 0.0 {
                continue;
            }
            let prize = validate_and_canonicalize_prize(base + offset, raw)?;
            if sparse.len() >= sparse_limit {
                return Ok(None);
            }
            sparse.push((base + offset, prize));
        }
    }
    for (offset, &raw) in prizes[rem_start..].iter().enumerate() {
        if raw == 0.0 {
            continue;
        }
        let prize = validate_and_canonicalize_prize(rem_start + offset, raw)?;
        if sparse.len() >= sparse_limit {
            return Ok(None);
        }
        sparse.push((rem_start + offset, prize));
    }
    Ok(Some(sparse))
}

fn solve_one_shot(
    graph: Arc<Graph>,
    prizes: Vec<f64>,
    constraint: Constraint,
) -> Result<Solution, SolveError> {
    let num_nodes = graph.num_nodes();
    constraint.validate(num_nodes)?;
    if lazy_csr_eligible(num_nodes, graph.num_edges()) {
        if let Some(sparse) = try_extract_sparse_prizes(num_nodes, &prizes)? {
            let mut solver = Solver::new(graph);
            return match constraint {
                Constraint::Tree { required_node } => {
                    solver.prize_collecting_tree_sparse(&sparse, required_node, Pruning::Strong)
                }
                Constraint::Forest { num_trees } => {
                    solver.prize_collecting_forest_sparse(&sparse, num_trees, Pruning::Strong)
                }
            };
        }
    }
    let problem = match constraint {
        Constraint::Tree { required_node } => Problem::tree(graph, prizes, required_node)?,
        Constraint::Forest { num_trees } => Problem::forest(graph, prizes, num_trees)?,
    };
    solve(&problem, Pruning::Strong)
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
    solve_one_shot(graph, prizes, Constraint::Tree { required_node })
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
    solve_one_shot(graph, prizes, Constraint::Forest { num_trees })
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

    #[test]
    fn one_shot_sparse_fast_path_matches_problem_solve_and_error_precedence() {
        use super::{SolveError, prize_collecting_forest, prize_collecting_tree, solve};
        use crate::{Graph, Problem, ProblemError, Pruning};

        // 133 nodes (not a multiple of 8 -> exercises both 8-wide chunks and tail)
        // and 266 edges (>= LAZY_CSR_MIN_EDGES).
        let n = 133usize;
        let mut edges = Vec::with_capacity(2 * n);
        let mut costs = Vec::with_capacity(2 * n);
        for i in 0..n {
            edges.push([i, (i + 1) % n]);
            costs.push(1.0 + (i as f64) * 0.013);
            edges.push([i, (i + 7) % n]);
            costs.push(2.1 + (i as f64) * 0.017);
        }
        let graph = Arc::new(Graph::new(n, edges, costs).unwrap());

        // Sparse, all-zero (with -0.0), and dense (> n/4) cases match Problem + solve exactly.
        let mut sparse_prizes = vec![-0.0; n];
        for &(u, p) in &[(0, 9.5), (7, 8.0), (15, 7.25), (132, 11.0)] {
            sparse_prizes[u] = p;
        }
        let all_zero = vec![-0.0; n];
        let dense_prizes: Vec<f64> = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    2.0 + (i % 5) as f64
                } else {
                    0.0
                }
            })
            .collect();

        for prizes in [&sparse_prizes, &all_zero, &dense_prizes] {
            for req in [None, Some(0), Some(132)] {
                let expected = solve(
                    &Problem::tree(Arc::clone(&graph), prizes.clone(), req).unwrap(),
                    Pruning::Strong,
                )
                .unwrap();
                let got = prize_collecting_tree(Arc::clone(&graph), prizes.clone(), req).unwrap();
                assert_eq!(got.node_indices(), expected.node_indices());
                assert_eq!(got.edge_indices(), expected.edge_indices());
                assert_eq!(got.objective().to_bits(), expected.objective().to_bits());
            }
            for k in [1, 3] {
                let expected = solve(
                    &Problem::forest(Arc::clone(&graph), prizes.clone(), k).unwrap(),
                    Pruning::Strong,
                )
                .unwrap();
                let got = prize_collecting_forest(Arc::clone(&graph), prizes.clone(), k).unwrap();
                assert_eq!(got.node_indices(), expected.node_indices());
                assert_eq!(got.edge_indices(), expected.edge_indices());
                assert_eq!(got.objective().to_bits(), expected.objective().to_bits());
            }
        }

        // Constraint errors take precedence over prize length mismatch and invalid prizes.
        assert!(matches!(
            prize_collecting_tree(Arc::clone(&graph), vec![f64::NAN], Some(n)),
            Err(SolveError::Problem(ProblemError::RequiredNodeOutOfRange {
                node: 133,
                num_nodes: 133
            }))
        ));
        assert!(matches!(
            prize_collecting_forest(Arc::clone(&graph), vec![-1.0], 0),
            Err(SolveError::Problem(ProblemError::ZeroTrees))
        ));
        assert!(matches!(
            prize_collecting_forest(Arc::clone(&graph), vec![-1.0], n + 1),
            Err(SolveError::Problem(ProblemError::TooManyTrees {
                num_trees: 134,
                num_nodes: 133
            }))
        ));
        // Invalid prizes detected at every offset inside 8-wide chunks and in the tail.
        for &bad_idx in &[0usize, 1, 7, 8, 15, 127, 128, 132] {
            for &bad_val in &[-0.1, f64::NAN, f64::INFINITY] {
                let mut bad = vec![0.0; n];
                bad[bad_idx] = bad_val;
                assert!(matches!(
                    prize_collecting_tree(Arc::clone(&graph), bad, None),
                    Err(SolveError::Problem(ProblemError::InvalidPrize {
                        node_index,
                        ..
                    })) if node_index == bad_idx
                ));
            }
        }
    }

    #[test]
    fn solver_edge_cost_overrides_and_neg_zero_match_fresh_graph_bit_for_bit() {
        use super::{SolveError, Solver};
        use crate::{Graph, ProblemError, Pruning, ShortestPathError, SteinerTreeError};

        let n = 16usize;
        let endpoints = vec![
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [0, 4],
            [1, 5],
            [5, 6],
            [6, 7],
            [2, 6],
            [4, 7],
            [7, 8],
            [8, 9],
            [9, 10],
            [10, 11],
            [8, 11],
            [3, 9],
            [11, 12],
            [12, 13],
            [13, 14],
            [14, 15],
            [12, 15],
        ];
        let default_costs = vec![10.0; endpoints.len()];
        let alt_costs = vec![
            1.0, 0.5, 2.5, 1.0, 6.0, 0.75, 1.25, 0.5, 3.0, 2.0, 0.5, 1.5, 0.25, 2.0, 1.0, 4.0, 0.5,
            0.5, 1.0, 0.5, 3.0,
        ];
        let mut neg_zero_costs = alt_costs.clone();
        neg_zero_costs[0] = -0.0;
        neg_zero_costs[7] = -0.0;
        let mut pos_zero_costs = alt_costs.clone();
        pos_zero_costs[0] = 0.0;
        pos_zero_costs[7] = 0.0;

        let base_graph = Arc::new(Graph::new(n, endpoints.clone(), default_costs).unwrap());
        let alt_graph = Arc::new(Graph::new(n, endpoints.clone(), alt_costs.clone()).unwrap());
        let zero_graph = Arc::new(Graph::new(n, endpoints, pos_zero_costs).unwrap());

        let mut base_solver = Solver::new(Arc::clone(&base_graph));
        let mut alt_solver = Solver::new(Arc::clone(&alt_graph));
        let mut zero_solver = Solver::new(Arc::clone(&zero_graph));

        let dense_prizes = vec![
            3.0, 0.0, 2.0, 0.0, 5.0, 1.0, 0.0, 4.0, 0.0, 3.5, 0.0, 2.0, 0.0, 1.5, 0.0, 4.0,
        ];
        let sparse_prizes = [(0, 3.0), (4, 5.0), (7, 4.0), (15, 4.0)];

        for (override_costs, ref_solver) in [
            (alt_costs.as_slice(), &mut alt_solver),
            (neg_zero_costs.as_slice(), &mut zero_solver),
        ] {
            for pruning in [Pruning::Strong, Pruning::Gw] {
                for req in [None, Some(0), Some(7)] {
                    let got = base_solver
                        .prize_collecting_tree_with_edge_costs(
                            &dense_prizes,
                            Some(override_costs),
                            req,
                            pruning,
                        )
                        .unwrap();
                    let exp = ref_solver
                        .prize_collecting_tree(&dense_prizes, req, pruning)
                        .unwrap();
                    assert_eq!(got.node_indices(), exp.node_indices());
                    assert_eq!(got.edge_indices(), exp.edge_indices());
                    assert_eq!(got.objective().to_bits(), exp.objective().to_bits());

                    let got_sp = base_solver
                        .prize_collecting_tree_sparse_with_edge_costs(
                            &sparse_prizes,
                            Some(override_costs),
                            req,
                            pruning,
                        )
                        .unwrap();
                    let exp_sp = ref_solver
                        .prize_collecting_tree_sparse(&sparse_prizes, req, pruning)
                        .unwrap();
                    assert_eq!(got_sp.node_indices(), exp_sp.node_indices());
                    assert_eq!(got_sp.edge_indices(), exp_sp.edge_indices());
                    assert_eq!(got_sp.objective().to_bits(), exp_sp.objective().to_bits());
                }

                let got_f = base_solver
                    .prize_collecting_forest_with_edge_costs(
                        &dense_prizes,
                        Some(override_costs),
                        3,
                        pruning,
                    )
                    .unwrap();
                let exp_f = ref_solver
                    .prize_collecting_forest(&dense_prizes, 3, pruning)
                    .unwrap();
                assert_eq!(got_f.node_indices(), exp_f.node_indices());
                assert_eq!(got_f.edge_indices(), exp_f.edge_indices());
                assert_eq!(got_f.objective().to_bits(), exp_f.objective().to_bits());
            }

            // Mehlhorn: 2-terminal and multi-terminal.
            for terms in [vec![0, 15], vec![0, 4, 7, 11, 15]] {
                let got_st = base_solver
                    .steiner_tree_with_edge_costs(&terms, Some(override_costs))
                    .unwrap();
                let exp_st = ref_solver.steiner_tree(&terms).unwrap();
                assert_eq!(got_st.node_indices(), exp_st.node_indices());
                assert_eq!(got_st.edge_indices(), exp_st.edge_indices());
                assert_eq!(got_st.objective().to_bits(), exp_st.objective().to_bits());
            }

            // Multi-source distances: dense, targeted, and cutoff.
            let got_d = base_solver
                .multi_source_distances_with_edge_costs(
                    &[0, 12],
                    None,
                    Some(4.0),
                    Some(override_costs),
                )
                .unwrap();
            let exp_d = ref_solver
                .multi_source_distances(&[0, 12], None, Some(4.0))
                .unwrap();
            assert_eq!(got_d, exp_d);
        }

        // Validation errors including invalid element after `-0.0` in cold canonicalization path.
        assert!(matches!(
            base_solver.prize_collecting_tree_with_edge_costs(
                &dense_prizes,
                Some(&[1.0, 2.0]),
                None,
                Pruning::Strong,
            ),
            Err(SolveError::Problem(
                ProblemError::EdgeCostLengthMismatch { .. }
            ))
        ));
        let mut neg_zero_then_bad = alt_costs.clone();
        neg_zero_then_bad[1] = -0.0;
        neg_zero_then_bad[5] = -0.25;
        assert!(matches!(
            base_solver.prize_collecting_tree_with_edge_costs(
                &dense_prizes,
                Some(&neg_zero_then_bad),
                None,
                Pruning::Strong,
            ),
            Err(SolveError::Problem(ProblemError::InvalidEdgeCost {
                edge_index: 5,
                ..
            }))
        ));
        assert!(matches!(
            base_solver.steiner_tree_with_edge_costs(&[0, 15], Some(&neg_zero_then_bad)),
            Err(SteinerTreeError::InvalidEdgeCost { edge_index: 5, .. })
        ));
        assert!(matches!(
            base_solver.multi_source_distances_with_edge_costs(
                &[0],
                None,
                None,
                Some(&neg_zero_then_bad),
            ),
            Err(ShortestPathError::InvalidEdgeCost { edge_index: 5, .. })
        ));
    }

    #[test]
    fn workspace_repeated_prize_scale_and_unpruned_match_fresh_solves() {
        use crate::{
            Constraint, Graph, Problem, ProblemError, SolveError, grow_moats,
            growth::{GrowthWorkspace, InternalPruning},
        };

        let graph = Arc::new(
            Graph::new(
                6,
                vec![[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]],
                vec![1.0, 3.0, 1.0, 2.0, 1.0, 5.0],
            )
            .unwrap(),
        );
        let base_prizes = vec![4.0, 0.5, 3.0, 0.0, 2.5, 1.0];
        let mut ws = GrowthWorkspace::try_new(&graph).unwrap();
        ws.reset_prizes();
        ws.ingest_dense_prizes(&base_prizes).unwrap();

        for scale in [0.0, 0.25, 0.5, 1.0, 2.0, 5.0] {
            let scaled_prizes: Vec<f64> = base_prizes.iter().map(|&p| p * scale).collect();
            let prob = Problem::tree(Arc::clone(&graph), scaled_prizes, None).unwrap();

            for (internal_p, exp_sol) in [
                (
                    InternalPruning::Strong,
                    super::solve(&prob, super::Pruning::Strong).unwrap(),
                ),
                (
                    InternalPruning::Gw,
                    super::solve(&prob, super::Pruning::Gw).unwrap(),
                ),
            ] {
                let raw = ws
                    .solve_ingested_to_scratch(
                        &graph,
                        graph.edge_costs(),
                        scale,
                        Constraint::Tree {
                            required_node: None,
                        },
                        internal_p,
                    )
                    .unwrap();
                assert_eq!(raw.nodes, exp_sol.node_indices());
                assert_eq!(raw.edges, exp_sol.edge_indices());
                assert_eq!(raw.num_components, exp_sol.num_components());
                assert_eq!(raw.objective.to_bits(), exp_sol.objective().to_bits());
            }

            let raw_none = ws
                .solve_ingested_to_scratch(
                    &graph,
                    graph.edge_costs(),
                    scale,
                    Constraint::Tree {
                        required_node: None,
                    },
                    InternalPruning::None,
                )
                .unwrap();
            let growth = grow_moats(&prob).unwrap();
            assert_eq!(raw_none.nodes, growth.candidate().node_indices());
            assert_eq!(raw_none.edges, growth.candidate().edge_indices());
        }

        // Overflowing prize * prize_scale must fail cleanly before ExactPayoff/GrowthEngine.
        ws.reset_prizes();
        ws.ingest_dense_prizes(&[1e300, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
        assert!(matches!(
            ws.solve_ingested_to_scratch(
                &graph,
                graph.edge_costs(),
                1e20,
                Constraint::Tree {
                    required_node: None,
                },
                InternalPruning::Strong,
            ),
            Err(SolveError::Problem(ProblemError::InvalidPrizeScale { .. }))
        ));
        assert!(matches!(
            ws.solve_ingested_to_scratch(
                &graph,
                graph.edge_costs(),
                -1.0,
                Constraint::Tree {
                    required_node: None,
                },
                InternalPruning::Strong,
            ),
            Err(SolveError::Problem(ProblemError::InvalidPrizeScale { .. }))
        ));
    }
}
