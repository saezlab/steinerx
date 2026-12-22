use std::sync::Arc;

use super::{
    DirectedProblemError, DirectedSolution, DirectedSolveError, DirectedSolveOptions,
    DirectedWorkspace, Extractor, RootSpec,
    solver::{search_oriented, solve_directed_sparse_core},
};
use crate::{
    DiGraph, MultiSourceDistances, Orientation, ShortestPathError,
    graph::{CostSlice, EdgeCostError, validate_and_canonicalize_edge_costs},
};

/// Reusable directed solver workspace bound to a shared immutable [`DiGraph`].
///
/// Lazily allocates one `DirectedWorkspace` and reuses its generation-stamped
/// scratch buffers (`EpochSet`, `EpochArray`, `IndexedMinHeap`,
/// `DijkstraWorkspace`) across repeated directed prize-collecting arborescence,
/// mandatory-terminal Steiner arborescence, and directed multi-source distance
/// queries without `O(|V| + |E|)` clears between sparse queries.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{DiGraph, DiSolver, Orientation, RootSpec};
///
/// let digraph = Arc::new(DiGraph::new(
///     5,
///     vec![[0, 1], [1, 2], [2, 3], [3, 4]],
///     vec![1.0, 1.0, 1.0, 1.0],
/// )?);
/// let mut solver = DiSolver::new(digraph);
///
/// let first = solver.prize_collecting_arborescence_sparse(
///     &[(0, 4.0), (1, 4.0)],
///     &[],
///     RootSpec::Fixed(0),
///     Orientation::Out,
/// )?;
/// assert_eq!(first.node_indices(), &[0, 1]);
/// assert_eq!(first.objective(), 1.0);
///
/// let second = solver.prize_collecting_arborescence_sparse(
///     &[(3, 5.0), (4, 5.0)],
///     &[],
///     RootSpec::Any,
///     Orientation::Out,
/// )?;
/// assert_eq!(second.root(), 3);
/// assert_eq!(second.node_indices(), &[3, 4]);
/// assert_eq!(second.objective(), 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct DiSolver {
    graph: Arc<DiGraph>,
    workspace: Option<Box<DirectedWorkspace>>,
    options: DirectedSolveOptions,
}

impl DiSolver {
    /// Creates a reusable directed solver bound to `graph`.
    ///
    /// Defaults to single-thread workspace reuse (`workers = Some(1)`),
    /// [`Extractor::ReverseSph`], and `top_k_roots = Some(64)` for
    /// [`RootSpec::Any`].
    pub fn new(graph: Arc<DiGraph>) -> Self {
        Self {
            graph,
            workspace: None,
            options: DirectedSolveOptions::default().with_workers(Some(1)),
        }
    }

    /// Configures [`DirectedSolveOptions`] (primal extractor, `top_k_roots`, and
    /// optional worker override for unrooted queries) on this solver.
    pub fn with_options(mut self, options: DirectedSolveOptions) -> Self {
        self.options = options;
        self
    }

    /// Configures the primal [`Extractor`] used by this solver.
    pub fn with_extractor(mut self, extractor: Extractor) -> Self {
        self.options = self.options.with_extractor(extractor);
        self
    }

    /// Configures `top_k_roots` used for [`RootSpec::Any`] screening.
    pub fn with_top_k_roots(mut self, top_k_roots: Option<usize>) -> Self {
        self.options = self.options.with_top_k_roots(top_k_roots);
        self
    }

    /// Returns a reference to the bound [`DiGraph`].
    #[inline]
    pub fn graph(&self) -> &DiGraph {
        &self.graph
    }

    /// Returns the shared [`Arc<DiGraph>`] bound to this solver.
    #[inline]
    pub fn graph_arc(&self) -> &Arc<DiGraph> {
        &self.graph
    }

    /// Returns the currently configured [`DirectedSolveOptions`].
    #[inline]
    pub fn options(&self) -> DirectedSolveOptions {
        self.options
    }

    fn ensure_workspace(&mut self) -> Result<&mut DirectedWorkspace, DirectedSolveError> {
        if self.workspace.is_none() {
            let ws = DirectedWorkspace::try_new(self.graph.num_nodes(), self.graph.num_edges())
                .map_err(|(requested, limit)| DirectedSolveError::CapacityExceeded {
                    requested,
                    limit,
                })?;
            self.workspace = Some(Box::new(ws));
        }
        Ok(self.workspace.as_mut().expect("workspace initialized"))
    }

    /// Solves a prize-collecting directed Steiner arborescence query using a
    /// dense prize slice (`prizes.len() == graph.num_nodes()`).
    pub fn prize_collecting_arborescence(
        &mut self,
        prizes: &[f64],
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        self.prize_collecting_arborescence_with_edge_costs(
            prizes,
            None,
            required_terminals,
            root,
            orientation,
        )
    }

    /// Solves a prize-collecting directed Steiner arborescence query using a
    /// dense prize slice and optional per-query arc-cost overrides.
    pub fn prize_collecting_arborescence_with_edge_costs(
        &mut self,
        prizes: &[f64],
        edge_costs: Option<&[f64]>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        if prizes.len() != num_nodes {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::PrizeLengthMismatch {
                    expected: num_nodes,
                    actual: prizes.len(),
                },
            ));
        }
        let mut positive_prizes = Vec::new();
        for (node, &prize) in prizes.iter().enumerate() {
            if !prize.is_finite() || prize < 0.0 {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::InvalidPrize { node, prize },
                ));
            }
            if prize > 0.0 {
                positive_prizes.push((node, prize));
            }
        }
        let req = validate_terminals(num_nodes, required_terminals)?;
        let root_spec = validate_root_spec(num_nodes, root)?;
        self.solve_with_cost_slice(
            &positive_prizes,
            CostSlice::from_optional(edge_costs),
            &req,
            &root_spec,
            orientation,
        )
    }

    /// Internal dense row helper for [`crate::DiBatchSolver`] dense prize batches.
    pub(crate) fn prize_collecting_arborescence_dense_with_validated_root(
        &mut self,
        prizes: &[f64],
        edge_costs: CostSlice<'_>,
        required_terminals: &[usize],
        root: &RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        if prizes.len() != num_nodes {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::PrizeLengthMismatch {
                    expected: num_nodes,
                    actual: prizes.len(),
                },
            ));
        }
        let mut positive_prizes = Vec::new();
        for (node, &prize) in prizes.iter().enumerate() {
            if !prize.is_finite() || prize < 0.0 {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::InvalidPrize { node, prize },
                ));
            }
            if prize > 0.0 {
                positive_prizes.push((node, prize));
            }
        }
        self.solve_with_cost_slice(
            &positive_prizes,
            edge_costs,
            required_terminals,
            root,
            orientation,
        )
    }

    /// Solves a prize-collecting directed Steiner arborescence query using
    /// sparse `(node_index, prize)` entries without allocating an `O(num_nodes)`
    /// dense prize buffer.
    ///
    /// Unlisted vertices have implicit prize `0.0`. Duplicate or out-of-range
    /// vertex IDs return [`DirectedSolveError::Problem`].
    pub fn prize_collecting_arborescence_sparse(
        &mut self,
        prizes: &[(usize, f64)],
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        self.prize_collecting_arborescence_sparse_with_edge_costs(
            prizes,
            None,
            required_terminals,
            root,
            orientation,
        )
    }

    /// Solves a prize-collecting directed Steiner arborescence query using
    /// sparse `(node_index, prize)` entries and optional per-query arc-cost overrides.
    pub fn prize_collecting_arborescence_sparse_with_edge_costs(
        &mut self,
        prizes: &[(usize, f64)],
        edge_costs: Option<&[f64]>,
        required_terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, required_terminals)?;
        let root_spec = validate_root_spec(num_nodes, root)?;
        let ws = self.ensure_workspace()?;

        let mut positive_prizes = Vec::with_capacity(prizes.len());
        ws.target_marks.reset();
        for &(node, prize) in prizes {
            if node >= num_nodes {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::PrizeNodeOutOfRange { node, num_nodes },
                ));
            }
            if !prize.is_finite() || prize < 0.0 {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::InvalidPrize { node, prize },
                ));
            }
            if !ws.target_marks.insert(node) {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::DuplicatePrizeNode(node),
                ));
            }
            if prize > 0.0 {
                positive_prizes.push((node, prize));
            }
        }

        self.solve_with_cost_slice(
            &positive_prizes,
            CostSlice::from_optional(edge_costs),
            &req,
            &root_spec,
            orientation,
        )
    }

    /// Internal CSR slice helper for [`crate::DiBatchSolver`] sparse prize batches.
    pub(crate) fn prize_collecting_arborescence_sparse_slices(
        &mut self,
        nodes: &[usize],
        prizes: &[f64],
        edge_costs: CostSlice<'_>,
        required_terminals: &[usize],
        root: &RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        debug_assert_eq!(nodes.len(), prizes.len());
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let ws = self.ensure_workspace()?;

        let mut positive_prizes = Vec::with_capacity(nodes.len());
        ws.target_marks.reset();
        for (&node, &prize) in nodes.iter().zip(prizes.iter()) {
            if node >= num_nodes {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::PrizeNodeOutOfRange { node, num_nodes },
                ));
            }
            if !prize.is_finite() || prize < 0.0 {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::InvalidPrize { node, prize },
                ));
            }
            if !ws.target_marks.insert(node) {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::DuplicatePrizeNode(node),
                ));
            }
            if prize > 0.0 {
                positive_prizes.push((node, prize));
            }
        }

        self.solve_with_cost_slice(
            &positive_prizes,
            edge_costs,
            required_terminals,
            root,
            orientation,
        )
    }

    /// Solves a mandatory-terminal directed Steiner arborescence query
    /// (all vertex prizes `0.0`), hitting exact $O(m + n \log n)$ fast paths
    /// whenever `|T| <= 2`.
    pub fn steiner_arborescence(
        &mut self,
        terminals: &[usize],
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        self.steiner_arborescence_with_edge_costs(terminals, None, root, orientation)
    }

    /// Solves a mandatory-terminal directed Steiner arborescence query with
    /// optional per-query arc-cost overrides.
    pub fn steiner_arborescence_with_edge_costs(
        &mut self,
        terminals: &[usize],
        edge_costs: Option<&[f64]>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, terminals)?;
        let root_spec = validate_root_spec(num_nodes, root)?;
        self.solve_with_cost_slice(
            &[],
            CostSlice::from_optional(edge_costs),
            &req,
            &root_spec,
            orientation,
        )
    }

    /// Internal validated helper for [`crate::DiBatchSolver`] terminal batches.
    pub(crate) fn steiner_arborescence_with_validated_root(
        &mut self,
        terminals: &[usize],
        edge_costs: CostSlice<'_>,
        root: &RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        let num_nodes = self.graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::EmptyGraph,
            ));
        }
        let req = validate_terminals(num_nodes, terminals)?;
        self.solve_with_cost_slice(&[], edge_costs, &req, root, orientation)
    }

    fn solve_with_cost_slice(
        &mut self,
        positive_prizes: &[(usize, f64)],
        edge_costs: CostSlice<'_>,
        required_terminals: &[usize],
        root: &RootSpec,
        orientation: Orientation,
    ) -> Result<DirectedSolution, DirectedSolveError> {
        let graph_arc = Arc::clone(&self.graph);
        let options = self.options;
        let ws = self.ensure_workspace()?;
        let mut canonical_scratch = std::mem::take(&mut ws.canonical_costs);
        let res = match edge_costs {
            CostSlice::Default => solve_directed_sparse_core(
                &graph_arc,
                graph_arc.edge_costs(),
                positive_prizes,
                required_terminals,
                root,
                orientation,
                options,
                Some(ws),
            ),
            CostSlice::Validated(valid_costs) => solve_directed_sparse_core(
                &graph_arc,
                valid_costs,
                positive_prizes,
                required_terminals,
                root,
                orientation,
                options,
                Some(ws),
            ),
            CostSlice::Unvalidated(override_costs) => match validate_and_canonicalize_edge_costs(
                override_costs,
                graph_arc.num_edges(),
                &mut canonical_scratch,
            ) {
                Ok(costs) => solve_directed_sparse_core(
                    &graph_arc,
                    costs,
                    positive_prizes,
                    required_terminals,
                    root,
                    orientation,
                    options,
                    Some(ws),
                ),
                Err(EdgeCostError::LengthMismatch {
                    num_edges,
                    num_costs,
                }) => Err(DirectedSolveError::Problem(
                    DirectedProblemError::EdgeCostLengthMismatch {
                        expected: num_edges,
                        actual: num_costs,
                    },
                )),
                Err(EdgeCostError::InvalidCost { edge_index, cost }) => {
                    Err(DirectedSolveError::Problem(
                        DirectedProblemError::InvalidEdgeCost { edge_index, cost },
                    ))
                }
            },
        };
        ws.canonical_costs = canonical_scratch;
        res
    }

    /// Computes directed multi-source shortest distances reusing this solver's
    /// internal Dijkstra workspace.
    pub fn multi_source_distances(
        &mut self,
        sources: &[usize],
        targets: Option<&[usize]>,
        cutoff: Option<f64>,
        orientation: Orientation,
    ) -> Result<MultiSourceDistances, ShortestPathError> {
        self.multi_source_distances_with_edge_costs(sources, targets, cutoff, orientation, None)
    }

    /// Computes directed multi-source shortest distances with optional per-query
    /// arc-cost overrides.
    pub fn multi_source_distances_with_edge_costs(
        &mut self,
        sources: &[usize],
        targets: Option<&[usize]>,
        cutoff: Option<f64>,
        orientation: Orientation,
        edge_costs: Option<&[f64]>,
    ) -> Result<MultiSourceDistances, ShortestPathError> {
        let graph_arc = Arc::clone(&self.graph);
        let ws = self.ensure_workspace().map_err(|err| match err {
            DirectedSolveError::CapacityExceeded { requested, limit } => {
                ShortestPathError::CapacityExceeded { requested, limit }
            }
            _ => unreachable!("ensure_workspace only returns CapacityExceeded"),
        })?;

        let graph = graph_arc.as_ref();
        let mut canonical_scratch = std::mem::take(&mut ws.canonical_costs);
        let res = (|| -> Result<MultiSourceDistances, ShortestPathError> {
            let costs = match edge_costs {
                None => graph.edge_costs(),
                Some(override_costs) => validate_and_canonicalize_edge_costs(
                    override_costs,
                    graph.num_edges(),
                    &mut canonical_scratch,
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
            search_oriented(
                &mut ws.dijkstra,
                graph,
                costs,
                orientation,
                sources,
                targets,
                cutoff,
                true,
            )?;
            Ok(match targets {
                Some(tgts) => ws.dijkstra.export_for_targets(tgts, costs),
                None => ws.dijkstra.export_dense(costs),
            })
        })();
        ws.canonical_costs = canonical_scratch;
        res
    }
}

pub(crate) fn validate_terminals(
    num_nodes: usize,
    terminals: &[usize],
) -> Result<Vec<usize>, DirectedSolveError> {
    let mut req = Vec::with_capacity(terminals.len());
    for &node in terminals {
        if node >= num_nodes {
            return Err(DirectedSolveError::Problem(
                DirectedProblemError::TerminalOutOfRange { node, num_nodes },
            ));
        }
        req.push(node);
    }
    req.sort_unstable();
    req.dedup();
    Ok(req)
}

pub(crate) fn validate_root_spec(
    num_nodes: usize,
    root: RootSpec,
) -> Result<RootSpec, DirectedSolveError> {
    match root {
        RootSpec::Fixed(node) => {
            if node >= num_nodes {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::RootOutOfRange { node, num_nodes },
                ));
            }
            Ok(RootSpec::Fixed(node))
        }
        RootSpec::Candidates(mut candidates) => {
            if candidates.is_empty() {
                return Err(DirectedSolveError::Problem(
                    DirectedProblemError::EmptyCandidateRoots,
                ));
            }
            for &node in &candidates {
                if node >= num_nodes {
                    return Err(DirectedSolveError::Problem(
                        DirectedProblemError::RootOutOfRange { node, num_nodes },
                    ));
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            Ok(RootSpec::Candidates(candidates))
        }
        RootSpec::Any => Ok(RootSpec::Any),
    }
}
