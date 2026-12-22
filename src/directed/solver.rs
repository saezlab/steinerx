use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
    fmt,
    sync::Arc,
};

use super::{
    Arborescence, DirectedProblem, DirectedProblemError, DirectedPruneError, DirectedScoreError,
    DirectedWorkspace, DualAscentError, ExtractError, Extractor, RootSpec,
    directed_strong_prune_validated, dual_ascent_fixed_in_workspace,
    extract_arborescence_in_workspace, score_directed_sparse_validated,
    score_directed_sparse_validated_with_floor,
    screening::{DEFAULT_TOP_K_ROOTS, screen_any_roots},
};
use crate::{
    DiGraph, Orientation, ShortestPathError,
    execution::{BatchExecutor, BatchRunError},
    forest::{NonnegExactSum, next_down_f64, next_up_f64},
    graph::Adjacency,
    shortest_path::DijkstraWorkspace,
    storage::{EpochArray, EpochSet},
};

/// Configuration options for directed Steiner arborescence solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectedSolveOptions {
    extractor: Extractor,
    top_k_roots: Option<usize>,
    workers: Option<usize>,
}

impl Default for DirectedSolveOptions {
    fn default() -> Self {
        Self {
            extractor: Extractor::ReverseSph,
            top_k_roots: Some(DEFAULT_TOP_K_ROOTS),
            workers: None,
        }
    }
}

impl DirectedSolveOptions {
    /// Creates default solve options (`Extractor::ReverseSph`, `top_k_roots = Some(64)`, automatic workers).
    #[inline]
    pub const fn new() -> Self {
        Self {
            extractor: Extractor::ReverseSph,
            top_k_roots: Some(DEFAULT_TOP_K_ROOTS),
            workers: None,
        }
    }

    /// Sets the primal extraction strategy (`ReverseSph`, `Edmonds`, or `ShortestPath`).
    #[inline]
    pub const fn with_extractor(mut self, extractor: Extractor) -> Self {
        self.extractor = extractor;
        self
    }

    /// Sets the maximum number of screened candidate roots evaluated for
    /// [`RootSpec::Any`] (`None` evaluates all pruned feasible candidates).
    #[inline]
    pub const fn with_top_k_roots(mut self, top_k_roots: Option<usize>) -> Self {
        self.top_k_roots = top_k_roots;
        self
    }

    /// Sets the worker thread count for parallel unrooted root evaluation
    /// (`Some(1)` forces sequential execution; `None` chooses automatically).
    #[inline]
    pub const fn with_workers(mut self, workers: Option<usize>) -> Self {
        self.workers = workers;
        self
    }

    /// Returns the configured primal [`Extractor`].
    #[inline]
    pub const fn extractor(self) -> Extractor {
        self.extractor
    }

    /// Returns the configured `top_k_roots` cap for [`RootSpec::Any`].
    #[inline]
    pub const fn top_k_roots(self) -> Option<usize> {
        self.top_k_roots
    }

    /// Returns the configured worker count override for unrooted root sweeps.
    #[inline]
    pub const fn workers(self) -> Option<usize> {
        self.workers
    }
}

/// Result returned by high-level directed Steiner arborescence solvers.
#[derive(Debug)]
pub struct DirectedSolution {
    arborescence: Arborescence,
    objective: f64,
    dual_bound: Option<f64>,
}

impl DirectedSolution {
    /// Returns the validated selected [`Arborescence`].
    ///
    /// Note that for solves using per-query or shared arc-cost overrides
    /// (`*_with_edge_costs`), `arborescence().graph().edge_costs()` still
    /// refers to the base digraph's default costs, while
    /// [`DirectedSolution::objective`] and [`DirectedSolution::dual_bound`]
    /// reflect the overridden costs used for the solve.
    #[inline]
    pub fn arborescence(&self) -> &Arborescence {
        &self.arborescence
    }

    /// Consumes the solution and returns the underlying [`Arborescence`].
    ///
    /// See [`DirectedSolution::arborescence`] regarding overridden arc costs.
    #[inline]
    pub fn into_arborescence(self) -> Arborescence {
        self.arborescence
    }

    /// Returns a reference to the underlying [`DiGraph`].
    #[inline]
    pub fn graph(&self) -> &DiGraph {
        self.arborescence.graph()
    }

    /// Returns the selected root vertex ID.
    #[inline]
    pub fn root(&self) -> usize {
        self.arborescence.root()
    }

    /// Returns the arborescence [`Orientation`].
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.arborescence.orientation()
    }

    /// Returns selected dense vertex IDs in strictly ascending order.
    #[inline]
    pub fn node_indices(&self) -> &[usize] {
        self.arborescence.node_indices()
    }

    /// Returns selected original arc IDs.
    #[inline]
    pub fn edge_indices(&self) -> &[usize] {
        self.arborescence.edge_indices()
    }

    /// Returns the exact rounded minimization objective (arc costs plus omitted prizes).
    #[inline]
    pub fn objective(&self) -> f64 {
        self.objective
    }

    /// Returns a certified lower bound on the optimal objective when available:
    /// `Some(lb)` for fixed-root solves, exact `|T| <= 2` solves, and exhaustive
    /// unrooted sweeps where every non-dominated feasible root was evaluated
    /// (`RootSpec::Candidates`, `RootSpec::Any` with `top_k_roots = None`, or
    /// untruncated `RootSpec::Any`); `None` when `top_k_roots` truncated the
    /// candidate set or a candidate root errored.
    #[inline]
    pub fn dual_bound(&self) -> Option<f64> {
        self.dual_bound
    }
}

/// Error returned by directed Steiner arborescence solvers.
#[non_exhaustive]
#[derive(Debug, PartialEq)]
pub enum DirectedSolveError {
    /// Problem validation failed.
    Problem(DirectedProblemError),
    /// No feasible arborescence can connect all mandatory terminals.
    Infeasible {
        /// Fixed root vertex ID, or `None` when no allowed candidate root was feasible.
        root: Option<usize>,
        /// A mandatory terminal that could not be connected.
        unreachable_terminal: usize,
    },
    /// The exact objective exceeded the finite `f64` range.
    ObjectiveOverflow,
    /// Exact subtree payoff accumulation overflowed `f64` during pruning at vertex `0`.
    PayoffOverflow(usize),
    /// Graph size exceeded the `u32`-indexed internal heap capacity limit.
    CapacityExceeded {
        /// Requested vertex count.
        requested: usize,
        /// Maximum supported vertex count.
        limit: usize,
    },
    /// Unrooted mode is not supported by this fixed-root entry point.
    UnrootedNotSupported,
}

impl From<DirectedProblemError> for DirectedSolveError {
    fn from(err: DirectedProblemError) -> Self {
        Self::Problem(err)
    }
}

impl fmt::Display for DirectedSolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Problem(err) => err.fmt(f),
            Self::Infeasible {
                root: Some(root),
                unreachable_terminal,
            } => write!(
                f,
                "required terminal {unreachable_terminal} is unreachable from root {root}"
            ),
            Self::Infeasible {
                root: None,
                unreachable_terminal,
            } => write!(
                f,
                "no allowed root can reach all required terminals (including {unreachable_terminal})"
            ),
            Self::ObjectiveOverflow => {
                write!(f, "arborescence objective exceeds the finite f64 range")
            }
            Self::PayoffOverflow(node) => {
                write!(
                    f,
                    "pruning payoff overflowed the finite f64 range at vertex {node}"
                )
            }
            Self::CapacityExceeded { requested, limit } => write!(
                f,
                "graph vertex count {requested} exceeds supported directed solver capacity {limit}"
            ),
            Self::UnrootedNotSupported => {
                write!(f, "unrooted root specifications are not supported here")
            }
        }
    }
}

impl std::error::Error for DirectedSolveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Problem(err) => Some(err),
            _ => None,
        }
    }
}

/// Solves a validated [`DirectedProblem`] (rooted or unrooted) using default options.
pub fn solve_directed(problem: &DirectedProblem) -> Result<DirectedSolution, DirectedSolveError> {
    solve_directed_with_options(problem, DirectedSolveOptions::default())
}

/// Solves a validated [`DirectedProblem`] with an explicit primal [`Extractor`].
pub fn solve_directed_with_extractor(
    problem: &DirectedProblem,
    extractor: Extractor,
) -> Result<DirectedSolution, DirectedSolveError> {
    solve_directed_with_options(
        problem,
        DirectedSolveOptions::default().with_extractor(extractor),
    )
}

/// Solves a validated [`DirectedProblem`] with explicit [`DirectedSolveOptions`].
pub fn solve_directed_with_options(
    problem: &DirectedProblem,
    options: DirectedSolveOptions,
) -> Result<DirectedSolution, DirectedSolveError> {
    let positive_prizes: Vec<(usize, f64)> = problem
        .prizes()
        .iter()
        .enumerate()
        .filter_map(|(v, &p)| (p > 0.0).then_some((v, p)))
        .collect();

    solve_directed_sparse_core(
        problem.graph_arc(),
        problem.graph().edge_costs(),
        &positive_prizes,
        problem.required_terminals(),
        problem.root(),
        problem.orientation(),
        options,
        None,
    )
}

/// Solves a prize-collecting directed Steiner arborescence problem on `graph`.
pub fn prize_collecting_arborescence(
    graph: Arc<DiGraph>,
    prizes: Vec<f64>,
    required_terminals: Vec<usize>,
    root: RootSpec,
    orientation: Orientation,
) -> Result<DirectedSolution, DirectedSolveError> {
    let problem = DirectedProblem::new(graph, prizes, required_terminals, root, orientation)?;
    solve_directed(&problem)
}

/// Solves a mandatory-terminal directed Steiner arborescence problem on `graph`
/// (all vertex prizes `0.0`).
///
/// Uses exact $O(m + n \log n)$ shortest-path decomposition whenever `|T| <= 2`
/// (both rooted and unrooted), and causal-diamond Wong dual ascent + tight
/// extraction + root-sliding strong pruning otherwise.
pub fn steiner_arborescence(
    graph: Arc<DiGraph>,
    terminals: Vec<usize>,
    root: RootSpec,
    orientation: Orientation,
) -> Result<DirectedSolution, DirectedSolveError> {
    let num_nodes = graph.num_nodes();
    let problem = DirectedProblem::new(graph, vec![0.0; num_nodes], terminals, root, orientation)?;
    solve_directed(&problem)
}

fn default_unrooted_workers(num_candidates: usize) -> usize {
    if num_candidates < 4 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8)
        .min(num_candidates)
        .max(1)
}

/// Core sparse-friendly entry point shared by one-shot functions, [`crate::DiSolver`],
/// and [`crate::DiBatchSolver`].
///
/// Expects validated, deduplicated `positive_prizes` (all `> 0.0`), sorted
/// deduplicated `required_terminals`, and canonicalized `root_spec`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_directed_sparse_core(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    positive_prizes: &[(usize, f64)],
    required_terminals: &[usize],
    root_spec: &RootSpec,
    orientation: Orientation,
    options: DirectedSolveOptions,
    workspace: Option<&mut DirectedWorkspace>,
) -> Result<DirectedSolution, DirectedSolveError> {
    let graph = graph_arc.as_ref();
    if graph.num_nodes() == 0 {
        return Err(DirectedSolveError::Problem(
            DirectedProblemError::EmptyGraph,
        ));
    }

    let mut owned_ws;
    let ws = match workspace {
        Some(w) => w,
        None => {
            owned_ws = DirectedWorkspace::try_new(graph.num_nodes(), graph.num_edges()).map_err(
                |(requested, limit)| DirectedSolveError::CapacityExceeded { requested, limit },
            )?;
            &mut owned_ws
        }
    };

    match root_spec {
        RootSpec::Fixed(root) => solve_single_root_in_workspace(
            graph_arc,
            costs,
            *root,
            positive_prizes,
            required_terminals,
            root_spec,
            orientation,
            options.extractor,
            true,
            ws,
        ),
        RootSpec::Candidates(candidates) => {
            // Exact O(m + n log n) fast paths for pure mandatory-terminal instances (π ≡ 0)
            // with at most 2 mandatory terminals.
            if positive_prizes.is_empty() && required_terminals.len() <= 2 {
                return solve_unrooted_exact_small(
                    graph_arc,
                    costs,
                    required_terminals,
                    Some(candidates),
                    orientation,
                    ws,
                );
            }
            evaluate_candidate_roots(
                graph_arc,
                costs,
                candidates,
                true,
                positive_prizes,
                required_terminals,
                root_spec,
                orientation,
                options,
                ws,
            )
        }
        RootSpec::Any => {
            // Exact O(m + n log n) fast paths for pure mandatory-terminal instances (π ≡ 0)
            // with at most 2 mandatory terminals.
            if positive_prizes.is_empty() && required_terminals.len() <= 2 {
                return solve_unrooted_exact_small(
                    graph_arc,
                    costs,
                    required_terminals,
                    None,
                    orientation,
                    ws,
                );
            }
            let screened = screen_any_roots(
                graph,
                costs,
                orientation,
                positive_prizes,
                required_terminals,
                options.top_k_roots,
                ws,
            )?;
            evaluate_candidate_roots(
                graph_arc,
                costs,
                &screened.candidates,
                screened.exhaustive,
                positive_prizes,
                required_terminals,
                root_spec,
                orientation,
                options,
                ws,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_candidate_roots(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    candidates: &[usize],
    exhaustive: bool,
    positive_prizes: &[(usize, f64)],
    required_terminals: &[usize],
    root_spec: &RootSpec,
    orientation: Orientation,
    options: DirectedSolveOptions,
    ws: &mut DirectedWorkspace,
) -> Result<DirectedSolution, DirectedSolveError> {
    if candidates.is_empty() {
        return Err(DirectedSolveError::Problem(
            DirectedProblemError::EmptyCandidateRoots,
        ));
    }

    let workers = options
        .workers
        .map_or_else(|| default_unrooted_workers(candidates.len()), |w| w.max(1))
        .min(candidates.len());

    enum RootOutcome {
        Solved(DirectedSolution),
        Infeasible(usize),
        Error(DirectedSolveError),
    }

    let outcomes: Vec<RootOutcome> = if workers <= 1 {
        let mut out = Vec::with_capacity(candidates.len());
        for &cand_root in candidates {
            let res = solve_single_root_in_workspace(
                graph_arc,
                costs,
                cand_root,
                positive_prizes,
                required_terminals,
                root_spec,
                orientation,
                options.extractor,
                false,
                ws,
            );
            out.push(match res {
                Ok(sol) => RootOutcome::Solved(sol),
                Err(DirectedSolveError::Infeasible {
                    unreachable_terminal,
                    ..
                }) => RootOutcome::Infeasible(unreachable_terminal),
                Err(err) => RootOutcome::Error(err),
            });
        }
        out
    } else {
        // Pre-warm lazy dual-CSR before spawning worker threads so workers share
        // immutable CSR without initialization contention.
        let graph = graph_arc.as_ref();
        let _ = graph.out_arcs();
        let _ = graph.in_arcs();

        let num_nodes = graph.num_nodes();
        let num_edges = graph.num_edges();
        // Capacity was already validated when creating `ws`.
        let mut executor = BatchExecutor::new(workers, move || {
            DirectedWorkspace::try_new(num_nodes, num_edges)
                .expect("capacity already validated for worker workspace")
        })
        .expect("workers >= 1");

        let run_res: Result<Vec<RootOutcome>, BatchRunError<()>> =
            executor.run(candidates.len(), |worker_ws, idx| {
                let cand_root = candidates[idx];
                let res = solve_single_root_in_workspace(
                    graph_arc,
                    costs,
                    cand_root,
                    positive_prizes,
                    required_terminals,
                    root_spec,
                    orientation,
                    options.extractor,
                    false,
                    worker_ws,
                );
                Ok(match res {
                    Ok(sol) => RootOutcome::Solved(sol),
                    Err(DirectedSolveError::Infeasible {
                        unreachable_terminal,
                        ..
                    }) => RootOutcome::Infeasible(unreachable_terminal),
                    Err(err) => RootOutcome::Error(err),
                })
            });

        match run_res {
            Ok(v) => v,
            Err(BatchRunError::WorkerPanicked { .. }) => {
                unreachable!("unrooted directed worker panicked unexpectedly")
            }
            Err(BatchRunError::Query { .. }) => unreachable!(),
        }
    };

    // Deterministic reduction in exact input order of `candidates`:
    // strictly better (objective, root) replaces `best`, guaranteeing identical
    // output across all worker counts (1, 2, 4, 8...).
    // When every non-dominated feasible root was evaluated without error
    // (`exhaustive && first_error.is_none()`), `min_r dual_bound(r)` is a
    // certified global lower bound on `OPT_free = min_r OPT_r`.
    let mut best: Option<DirectedSolution> = None;
    let mut first_error: Option<DirectedSolveError> = None;
    let mut first_infeasible_terminal: Option<usize> = None;
    let mut min_dual_bound: Option<f64> = None;
    let mut all_solved_have_bound = true;

    for outcome in outcomes {
        match outcome {
            RootOutcome::Solved(mut sol) => {
                match sol.dual_bound {
                    Some(lb) => {
                        min_dual_bound = Some(match min_dual_bound {
                            None => lb,
                            Some(cur) => cur.min(lb),
                        });
                    }
                    None => all_solved_have_bound = false,
                }
                sol.dual_bound = None;
                let better = match &best {
                    None => true,
                    Some(cur) => match sol.objective.total_cmp(&cur.objective) {
                        Ordering::Less => true,
                        Ordering::Equal => sol.root() < cur.root(),
                        Ordering::Greater => false,
                    },
                };
                if better {
                    best = Some(sol);
                }
            }
            RootOutcome::Infeasible(t) => {
                if first_infeasible_terminal.is_none() {
                    first_infeasible_terminal = Some(t);
                }
            }
            RootOutcome::Error(err) => {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
    }

    if let Some(mut sol) = best {
        if exhaustive && first_error.is_none() && all_solved_have_bound {
            sol.dual_bound = min_dual_bound;
        }
        return Ok(sol);
    }
    if let Some(err) = first_error {
        return Err(err);
    }
    let unreachable_terminal = first_infeasible_terminal
        .or_else(|| required_terminals.first().copied())
        .unwrap_or(0);
    Err(DirectedSolveError::Infeasible {
        root: None,
        unreachable_terminal,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_single_root_in_workspace(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    positive_prizes: &[(usize, f64)],
    required_terminals: &[usize],
    prune_root_spec: &RootSpec,
    orientation: Orientation,
    extractor: Extractor,
    allow_fixed_small_fast_path: bool,
    ws: &mut DirectedWorkspace,
) -> Result<DirectedSolution, DirectedSolveError> {
    // Exact O(m + n log n) fast paths for fixed-root pure mandatory-terminal instances (π ≡ 0)
    // with at most 2 non-root mandatory terminals.
    if allow_fixed_small_fast_path && positive_prizes.is_empty() {
        let non_root: Vec<usize> = required_terminals
            .iter()
            .copied()
            .filter(|&t| t != root)
            .collect();
        match non_root.as_slice() {
            [] => {
                let arb = Arborescence::new_unchecked(
                    Arc::clone(graph_arc),
                    root,
                    orientation,
                    vec![root],
                    Vec::new(),
                );
                return Ok(DirectedSolution {
                    arborescence: arb,
                    objective: 0.0,
                    dual_bound: Some(0.0),
                });
            }
            &[t] => {
                return solve_fixed_one_terminal(graph_arc, costs, root, t, orientation, ws);
            }
            &[t1, t2] => {
                return solve_fixed_two_terminals(graph_arc, costs, root, t1, t2, orientation, ws);
            }
            _ => {}
        }
    }

    let graph = graph_arc.as_ref();
    let run = dual_ascent_fixed_in_workspace(
        graph,
        costs,
        root,
        orientation,
        positive_prizes,
        required_terminals,
        ws,
    )
    .map_err(map_dual_error)?;

    // Populate generation-stamped sparse prize lookup in O(|positive_prizes|).
    ws.prize_table.reset();
    for &(v, p) in positive_prizes {
        ws.prize_table.set(v, p);
    }

    // Move `ws.reduced_costs` and `ws.prize_table` out via O(1) pointer swap so
    // extraction can read both while mutating other scratch buffers on `ws`.
    let rc_table = std::mem::replace(&mut ws.reduced_costs, EpochArray::new(0));
    let prize_table = std::mem::replace(&mut ws.prize_table, EpochArray::new(0));

    let prune_and_score = |candidate: Arborescence,
                           ws: &mut DirectedWorkspace|
     -> Result<(Arborescence, f64), DirectedSolveError> {
        let nodes = candidate.node_indices();
        let root_local = nodes
            .binary_search(&candidate.root())
            .expect("validated candidate contains root");
        let mut is_required = vec![false; nodes.len()];
        let mut sel_cursor = 0usize;
        for &t in required_terminals {
            while sel_cursor < nodes.len() && nodes[sel_cursor] < t {
                sel_cursor += 1;
            }
            debug_assert!(sel_cursor < nodes.len() && nodes[sel_cursor] == t);
            is_required[sel_cursor] = true;
        }

        let pruned = directed_strong_prune_validated(
            &candidate,
            costs,
            root_local,
            &is_required,
            prune_root_spec,
            |v| prize_table.get(v).copied().unwrap_or(0.0),
            candidate.edge_indices(),
        )
        .map_err(map_prune_error)?;
        let objective =
            score_directed_sparse_validated(&pruned, costs, positive_prizes, &mut ws.score_marks)
                .map_err(map_score_error)?;
        Ok((pruned, objective))
    };

    let extract_and_prune = |ext: Extractor,
                             ws: &mut DirectedWorkspace|
     -> Result<(Arborescence, f64), DirectedSolveError> {
        let candidate = extract_arborescence_in_workspace(
            graph_arc,
            costs,
            root,
            orientation,
            |v| prize_table.get(v).copied().unwrap_or(0.0),
            required_terminals,
            |arc_id| rc_table.get(arc_id).copied().unwrap_or(f64::INFINITY),
            &run.satisfied_terminals,
            &run.deactivated_terminals,
            ext,
            ws,
        )
        .map_err(map_extract_error)?;
        prune_and_score(candidate, ws)
    };

    let mut needs_spt_safeguard = false;
    let primary_result = if extractor == Extractor::Best {
        let rev_res = extract_and_prune(Extractor::ReverseSph, ws);
        match rev_res {
            Ok((pruned_rev, obj_rev))
                if matches!(prune_root_spec, RootSpec::Fixed(_)) && obj_rev <= run.dual_bound =>
            {
                // Already certified optimal against the fixed-root dual lower bound; skip Edmonds.
                Ok((pruned_rev, obj_rev))
            }
            Ok((pruned_rev, obj_rev)) => {
                if !can_skip_spt_safeguard(obj_rev, run.dual_bound, run.cone_target_count) {
                    needs_spt_safeguard = true;
                }
                match extract_and_prune(Extractor::Edmonds, ws) {
                    Ok((pruned_edm, obj_edm)) => {
                        if !can_skip_spt_safeguard(obj_edm, run.dual_bound, run.cone_target_count) {
                            needs_spt_safeguard = true;
                        }
                        if obj_edm < obj_rev {
                            Ok((pruned_edm, obj_edm))
                        } else {
                            Ok((pruned_rev, obj_rev))
                        }
                    }
                    Err(
                        DirectedSolveError::ObjectiveOverflow
                        | DirectedSolveError::PayoffOverflow(_),
                    ) => {
                        needs_spt_safeguard = true;
                        Ok((pruned_rev, obj_rev))
                    }
                    Err(err) => Err(err),
                }
            }
            Err(DirectedSolveError::ObjectiveOverflow | DirectedSolveError::PayoffOverflow(_)) => {
                needs_spt_safeguard = true;
                extract_and_prune(Extractor::Edmonds, ws)
            }
            Err(err) => Err(err),
        }
    } else {
        let res = extract_and_prune(extractor, ws);
        match &res {
            Ok((_, obj)) => {
                needs_spt_safeguard =
                    !can_skip_spt_safeguard(*obj, run.dual_bound, run.cone_target_count);
            }
            Err(DirectedSolveError::ObjectiveOverflow | DirectedSolveError::PayoffOverflow(_)) => {
                needs_spt_safeguard = true;
            }
            Err(_) => {}
        }
        res
    };

    // Original-cost shortest-path safeguard inside the causal diamond V_cone:
    // skipped only when the primary solution is already certified within both
    // the formal `cone_target_count`-approximation factor and a tight 1%
    // certified relative gap against `run.dual_bound`; otherwise runs exact
    // double-double Dijkstra inside V_cone + strong pruning (falling back to
    // overflow-free exact distance-vs-prize trimming on PayoffOverflow).
    let eval_spt_safeguard =
        |ws: &mut DirectedWorkspace| -> Result<(Arborescence, f64), DirectedSolveError> {
            let spt = extract_original_cost_spt_in_cone(
                graph_arc,
                costs,
                root,
                orientation,
                required_terminals,
                ws,
            )?;
            match prune_and_score(spt, ws) {
                Ok(res) => Ok(res),
                Err(DirectedSolveError::PayoffOverflow(_)) => {
                    let direct = trim_spt_direct_from_dijkstra(
                        graph_arc,
                        costs,
                        root,
                        orientation,
                        required_terminals,
                        |v| prize_table.get(v).copied().unwrap_or(0.0),
                        ws,
                    );
                    let objective = score_directed_sparse_validated(
                        &direct,
                        costs,
                        positive_prizes,
                        &mut ws.score_marks,
                    )
                    .map_err(map_score_error)?;
                    Ok((direct, objective))
                }
                Err(err) => Err(err),
            }
        };

    let result = match primary_result {
        Ok((pruned_prim, obj_prim)) if !needs_spt_safeguard => Ok((pruned_prim, obj_prim)),
        Ok((pruned_prim, obj_prim)) => match eval_spt_safeguard(ws) {
            Ok((pruned_spt, obj_spt)) if obj_spt < obj_prim => Ok((pruned_spt, obj_spt)),
            Ok(_)
            | Err(DirectedSolveError::ObjectiveOverflow | DirectedSolveError::PayoffOverflow(_)) => {
                Ok((pruned_prim, obj_prim))
            }
            Err(err) => Err(err),
        },
        Err(DirectedSolveError::ObjectiveOverflow | DirectedSolveError::PayoffOverflow(_)) => {
            eval_spt_safeguard(ws)
        }
        Err(err) => Err(err),
    };

    ws.reduced_costs = rc_table;
    ws.prize_table = prize_table;

    let (pruned, objective) = result?;

    Ok(DirectedSolution {
        arborescence: pruned,
        objective,
        dual_bound: Some(run.dual_bound),
    })
}

/// Maximum certified objective-to-dual ratio (`1.01`, i.e. 1% certified relative gap)
/// at which the SPT safeguard may be skipped while also satisfying the formal
/// `factor`-approximation check.
const SPT_SKIP_MAX_RATIO: f64 = 1.01;

/// Returns `true` when `obj` is already provably within both `factor * dual_bound`
/// and `SPT_SKIP_MAX_RATIO * dual_bound` (with directed-rounding-safe bounds),
/// so skipping the SPT safeguard preserves both the formal approximation guarantee
/// and practical solution quality when extra zero-cost terminals inflate `factor`.
#[inline]
fn can_skip_spt_safeguard(obj: f64, dual_bound: f64, factor: usize) -> bool {
    if obj <= dual_bound {
        return true;
    }
    if factor <= 1 || dual_bound == 0.0 || !obj.is_finite() {
        return false;
    }
    let obj_ub = next_up_f64(obj);
    if !obj_ub.is_finite() {
        return false;
    }
    let effective_factor = (factor as f64).min(SPT_SKIP_MAX_RATIO);
    let prod = effective_factor * dual_bound;
    if !prod.is_finite() {
        return true;
    }
    obj_ub <= next_down_f64(prod)
}

/// Zero-cost adjacency wrapper restricting forward traversal strictly to
/// vertices marked inside the causal diamond `cone_marks`.
struct ConeFilteredAdjacency<'a, A: ?Sized> {
    inner: &'a A,
    costs: &'a [f64],
    cone_marks: &'a EpochSet,
}

impl<A: Adjacency + ?Sized> Adjacency for ConeFilteredAdjacency<'_, A> {
    #[inline]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[inline]
    fn edge_costs(&self) -> &[f64] {
        self.costs
    }

    #[inline]
    fn for_each_incident(&self, node: usize, mut f: impl FnMut(usize, usize)) {
        self.inner.for_each_incident(node, |arc_id, neighbor| {
            if self.cone_marks.contains(neighbor) {
                f(arc_id, neighbor);
            }
        });
    }
}

/// Computes an exact original-cost shortest-path arborescence rooted at `root`
/// restricted strictly to the causal diamond `ws.cone_marks` using
/// [`DijkstraWorkspace`]'s double-double / exact-sum distance arithmetic.
///
/// Leaves `ws.dijkstra` populated with the settled SPT and exact path sums so
/// [`trim_spt_direct_from_dijkstra`] can build an overflow-free guaranteed
/// sub-arborescence if strong pruning encounters intermediate `PayoffOverflow`.
fn extract_original_cost_spt_in_cone(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    orientation: Orientation,
    required_terminals: &[usize],
    ws: &mut DirectedWorkspace,
) -> Result<Arborescence, DirectedSolveError> {
    let graph = graph_arc.as_ref();
    match orientation {
        Orientation::Out => {
            let base = graph.out_view();
            let view = ConeFilteredAdjacency {
                inner: &base,
                costs,
                cone_marks: &ws.cone_marks,
            };
            ws.dijkstra
                .search_with_source_tie_break(&view, &[root], None, None, false, false)
        }
        Orientation::In => {
            let base = graph.in_view();
            let view = ConeFilteredAdjacency {
                inner: &base,
                costs,
                cone_marks: &ws.cone_marks,
            };
            ws.dijkstra
                .search_with_source_tie_break(&view, &[root], None, None, false, false)
        }
    }
    .map_err(map_sp_error)?;

    // Every required terminal is reachable inside V_cone; if it remained
    // unsettled, its exact shortest path from `root` overflowed f64::MAX.
    for &t in required_terminals {
        if !ws.dijkstra.is_settled(t) {
            return Err(DirectedSolveError::ObjectiveOverflow);
        }
    }

    let mut reached_nodes = ws.dijkstra.settled_nodes().to_vec();
    reached_nodes.sort_unstable();
    let mut edge_indices = Vec::with_capacity(reached_nodes.len().saturating_sub(1));
    for &node in &reached_nodes {
        if node != root {
            edge_indices.push(
                ws.dijkstra
                    .predecessor(node)
                    .expect("settled non-root vertex in V_cone has parent arc")
                    .1,
            );
        }
    }

    Ok(Arborescence::new_unchecked(
        Arc::clone(graph_arc),
        root,
        orientation,
        reached_nodes,
        edge_indices,
    ))
}

/// Overflow-free fallback trimming of the settled SPT in `ws.dijkstra`: keeps
/// `root`, all `required_terminals`, every settled vertex `v` whose exact
/// shortest-path distance `d(root, v)` is strictly less than its prize `π_v`,
/// and their SPT ancestor paths to `root`.
///
/// Never sums sibling subtree payoffs, so it cannot hit `PayoffOverflow`, and
/// its exact objective is provably `<= sum_v C_v(root) <= p * OPT_root`.
fn trim_spt_direct_from_dijkstra<P>(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    orientation: Orientation,
    required_terminals: &[usize],
    mut prize_of: P,
    ws: &mut DirectedWorkspace,
) -> Arborescence
where
    P: FnMut(usize) -> f64,
{
    ws.tree_marks.reset();
    ws.tree_marks.mark(root);
    let mut kept_nodes = vec![root];

    let mark_path = |start: usize,
                     tree_marks: &mut EpochSet,
                     kept_nodes: &mut Vec<usize>,
                     dijkstra: &DijkstraWorkspace| {
        let mut cur = start;
        while tree_marks.insert(cur) {
            kept_nodes.push(cur);
            cur = dijkstra
                .predecessor(cur)
                .expect("settled non-root vertex has predecessor")
                .0;
        }
    };

    for &t in required_terminals {
        mark_path(t, &mut ws.tree_marks, &mut kept_nodes, &ws.dijkstra);
    }

    let num_settled = ws.dijkstra.settled_nodes().len();
    for i in 0..num_settled {
        let v = ws.dijkstra.settled_nodes()[i];
        if v == root || ws.tree_marks.contains(v) {
            continue;
        }
        let p = prize_of(v);
        if p > 0.0 {
            let d_sum = ws
                .dijkstra
                .exact_node_sum(costs, v)
                .expect("settled vertex has exact path sum");
            if d_sum.cmp_exact(&NonnegExactSum::from_f64(p)) == Ordering::Less {
                mark_path(v, &mut ws.tree_marks, &mut kept_nodes, &ws.dijkstra);
            }
        }
    }

    kept_nodes.sort_unstable();
    let mut edge_indices = Vec::with_capacity(kept_nodes.len().saturating_sub(1));
    for &node in &kept_nodes {
        if node != root {
            edge_indices.push(
                ws.dijkstra
                    .predecessor(node)
                    .expect("kept non-root vertex has predecessor")
                    .1,
            );
        }
    }

    Arborescence::new_unchecked(
        Arc::clone(graph_arc),
        root,
        orientation,
        kept_nodes,
        edge_indices,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_oriented(
    dijkstra: &mut DijkstraWorkspace,
    graph: &DiGraph,
    costs: &[f64],
    orientation: Orientation,
    sources: &[usize],
    targets: Option<&[usize]>,
    cutoff: Option<f64>,
    fail_on_unsettled_overflow: bool,
) -> Result<(), ShortestPathError> {
    search_oriented_with_tie_break(
        dijkstra,
        graph,
        costs,
        orientation,
        sources,
        targets,
        cutoff,
        fail_on_unsettled_overflow,
        fail_on_unsettled_overflow,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_oriented_with_tie_break(
    dijkstra: &mut DijkstraWorkspace,
    graph: &DiGraph,
    costs: &[f64],
    orientation: Orientation,
    sources: &[usize],
    targets: Option<&[usize]>,
    cutoff: Option<f64>,
    fail_on_unsettled_overflow: bool,
    tie_break_sources: bool,
) -> Result<(), ShortestPathError> {
    match orientation {
        Orientation::Out => {
            let base = graph.out_view();
            let view = crate::graph::WeightedAdjacency::new(&base, costs);
            dijkstra.search_with_source_tie_break(
                &view,
                sources,
                targets,
                cutoff,
                fail_on_unsettled_overflow,
                tie_break_sources,
            )
        }
        Orientation::In => {
            let base = graph.in_view();
            let view = crate::graph::WeightedAdjacency::new(&base, costs);
            dijkstra.search_with_source_tie_break(
                &view,
                sources,
                targets,
                cutoff,
                fail_on_unsettled_overflow,
                tie_break_sources,
            )
        }
    }
}

fn solve_fixed_one_terminal(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    target: usize,
    orientation: Orientation,
    ws: &mut DirectedWorkspace,
) -> Result<DirectedSolution, DirectedSolveError> {
    let graph = graph_arc.as_ref();
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        orientation,
        &[root],
        Some(&[target]),
        None,
        true,
    )
    .map_err(map_sp_error)?;

    if !ws.dijkstra.is_settled(target) {
        return Err(DirectedSolveError::Infeasible {
            root: Some(root),
            unreachable_terminal: target,
        });
    }

    let mut nodes = vec![target];
    let mut edges = Vec::new();
    let mut cur = target;
    while cur != root {
        let (p, arc_id) = ws
            .dijkstra
            .predecessor(cur)
            .expect("settled non-source vertex has predecessor");
        edges.push(arc_id);
        nodes.push(p);
        cur = p;
    }
    nodes.sort_unstable();
    edges.reverse();

    let arb = Arborescence::new_unchecked(Arc::clone(graph_arc), root, orientation, nodes, edges);
    let (obj, floor_lb) =
        score_directed_sparse_validated_with_floor(&arb, costs, &[], &mut ws.score_marks)
            .map_err(map_score_error)?;
    Ok(DirectedSolution {
        arborescence: arb,
        objective: obj,
        dual_bound: Some(floor_lb),
    })
}

fn solve_fixed_two_terminals(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    t1: usize,
    t2: usize,
    orientation: Orientation,
    ws: &mut DirectedWorkspace,
) -> Result<DirectedSolution, DirectedSolveError> {
    let graph = graph_arc.as_ref();

    // 1. Targeted forward probe from `root` to `{t1, t2}` for feasibility + upper-bound cutoff.
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        orientation,
        &[root],
        Some(&[t1, t2]),
        None,
        true,
    )
    .map_err(map_sp_error)?;

    if !ws.dijkstra.is_settled(t1) {
        return Err(DirectedSolveError::Infeasible {
            root: Some(root),
            unreachable_terminal: t1,
        });
    }
    if !ws.dijkstra.is_settled(t2) {
        return Err(DirectedSolveError::Infeasible {
            root: Some(root),
            unreachable_terminal: t2,
        });
    }

    let d_r_t1 = ws.dijkstra.exact_node_sum(costs, t1).unwrap();
    let d_r_t2 = ws.dijkstra.exact_node_sum(costs, t2).unwrap();
    let mut ub_sum = d_r_t1;
    ub_sum.add_exact(&d_r_t2);
    // Never pass Some(f64::INFINITY) to DijkstraWorkspace::search.
    let ub_cutoff = ub_sum.finish().map(next_up_f64).filter(|x| x.is_finite());

    // 2. Backward Dijkstra from t1 (reversed orientation) bounded by ub_cutoff.
    let rev = orientation.reversed();
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        rev,
        &[t1],
        None,
        ub_cutoff,
        false,
    )
    .map_err(map_sp_error)?;
    let bwd1_nodes: Vec<usize> = ws.dijkstra.settled_nodes().to_vec();
    let mut bwd1_sums: Vec<NonnegExactSum> = Vec::with_capacity(bwd1_nodes.len());
    ws.node_to_local.reset();
    for (idx, &v) in bwd1_nodes.iter().enumerate() {
        ws.node_to_local.set(v, idx);
        bwd1_sums.push(ws.dijkstra.exact_node_sum(costs, v).unwrap());
    }

    // 3. Backward Dijkstra from t2 (reversed orientation) bounded by ub_cutoff.
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        rev,
        &[t2],
        None,
        ub_cutoff,
        false,
    )
    .map_err(map_sp_error)?;
    let bwd2_nodes: Vec<usize> = ws.dijkstra.settled_nodes().to_vec();
    let mut bwd2_sums: Vec<NonnegExactSum> = Vec::with_capacity(bwd2_nodes.len());
    ws.bwd2_idx.reset();
    for (idx, &v) in bwd2_nodes.iter().enumerate() {
        ws.bwd2_idx.set(v, idx);
        bwd2_sums.push(ws.dijkstra.exact_node_sum(costs, v).unwrap());
    }

    // 4. Forward Dijkstra from `root` bounded by ub_cutoff (leaves P_0 predecessors live).
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        orientation,
        &[root],
        None,
        ub_cutoff,
        false,
    )
    .map_err(map_sp_error)?;

    // 5. Evaluate branching candidates strictly over the smallest settled set (no 0..n scan).
    let fwd_settled = ws.dijkstra.settled_nodes();
    let candidate_slice: Vec<usize> =
        if fwd_settled.len() <= bwd1_nodes.len() && fwd_settled.len() <= bwd2_nodes.len() {
            fwd_settled.to_vec()
        } else if bwd1_nodes.len() <= bwd2_nodes.len() {
            bwd1_nodes.clone()
        } else {
            bwd2_nodes.clone()
        };

    let mut best_v = root;
    let mut best_sum: Option<NonnegExactSum> = None;

    for v in candidate_slice {
        if !ws.dijkstra.is_settled(v) {
            continue;
        }
        let Some(&i1) = ws.node_to_local.get(v) else {
            continue;
        };
        let Some(&i2) = ws.bwd2_idx.get(v) else {
            continue;
        };
        let mut total = ws.dijkstra.exact_node_sum(costs, v).unwrap();
        total.add_exact(&bwd1_sums[i1]);
        total.add_exact(&bwd2_sums[i2]);

        let better = match &best_sum {
            None => true,
            Some(cur_best) => match total.cmp_exact(cur_best) {
                Ordering::Less => true,
                Ordering::Equal => v < best_v,
                Ordering::Greater => false,
            },
        };
        if better {
            best_v = v;
            best_sum = Some(total);
        }
    }
    debug_assert!(best_sum.is_some());

    // 6. Reconstruct U = P_0 ∪ P_1 ∪ P_2.
    let mut u_arcs = Vec::new();
    let mut cur = best_v;
    while cur != root {
        let (p, arc_id) = ws
            .dijkstra
            .predecessor(cur)
            .expect("settled best_v has path from root");
        u_arcs.push(arc_id);
        cur = p;
    }

    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        orientation,
        &[best_v],
        Some(&[t1, t2]),
        None,
        false,
    )
    .map_err(map_sp_error)?;

    for &t in &[t1, t2] {
        let mut c = t;
        while c != best_v {
            let (p, arc_id) = ws
                .dijkstra
                .predecessor(c)
                .expect("terminal reachable from best_v");
            u_arcs.push(arc_id);
            c = p;
        }
    }

    u_arcs.sort_unstable();
    u_arcs.dedup();

    let arb = reconstruct_arborescence_from_arc_subset(
        graph_arc,
        costs,
        root,
        orientation,
        &[t1, t2],
        &u_arcs,
    );
    let (obj, floor_lb) =
        score_directed_sparse_validated_with_floor(&arb, costs, &[], &mut ws.score_marks)
            .map_err(map_score_error)?;
    Ok(DirectedSolution {
        arborescence: arb,
        objective: obj,
        dual_bound: Some(floor_lb),
    })
}

/// Exact $O(m + n \log n)$ unrooted solver for pure mandatory-terminal problems
/// ($\pi \equiv 0$, `|T| <= 2`) under `RootSpec::Any` (`allowed_roots = None`)
/// or `RootSpec::Candidates(R)` (`allowed_roots = Some(R)`).
fn solve_unrooted_exact_small(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    required_terminals: &[usize],
    allowed_roots: Option<&[usize]>,
    orientation: Orientation,
    ws: &mut DirectedWorkspace,
) -> Result<DirectedSolution, DirectedSolveError> {
    match required_terminals {
        [] => {
            let root = match allowed_roots {
                Some(r) => r[0], // canonical sorted & nonempty
                None => 0,
            };
            let arb = Arborescence::new_unchecked(
                Arc::clone(graph_arc),
                root,
                orientation,
                vec![root],
                Vec::new(),
            );
            Ok(DirectedSolution {
                arborescence: arb,
                objective: 0.0,
                dual_bound: Some(0.0),
            })
        }
        &[t] => match allowed_roots {
            None => {
                let arb = Arborescence::new_unchecked(
                    Arc::clone(graph_arc),
                    t,
                    orientation,
                    vec![t],
                    Vec::new(),
                );
                Ok(DirectedSolution {
                    arborescence: arb,
                    objective: 0.0,
                    dual_bound: Some(0.0),
                })
            }
            Some(roots) => {
                if roots.binary_search(&t).is_ok() {
                    let arb = Arborescence::new_unchecked(
                        Arc::clone(graph_arc),
                        t,
                        orientation,
                        vec![t],
                        Vec::new(),
                    );
                    return Ok(DirectedSolution {
                        arborescence: arb,
                        objective: 0.0,
                        dual_bound: Some(0.0),
                    });
                }
                let graph = graph_arc.as_ref();
                search_oriented(
                    &mut ws.dijkstra,
                    graph,
                    costs,
                    orientation,
                    roots,
                    Some(&[t]),
                    None,
                    true,
                )
                .map_err(map_sp_error)?;

                if !ws.dijkstra.is_settled(t) {
                    return Err(DirectedSolveError::Infeasible {
                        root: None,
                        unreachable_terminal: t,
                    });
                }
                let root = ws
                    .dijkstra
                    .smallest_tied_source(t)
                    .expect("settled target has source");
                let mut nodes = vec![t];
                let mut edges = Vec::new();
                let mut cur = t;
                while cur != root {
                    let Some((p, arc_id)) = ws.dijkstra.predecessor(cur) else {
                        // A smaller candidate root reached another candidate root at cost 0.0,
                        // leaving the intermediate candidate root without a predecessor pointer.
                        return solve_fixed_one_terminal(
                            graph_arc,
                            costs,
                            root,
                            t,
                            orientation,
                            ws,
                        );
                    };
                    edges.push(arc_id);
                    nodes.push(p);
                    cur = p;
                }
                nodes.sort_unstable();
                edges.reverse();

                let arb = Arborescence::new_unchecked(
                    Arc::clone(graph_arc),
                    root,
                    orientation,
                    nodes,
                    edges,
                );
                let (obj, floor_lb) = score_directed_sparse_validated_with_floor(
                    &arb,
                    costs,
                    &[],
                    &mut ws.score_marks,
                )
                .map_err(map_score_error)?;
                Ok(DirectedSolution {
                    arborescence: arb,
                    objective: obj,
                    dual_bound: Some(floor_lb),
                })
            }
        },
        &[t1, t2] => match allowed_roots {
            None => solve_unrooted_any_two_terminals(graph_arc, costs, t1, t2, orientation, ws),
            Some(roots) => solve_unrooted_candidates_two_terminals(
                graph_arc,
                costs,
                roots,
                t1,
                t2,
                orientation,
                ws,
            ),
        },
        _ => unreachable!("solve_unrooted_exact_small called with |T| > 2"),
    }
}

fn has_unweighted_common_ancestor(
    graph: &DiGraph,
    orientation: Orientation,
    allowed_roots: Option<&[usize]>,
    t1: usize,
    t2: usize,
    ws: &mut DirectedWorkspace,
) -> bool {
    ws.anc_marks.reset();
    ws.bfs_queue.clear();
    ws.anc_marks.mark(t1);
    ws.bfs_queue.push(t1);
    let mut c1 = 0;
    while c1 < ws.bfs_queue.len() {
        let v = ws.bfs_queue[c1];
        c1 += 1;
        graph.for_each_backward(orientation, v, |_arc, u| {
            if ws.anc_marks.insert(u) {
                ws.bfs_queue.push(u);
            }
        });
    }

    ws.cone_marks.reset();
    ws.bfs_queue.clear();
    ws.cone_marks.mark(t2);
    ws.bfs_queue.push(t2);
    let mut c2 = 0;
    let mut any_common = ws.anc_marks.contains(t2);
    while c2 < ws.bfs_queue.len() {
        let v = ws.bfs_queue[c2];
        c2 += 1;
        graph.for_each_backward(orientation, v, |_arc, u| {
            if ws.cone_marks.insert(u) {
                if ws.anc_marks.contains(u) {
                    any_common = true;
                }
                ws.bfs_queue.push(u);
            }
        });
    }

    match allowed_roots {
        None => any_common,
        Some(roots) => roots
            .iter()
            .any(|&r| ws.anc_marks.contains(r) && ws.cone_marks.contains(r)),
    }
}

fn solve_unrooted_any_two_terminals(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    t1: usize,
    t2: usize,
    orientation: Orientation,
    ws: &mut DirectedWorkspace,
) -> Result<DirectedSolution, DirectedSolveError> {
    let graph = graph_arc.as_ref();
    let rev = orientation.reversed();

    // 1. Backward Dijkstra from t1.
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        rev,
        &[t1],
        None,
        None,
        false,
    )
    .map_err(map_sp_error)?;
    let ub_cutoff = ws
        .dijkstra
        .exact_node_sum(costs, t2)
        .and_then(|s| s.finish())
        .map(next_up_f64)
        .filter(|x| x.is_finite());

    let bwd1_nodes: Vec<usize> = ws.dijkstra.settled_nodes().to_vec();
    let mut bwd1_sums: Vec<NonnegExactSum> = Vec::with_capacity(bwd1_nodes.len());
    ws.node_to_local.reset();
    for (idx, &v) in bwd1_nodes.iter().enumerate() {
        ws.node_to_local.set(v, idx);
        bwd1_sums.push(ws.dijkstra.exact_node_sum(costs, v).unwrap());
    }

    // 2. Backward Dijkstra from t2 bounded by ub_cutoff (if t2 reached t1).
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        rev,
        &[t2],
        None,
        ub_cutoff,
        false,
    )
    .map_err(map_sp_error)?;

    // Evaluate strictly over the smaller settled set.
    let bwd2_settled = ws.dijkstra.settled_nodes();
    let candidate_slice: Vec<usize> = if bwd2_settled.len() <= bwd1_nodes.len() {
        bwd2_settled.to_vec()
    } else {
        bwd1_nodes.clone()
    };

    let mut best_v: Option<usize> = None;
    let mut best_sum: Option<NonnegExactSum> = None;
    for v in candidate_slice {
        if !ws.dijkstra.is_settled(v) {
            continue;
        }
        let Some(&i1) = ws.node_to_local.get(v) else {
            continue;
        };
        let mut total = bwd1_sums[i1].clone();
        total.add_exact(&ws.dijkstra.exact_node_sum(costs, v).unwrap());
        let better = match &best_sum {
            None => true,
            Some(cur_best) => match total.cmp_exact(cur_best) {
                Ordering::Less => true,
                Ordering::Equal => v < best_v.unwrap(),
                Ordering::Greater => false,
            },
        };
        if better {
            best_v = Some(v);
            best_sum = Some(total);
        }
    }

    let Some(root) = best_v else {
        if has_unweighted_common_ancestor(graph, orientation, None, t1, t2, ws) {
            return Err(DirectedSolveError::ObjectiveOverflow);
        }
        return Err(DirectedSolveError::Infeasible {
            root: None,
            unreachable_terminal: t2,
        });
    };

    // Reconstruct P_1 ∪ P_2 from `root` in one forward Dijkstra.
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        orientation,
        &[root],
        Some(&[t1, t2]),
        None,
        false,
    )
    .map_err(map_sp_error)?;

    let mut u_arcs = Vec::new();
    for &t in &[t1, t2] {
        let mut c = t;
        while c != root {
            let (p, arc_id) = ws
                .dijkstra
                .predecessor(c)
                .expect("terminal reachable from best root");
            u_arcs.push(arc_id);
            c = p;
        }
    }
    u_arcs.sort_unstable();
    u_arcs.dedup();

    let arb = reconstruct_arborescence_from_arc_subset(
        graph_arc,
        costs,
        root,
        orientation,
        &[t1, t2],
        &u_arcs,
    );
    let (obj, floor_lb) =
        score_directed_sparse_validated_with_floor(&arb, costs, &[], &mut ws.score_marks)
            .map_err(map_score_error)?;
    Ok(DirectedSolution {
        arborescence: arb,
        objective: obj,
        dual_bound: Some(floor_lb),
    })
}

fn solve_unrooted_candidates_two_terminals(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    roots: &[usize],
    t1: usize,
    t2: usize,
    orientation: Orientation,
    ws: &mut DirectedWorkspace,
) -> Result<DirectedSolution, DirectedSolveError> {
    let graph = graph_arc.as_ref();

    // 1. Optional quick forward probe from R to {t1, t2} for an upper-bound cutoff when
    //    the same candidate root happens to reach both terminals.
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        orientation,
        roots,
        Some(&[t1, t2]),
        None,
        false,
    )
    .map_err(map_sp_error)?;

    let ub_cutoff = if ws.dijkstra.is_settled(t1)
        && ws.dijkstra.is_settled(t2)
        && ws.dijkstra.nearest_source(t1) == ws.dijkstra.nearest_source(t2)
    {
        let mut s = ws.dijkstra.exact_node_sum(costs, t1).unwrap();
        s.add_exact(&ws.dijkstra.exact_node_sum(costs, t2).unwrap());
        s.finish().map(next_up_f64).filter(|x| x.is_finite())
    } else {
        None
    };

    // 2. Backward Dijkstra from t1 bounded by ub_cutoff.
    let rev = orientation.reversed();
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        rev,
        &[t1],
        None,
        ub_cutoff,
        false,
    )
    .map_err(map_sp_error)?;
    let bwd1_nodes: Vec<usize> = ws.dijkstra.settled_nodes().to_vec();
    let mut bwd1_sums: Vec<NonnegExactSum> = Vec::with_capacity(bwd1_nodes.len());
    ws.node_to_local.reset();
    for (idx, &v) in bwd1_nodes.iter().enumerate() {
        ws.node_to_local.set(v, idx);
        bwd1_sums.push(ws.dijkstra.exact_node_sum(costs, v).unwrap());
    }

    // 3. Backward Dijkstra from t2 bounded by ub_cutoff.
    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        rev,
        &[t2],
        None,
        ub_cutoff,
        false,
    )
    .map_err(map_sp_error)?;
    let bwd2_nodes: Vec<usize> = ws.dijkstra.settled_nodes().to_vec();
    let mut bwd2_sums: Vec<NonnegExactSum> = Vec::with_capacity(bwd2_nodes.len());
    ws.bwd2_idx.reset();
    for (idx, &v) in bwd2_nodes.iter().enumerate() {
        ws.bwd2_idx.set(v, idx);
        bwd2_sums.push(ws.dijkstra.exact_node_sum(costs, v).unwrap());
    }

    // 4. Multi-source forward Dijkstra from R bounded by ub_cutoff (leaves P_0 predecessors live).
    //    Enable cross-source zero-cost tie-breaking while allowing unrelated overflowing arcs.
    search_oriented_with_tie_break(
        &mut ws.dijkstra,
        graph,
        costs,
        orientation,
        roots,
        None,
        ub_cutoff,
        false,
        true,
    )
    .map_err(map_sp_error)?;

    // 5. Evaluate branching candidates strictly over the smallest settled set.
    let fwd_settled = ws.dijkstra.settled_nodes();
    let candidate_slice: Vec<usize> =
        if fwd_settled.len() <= bwd1_nodes.len() && fwd_settled.len() <= bwd2_nodes.len() {
            fwd_settled.to_vec()
        } else if bwd1_nodes.len() <= bwd2_nodes.len() {
            bwd1_nodes.clone()
        } else {
            bwd2_nodes.clone()
        };

    let mut best: Option<(NonnegExactSum, usize, usize)> = None; // (total, root, branching_v)
    for v in candidate_slice {
        if !ws.dijkstra.is_settled(v) {
            continue;
        }
        let Some(&i1) = ws.node_to_local.get(v) else {
            continue;
        };
        let Some(&i2) = ws.bwd2_idx.get(v) else {
            continue;
        };
        let r_v = ws.dijkstra.smallest_tied_source(v).unwrap();
        let mut total = ws.dijkstra.exact_node_sum(costs, v).unwrap();
        total.add_exact(&bwd1_sums[i1]);
        total.add_exact(&bwd2_sums[i2]);

        let better = match &best {
            None => true,
            Some((cur_sum, cur_r, cur_v)) => match total.cmp_exact(cur_sum) {
                Ordering::Less => true,
                Ordering::Equal => (r_v, v) < (*cur_r, *cur_v),
                Ordering::Greater => false,
            },
        };
        if better {
            best = Some((total, r_v, v));
        }
    }

    let Some((_, best_root, best_v)) = best else {
        if has_unweighted_common_ancestor(graph, orientation, Some(roots), t1, t2, ws) {
            return Err(DirectedSolveError::ObjectiveOverflow);
        }
        return Err(DirectedSolveError::Infeasible {
            root: None,
            unreachable_terminal: t2,
        });
    };

    // 6. Reconstruct U = P_0 ∪ P_1 ∪ P_2.
    let mut u_arcs = Vec::new();
    let mut cur = best_v;
    let mut needs_single_source_p0 = false;
    while cur != best_root {
        match ws.dijkstra.predecessor(cur) {
            Some((p, arc_id)) => {
                u_arcs.push(arc_id);
                cur = p;
            }
            None => {
                // `best_root` reached an intermediate candidate root at cost 0.0,
                // leaving that candidate root without a predecessor in the multi-source pass.
                needs_single_source_p0 = true;
                break;
            }
        }
    }
    if needs_single_source_p0 {
        u_arcs.clear();
        search_oriented(
            &mut ws.dijkstra,
            graph,
            costs,
            orientation,
            &[best_root],
            Some(&[best_v]),
            None,
            false,
        )
        .map_err(map_sp_error)?;
        let mut c = best_v;
        while c != best_root {
            let (p, arc_id) = ws
                .dijkstra
                .predecessor(c)
                .expect("best_v reachable from best_root");
            u_arcs.push(arc_id);
            c = p;
        }
    }

    search_oriented(
        &mut ws.dijkstra,
        graph,
        costs,
        orientation,
        &[best_v],
        Some(&[t1, t2]),
        None,
        false,
    )
    .map_err(map_sp_error)?;

    for &t in &[t1, t2] {
        let mut c = t;
        while c != best_v {
            let (p, arc_id) = ws
                .dijkstra
                .predecessor(c)
                .expect("terminal reachable from best_v");
            u_arcs.push(arc_id);
            c = p;
        }
    }

    u_arcs.sort_unstable();
    u_arcs.dedup();

    let arb = reconstruct_arborescence_from_arc_subset(
        graph_arc,
        costs,
        best_root,
        orientation,
        &[t1, t2],
        &u_arcs,
    );
    let (obj, floor_lb) =
        score_directed_sparse_validated_with_floor(&arb, costs, &[], &mut ws.score_marks)
            .map_err(map_score_error)?;
    Ok(DirectedSolution {
        arborescence: arb,
        objective: obj,
        dual_bound: Some(floor_lb),
    })
}

/// Runs a shortest-path arborescence from `root` inside the tiny arc subset
/// `arc_subset` and prunes leaves outside `{root} ∪ targets`, guaranteeing a
/// valid [`Arborescence`] even when shortest paths share vertices or contain
/// zero-cost cycles.
pub(crate) fn reconstruct_arborescence_from_arc_subset(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    orientation: Orientation,
    targets: &[usize],
    arc_subset: &[usize],
) -> Arborescence {
    let graph = graph_arc.as_ref();

    let mut sub_nodes = Vec::with_capacity(arc_subset.len() * 2 + 1);
    sub_nodes.push(root);
    for &t in targets {
        sub_nodes.push(t);
    }
    for &arc_id in arc_subset {
        let [u, v] = graph.oriented_endpoints(orientation, arc_id);
        sub_nodes.push(u);
        sub_nodes.push(v);
    }
    sub_nodes.sort_unstable();
    sub_nodes.dedup();

    let k = sub_nodes.len();
    let local_root = sub_nodes.binary_search(&root).unwrap();
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); k];
    for &arc_id in arc_subset {
        let [u, v] = graph.oriented_endpoints(orientation, arc_id);
        let lu = sub_nodes.binary_search(&u).unwrap();
        let lv = sub_nodes.binary_search(&v).unwrap();
        adj[lu].push((lv, arc_id));
    }

    #[derive(Clone, Copy)]
    struct OrdF(f64);
    impl PartialEq for OrdF {
        fn eq(&self, other: &Self) -> bool {
            self.0.total_cmp(&other.0) == Ordering::Equal
        }
    }
    impl Eq for OrdF {}
    impl PartialOrd for OrdF {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for OrdF {
        fn cmp(&self, other: &Self) -> Ordering {
            self.0.total_cmp(&other.0)
        }
    }

    let mut dist: Vec<Option<f64>> = vec![None; k];
    let mut settled = vec![false; k];
    let mut parent: Vec<Option<(usize, usize)>> = vec![None; k];
    let mut heap: BinaryHeap<Reverse<(OrdF, usize)>> = BinaryHeap::new();

    dist[local_root] = Some(0.0);
    heap.push(Reverse((OrdF(0.0), local_root)));

    while let Some(Reverse((OrdF(du), u))) = heap.pop() {
        if settled[u] {
            continue;
        }
        settled[u] = true;
        for &(v, arc_id) in &adj[u] {
            if settled[v] {
                continue;
            }
            let cand = du + costs[arc_id];
            let replace = match dist[v] {
                None => true,
                Some(cur) => match cand.total_cmp(&cur) {
                    Ordering::Less => true,
                    Ordering::Equal => parent[v].is_none_or(|(_, prev)| arc_id < prev),
                    Ordering::Greater => false,
                },
            };
            if replace {
                dist[v] = Some(cand);
                parent[v] = Some((u, arc_id));
                heap.push(Reverse((OrdF(cand), v)));
            }
        }
    }

    let mut keep = vec![false; k];
    keep[local_root] = true;
    for &t in targets {
        let mut cur = sub_nodes.binary_search(&t).unwrap();
        while !keep[cur] {
            keep[cur] = true;
            cur = parent[cur].expect("target reachable in arc_subset").0;
        }
    }

    let mut final_nodes = Vec::new();
    let mut final_edges = Vec::new();
    for (i, &is_kept) in keep.iter().enumerate() {
        if is_kept {
            final_nodes.push(sub_nodes[i]);
            if i != local_root {
                final_edges.push(parent[i].unwrap().1);
            }
        }
    }

    Arborescence::new_unchecked(
        Arc::clone(graph_arc),
        root,
        orientation,
        final_nodes,
        final_edges,
    )
}

fn map_dual_error(err: DualAscentError) -> DirectedSolveError {
    match err {
        DualAscentError::UnrootedNotSupported => DirectedSolveError::UnrootedNotSupported,
        DualAscentError::Infeasible {
            root,
            unreachable_terminal,
        } => DirectedSolveError::Infeasible {
            root: Some(root),
            unreachable_terminal,
        },
        DualAscentError::CapacityExceeded { requested, limit } => {
            DirectedSolveError::CapacityExceeded { requested, limit }
        }
    }
}

fn map_extract_error(err: ExtractError) -> DirectedSolveError {
    match err {
        ExtractError::Infeasible {
            root,
            unreachable_terminal,
        } => DirectedSolveError::Infeasible {
            root: Some(root),
            unreachable_terminal,
        },
        ExtractError::CapacityExceeded { requested, limit } => {
            DirectedSolveError::CapacityExceeded { requested, limit }
        }
        ExtractError::UnrootedNotSupported => DirectedSolveError::UnrootedNotSupported,
        ExtractError::GraphMismatch
        | ExtractError::OrientationMismatch { .. }
        | ExtractError::RootMismatch { .. } => {
            unreachable!("internal solve_directed passes matched dual and problem")
        }
    }
}

fn map_prune_error(err: DirectedPruneError) -> DirectedSolveError {
    match err {
        DirectedPruneError::PayoffOverflow(node) => DirectedSolveError::PayoffOverflow(node),
        DirectedPruneError::GraphMismatch
        | DirectedPruneError::OrientationMismatch { .. }
        | DirectedPruneError::RootMismatch { .. }
        | DirectedPruneError::MissingRequiredTerminal(_)
        | DirectedPruneError::NoValidRoot => {
            unreachable!("internal solve_directed passes matched candidate and problem")
        }
    }
}

fn map_score_error(err: DirectedScoreError) -> DirectedSolveError {
    match err {
        DirectedScoreError::ObjectiveOverflow => DirectedSolveError::ObjectiveOverflow,
        DirectedScoreError::GraphMismatch
        | DirectedScoreError::OrientationMismatch { .. }
        | DirectedScoreError::InvalidRoot(_)
        | DirectedScoreError::MissingRequiredTerminal(_) => {
            unreachable!("internal solve_directed passes validated arborescence")
        }
    }
}

fn map_sp_error(err: ShortestPathError) -> DirectedSolveError {
    match err {
        ShortestPathError::DistanceOverflow { .. } => DirectedSolveError::ObjectiveOverflow,
        ShortestPathError::CapacityExceeded { requested, limit } => {
            DirectedSolveError::CapacityExceeded { requested, limit }
        }
        _ => unreachable!("validated inputs cannot trigger shortest-path validation errors"),
    }
}
