use std::{cmp::Ordering, fmt, sync::Arc};

use super::{DirectedProblem, DirectedWorkspace, RootSpec};
use crate::{
    DiGraph, Orientation,
    forest::{NonnegExactSum, next_up_f64, sub_down_f64, sub_up_f64},
};

/// Certified output of prize-collecting Wong dual ascent from a fixed root.
///
/// All reduced costs $\hat{\bar{c}}_a$ and `dual_bound` ($\widehat{\mathrm{LB}}$)
/// are computed with directed-rounding-safe arithmetic (`two_sum` +
/// `next_down_f64` + `NonnegExactSum::finish_floor`), guaranteeing:
/// - `reduced_costs[a] >= 0.0` on all arcs inside the causal diamond $V_{\text{cone}}$
///   (`f64::INFINITY` outside $V_{\text{cone}}$),
/// - `dual_bound <= exact_optimum` strictly in `f64` (zero epsilon slack),
/// - any arc with `reduced_costs[a] > dual.gap_upper_bound(upper_bound)` cannot
///   belong to any minimal optimal fixed-root arborescence.
#[derive(Debug)]
pub struct DualAscentResult {
    graph: Arc<DiGraph>,
    root: usize,
    orientation: Orientation,
    reduced_costs: Vec<f64>,
    dual_bound: f64,
    satisfied_terminals: Vec<usize>,
    deactivated_terminals: Vec<usize>,
}

impl DualAscentResult {
    /// Returns a reference to the underlying [`DiGraph`].
    #[inline]
    pub fn graph(&self) -> &DiGraph {
        &self.graph
    }

    /// Returns the shared `Arc<DiGraph>` handle for identity checks.
    #[inline]
    pub fn graph_arc(&self) -> &Arc<DiGraph> {
        &self.graph
    }

    /// Returns the fixed root vertex ID used for dual ascent.
    #[inline]
    pub fn root(&self) -> usize {
        self.root
    }

    /// Returns the arborescence [`Orientation`] used for dual ascent.
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Returns reduced arc costs aligned with `0..graph.num_edges()`.
    ///
    /// Arcs outside the causal diamond $V_{\text{cone}}$ carry `f64::INFINITY`.
    #[inline]
    pub fn reduced_costs(&self) -> &[f64] {
        &self.reduced_costs
    }

    /// Returns the certified lower bound on the fixed-root prize-collecting objective.
    #[inline]
    pub fn dual_bound(&self) -> f64 {
        self.dual_bound
    }

    /// Returns terminals that reached `root` along zero-reduced-cost arcs while
    /// still active, recorded in satisfaction order.
    #[inline]
    pub fn satisfied_terminals(&self) -> &[usize] {
        &self.satisfied_terminals
    }

    /// Returns non-mandatory prized terminals whose prize budgets were exhausted
    /// before reaching `root`, recorded in deactivation order.
    #[inline]
    pub fn deactivated_terminals(&self) -> &[usize] {
        &self.deactivated_terminals
    }

    /// Returns a directed-rounding-safe upper bound on
    /// $\mathrm{UB}^{\text{exact}} - \mathrm{LB}^{\text{exact}}$ given a
    /// round-to-nearest objective `upper_bound`.
    ///
    /// Safe for fixed-root MIP arc fixing: retaining all arcs with
    /// `self.reduced_costs()[a] <= self.gap_upper_bound(upper_bound)` never
    /// eliminates an optimal arc due to IEEE-754 rounding drift.
    #[inline]
    pub fn gap_upper_bound(&self, upper_bound: f64) -> f64 {
        if !upper_bound.is_finite() || upper_bound < 0.0 {
            return f64::INFINITY;
        }
        sub_up_f64(next_up_f64(upper_bound), self.dual_bound)
    }
}

/// Internal workspace-backed output of fixed-root dual ascent without forcing
/// dense `O(m)` `reduced_costs` export.
pub(crate) struct DualAscentRun {
    pub(crate) dual_bound: f64,
    pub(crate) cone_target_count: usize,
    pub(crate) satisfied_terminals: Vec<usize>,
    pub(crate) deactivated_terminals: Vec<usize>,
}

/// Error returned by [`dual_ascent`].
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum DualAscentError {
    /// [`dual_ascent`] requires a [`RootSpec::Fixed`] problem.
    UnrootedNotSupported,
    /// A mandatory terminal is unreachable from `root` under the problem's orientation.
    Infeasible {
        /// Fixed root vertex ID.
        root: usize,
        /// A mandatory terminal unreachable from `root`.
        unreachable_terminal: usize,
    },
    /// Graph size exceeded the `u32`-indexed internal heap limit.
    CapacityExceeded {
        /// Requested vertex count.
        requested: usize,
        /// Maximum supported vertex count.
        limit: usize,
    },
}

impl fmt::Display for DualAscentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnrootedNotSupported => {
                write!(f, "dual_ascent requires a fixed root (RootSpec::Fixed)")
            }
            Self::Infeasible {
                root,
                unreachable_terminal,
            } => {
                write!(
                    f,
                    "required terminal {unreachable_terminal} is unreachable from root {root}"
                )
            }
            Self::CapacityExceeded { requested, limit } => {
                write!(
                    f,
                    "graph vertex count {requested} exceeds supported dual-ascent capacity {limit}"
                )
            }
        }
    }
}

impl std::error::Error for DualAscentError {}

/// Runs causal-diamond-filtered prize-collecting Wong dual ascent for a
/// fixed-root [`DirectedProblem`].
pub fn dual_ascent(problem: &DirectedProblem) -> Result<DualAscentResult, DualAscentError> {
    let RootSpec::Fixed(root) = *problem.root() else {
        return Err(DualAscentError::UnrootedNotSupported);
    };
    let graph = problem.graph();
    let mut workspace = DirectedWorkspace::try_new(graph.num_nodes(), graph.num_edges())
        .map_err(|(requested, limit)| DualAscentError::CapacityExceeded { requested, limit })?;

    let prizes = problem.prizes();
    let sparse_prizes: Vec<(usize, f64)> = prizes
        .iter()
        .enumerate()
        .filter_map(|(v, &p)| (p > 0.0).then_some((v, p)))
        .collect();

    let run = dual_ascent_fixed_in_workspace(
        graph,
        graph.edge_costs(),
        root,
        problem.orientation(),
        &sparse_prizes,
        problem.required_terminals(),
        &mut workspace,
    )?;

    let mut reduced_costs = vec![f64::INFINITY; graph.num_edges()];
    for &arc_id in &workspace.cone_arcs {
        reduced_costs[arc_id] = *workspace
            .reduced_costs
            .get(arc_id)
            .expect("cone arc reduced cost was initialized");
    }

    Ok(DualAscentResult {
        graph: Arc::clone(problem.graph_arc()),
        root,
        orientation: problem.orientation(),
        reduced_costs,
        dual_bound: run.dual_bound,
        satisfied_terminals: run.satisfied_terminals,
        deactivated_terminals: run.deactivated_terminals,
    })
}

/// Core sparse-friendly causal-diamond Wong dual ascent executing in `ws`.
///
/// On return:
/// - `ws.cone_marks` marks $V_{\text{cone}}$,
/// - `ws.cone_arcs` lists all arcs with both endpoints in $V_{\text{cone}}$,
/// - `ws.reduced_costs` holds the final reduced cost for every arc in `ws.cone_arcs`
///   (and is unset for arcs outside $V_{\text{cone}}$).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dual_ascent_fixed_in_workspace(
    graph: &DiGraph,
    costs: &[f64],
    root: usize,
    orientation: Orientation,
    positive_prizes: &[(usize, f64)],
    required_terminals: &[usize],
    ws: &mut DirectedWorkspace,
) -> Result<DualAscentRun, DualAscentError> {
    debug_assert_eq!(graph.num_nodes(), ws.num_nodes);
    debug_assert_eq!(graph.num_edges(), ws.num_edges);
    debug_assert_eq!(costs.len(), ws.num_edges);

    ws.anc_marks.reset();
    ws.cone_marks.reset();
    ws.mandatory_marks.reset();
    ws.active_flags.reset();
    ws.budgets.reset();
    ws.reduced_costs.reset();
    ws.active_heap.clear();
    ws.bfs_queue.clear();
    ws.cone_nodes.clear();
    ws.cone_arcs.clear();

    // Stage 1: Causal-diamond filtering V_cone = V_anc(K) ∩ Reach_{V_anc(K)}(root).
    for &t in required_terminals {
        if ws.anc_marks.insert(t) {
            ws.bfs_queue.push(t);
        }
    }
    for &(v, p) in positive_prizes {
        debug_assert!(p > 0.0);
        if ws.anc_marks.insert(v) {
            ws.bfs_queue.push(v);
        }
    }

    if ws.bfs_queue.is_empty() {
        ws.cone_marks.mark(root);
        ws.cone_nodes.push(root);
        return Ok(DualAscentRun {
            dual_bound: 0.0,
            cone_target_count: 0,
            satisfied_terminals: Vec::new(),
            deactivated_terminals: Vec::new(),
        });
    }

    // Backward BFS from K to stamp V_anc(K).
    let mut cursor = 0usize;
    while cursor < ws.bfs_queue.len() {
        let v = ws.bfs_queue[cursor];
        cursor += 1;
        graph.for_each_backward(orientation, v, |_arc, u| {
            if ws.anc_marks.insert(u) {
                ws.bfs_queue.push(u);
            }
        });
    }

    // Short-circuit if root cannot reach any vertex in K.
    if !ws.anc_marks.contains(root) {
        if let Some(&t) = required_terminals.first() {
            return Err(DualAscentError::Infeasible {
                root,
                unreachable_terminal: t,
            });
        }
        let mut omitted = NonnegExactSum::new();
        for &(v, p) in positive_prizes {
            if v != root {
                omitted.add(p);
            }
        }
        ws.cone_marks.mark(root);
        ws.cone_nodes.push(root);
        return Ok(DualAscentRun {
            dual_bound: omitted.finish_floor(),
            cone_target_count: 0,
            satisfied_terminals: Vec::new(),
            deactivated_terminals: Vec::new(),
        });
    }

    // Forward BFS from root restricted to V_anc(K) to stamp V_cone.
    ws.cone_marks.mark(root);
    ws.cone_nodes.push(root);
    let mut f_cursor = 0usize;
    while f_cursor < ws.cone_nodes.len() {
        let u = ws.cone_nodes[f_cursor];
        f_cursor += 1;
        graph.for_each_forward(orientation, u, |_arc, v| {
            if ws.anc_marks.contains(v) && ws.cone_marks.insert(v) {
                ws.cone_nodes.push(v);
            }
        });
    }

    for &t in required_terminals {
        if !ws.cone_marks.contains(t) {
            return Err(DualAscentError::Infeasible {
                root,
                unreachable_terminal: t,
            });
        }
    }

    // Initialize reduced costs strictly on arcs inside V_cone, seeding the
    // tight-only reverse adjacency list with zero-cost arcs.
    ws.tight_in_head.reset();
    ws.tight_in_pool.clear();
    ws.newly_tight_tails.clear();

    #[inline(always)]
    fn push_tight_in(
        tight_in_head: &mut crate::storage::EpochArray<usize>,
        tight_in_pool: &mut Vec<(usize, usize)>,
        head_v: usize,
        tail_u: usize,
    ) {
        let prev = tight_in_head.get(head_v).copied().unwrap_or(usize::MAX);
        let idx = tight_in_pool.len();
        tight_in_pool.push((tail_u, prev));
        tight_in_head.set(head_v, idx);
    }

    for &u in &ws.cone_nodes {
        graph.for_each_forward(orientation, u, |arc_id, v| {
            if ws.cone_marks.contains(v) {
                let c = costs[arc_id];
                ws.reduced_costs.set(arc_id, c);
                ws.cone_arcs.push(arc_id);
                if c == 0.0 {
                    push_tight_in(&mut ws.tight_in_head, &mut ws.tight_in_pool, v, u);
                }
            }
        });
    }

    // Initialize mandatory flags, finite budgets, omitted-prize bound offset, and active heap.
    let mut dual_bound_sum = NonnegExactSum::new();
    let mut cone_target_count = 0usize;
    for &t in required_terminals {
        if t != root {
            ws.mandatory_marks.mark(t);
            ws.active_flags.set(t, true);
            cone_target_count += 1;
        }
    }
    for &(v, p) in positive_prizes {
        if !ws.cone_marks.contains(v) {
            dual_bound_sum.add(p);
        } else if v != root && !ws.mandatory_marks.contains(v) {
            ws.budgets.set(v, p);
            ws.active_flags.set(v, true);
            cone_target_count += 1;
        }
    }

    // Push active terminals into IndexedMinHeap keyed by initial incoming degree in V_cone.
    let push_active = |t: usize, ws: &mut DirectedWorkspace| {
        let mut in_deg = 0usize;
        graph.for_each_backward(orientation, t, |_arc, u| {
            if ws.cone_marks.contains(u) {
                in_deg += 1;
            }
        });
        ws.active_heap.insert(in_deg as f64, t);
    };
    for &t in required_terminals {
        if t != root {
            push_active(t, ws);
        }
    }
    for &(v, _) in positive_prizes {
        if v != root
            && ws.cone_marks.contains(v)
            && !ws.mandatory_marks.contains(v)
            && !ws.active_heap.contains(v)
        {
            push_active(v, ws);
        }
    }

    let mut satisfied_terminals = Vec::new();
    let mut deactivated_terminals = Vec::new();
    let mut cached_t: Option<usize> = None;
    let mut cached_has_mandatory = false;

    // Incrementally maintain forward tight reachability Fwd_{A_0}(root) inside V_cone.
    // Because tight arcs only accumulate during dual ascent, each vertex in V_cone is
    // flooded at most once, avoiding repeated O(|C(t)|) reverse walks for already-connected
    // terminals.
    ws.fwd_tight_marks.reset();
    ws.bfs_queue.clear();
    ws.fwd_tight_marks.mark(root);
    ws.bfs_queue.push(root);
    let flood_fwd_tight = |ws: &mut DirectedWorkspace| {
        while let Some(u) = ws.bfs_queue.pop() {
            graph.for_each_forward(orientation, u, |arc_id, v| {
                if !ws.fwd_tight_marks.contains(v)
                    && ws.reduced_costs.get(arc_id) == Some(&0.0)
                    && ws.fwd_tight_marks.insert(v)
                {
                    ws.bfs_queue.push(v);
                }
            });
        }
    };
    flood_fwd_tight(ws);

    // Stage 2: Prize-collecting Wong dual ascent main loop.
    //
    // Uses four dual-feasibility-preserving optimizations:
    // 1. Tight-only reverse adjacency (`tight_in`) so discovering C(t) never
    //    scans non-tight incoming arcs (preserves the exact node set C(t)).
    // 2. Incremental forward tight reachability (`fwd_tight_marks`) from `root`
    //    so satisfied terminals are detected in O(1) without reverse-BFS churn.
    // 3. Incremental C(t) and `cut_arcs` maintenance across consecutive steps
    //    on the same active terminal `t` (preserves exact C(t), δ^-(C(t)), and m_cut).
    // 4. Lazy-key deferral hysteresis (1.1x) after discarding dead heap tops:
    //    a dual-feasible scheduling heuristic that eliminates round-robin
    //    deferral thrashing among overlapping SCC cuts (note that scheduling
    //    and traversal order can alter the dual bound and extracted primal
    //    while always preserving strict weak duality).
    while let Some((stale_key, t)) = ws.active_heap.pop_min() {
        if !ws.active_flags.get(t).copied().unwrap_or(false) {
            continue;
        }

        if ws.fwd_tight_marks.contains(t) {
            ws.active_flags.set(t, false);
            satisfied_terminals.push(t);
            cached_t = None;
            continue;
        }

        let mut reached_root = false;
        let has_mandatory: bool;
        let mut m_cut = f64::INFINITY;

        if cached_t == Some(t) {
            // Incremental update: C(t) only expands from tails newly tightened in
            // the immediately preceding step on `t`.
            let old_len = ws.cut_nodes.len();
            let mut hm = cached_has_mandatory;
            for u in ws.newly_tight_tails.drain(..) {
                if ws.cut_marks.contains(u) {
                    continue;
                }
                ws.cut_marks.mark(u);
                if u == root {
                    reached_root = true;
                    break;
                }
                if ws.mandatory_marks.contains(u) {
                    hm = true;
                }
                ws.cut_nodes.push(u);
            }
            ws.newly_tight_tails.clear();

            let mut c_cursor = old_len;
            while c_cursor < ws.cut_nodes.len() && !reached_root {
                let v = ws.cut_nodes[c_cursor];
                c_cursor += 1;
                let mut e = ws.tight_in_head.get(v).copied().unwrap_or(usize::MAX);
                while e != usize::MAX {
                    let (u, next_e) = ws.tight_in_pool[e];
                    e = next_e;
                    if !ws.cut_marks.contains(u) {
                        ws.cut_marks.mark(u);
                        if u == root {
                            reached_root = true;
                            break;
                        }
                        if ws.mandatory_marks.contains(u) {
                            hm = true;
                        }
                        ws.cut_nodes.push(u);
                    }
                }
            }

            if reached_root {
                ws.active_flags.set(t, false);
                satisfied_terminals.push(t);
                cached_t = None;
                continue;
            }

            has_mandatory = hm;
            cached_has_mandatory = hm;

            // Compact surviving cut arcs in-place and scan incoming arcs of ONLY
            // the newly added nodes `ws.cut_nodes[old_len..]`.
            let mut write = 0usize;
            for read in 0..ws.cut_arcs.len() {
                let (arc_id, u, v) = ws.cut_arcs[read];
                if !ws.cut_marks.contains(u) {
                    let rc = *ws
                        .reduced_costs
                        .get(arc_id)
                        .expect("arc inside V_cone has initialized reduced cost");
                    debug_assert!(rc > 0.0);
                    ws.cut_arcs[write] = (arc_id, u, v);
                    write += 1;
                    if rc < m_cut {
                        m_cut = rc;
                    }
                }
            }
            ws.cut_arcs.truncate(write);

            for &v in &ws.cut_nodes[old_len..] {
                graph.for_each_backward(orientation, v, |arc_id, u| {
                    if ws.cone_marks.contains(u) && !ws.cut_marks.contains(u) {
                        let rc = *ws
                            .reduced_costs
                            .get(arc_id)
                            .expect("arc inside V_cone has initialized reduced cost");
                        debug_assert!(rc > 0.0);
                        ws.cut_arcs.push((arc_id, u, v));
                        if rc < m_cut {
                            m_cut = rc;
                        }
                    }
                });
            }
        } else {
            // Fresh reverse-tight BFS from `t` traversing ONLY `tight_in`.
            ws.cut_marks.reset();
            ws.cut_nodes.clear();
            ws.cut_arcs.clear();
            ws.newly_tight_tails.clear();

            ws.cut_marks.mark(t);
            ws.cut_nodes.push(t);
            let mut hm = ws.mandatory_marks.contains(t);

            let mut c_cursor = 0usize;
            while c_cursor < ws.cut_nodes.len() && !reached_root {
                let v = ws.cut_nodes[c_cursor];
                c_cursor += 1;
                let mut e = ws.tight_in_head.get(v).copied().unwrap_or(usize::MAX);
                while e != usize::MAX {
                    let (u, next_e) = ws.tight_in_pool[e];
                    e = next_e;
                    if !ws.cut_marks.contains(u) {
                        ws.cut_marks.mark(u);
                        if u == root {
                            reached_root = true;
                            break;
                        }
                        if ws.mandatory_marks.contains(u) {
                            hm = true;
                        }
                        ws.cut_nodes.push(u);
                    }
                }
            }

            if reached_root {
                ws.active_flags.set(t, false);
                satisfied_terminals.push(t);
                cached_t = None;
                continue;
            }

            has_mandatory = hm;
            cached_has_mandatory = hm;

            // Collect exact incoming cut δ^-(C(t)) after C(t) is completely discovered.
            for &v in &ws.cut_nodes {
                graph.for_each_backward(orientation, v, |arc_id, u| {
                    if ws.cone_marks.contains(u) && !ws.cut_marks.contains(u) {
                        let rc = *ws
                            .reduced_costs
                            .get(arc_id)
                            .expect("arc inside V_cone has initialized reduced cost");
                        debug_assert!(rc > 0.0);
                        ws.cut_arcs.push((arc_id, u, v));
                        if rc < m_cut {
                            m_cut = rc;
                        }
                    }
                });
            }
        }

        #[cfg(test)]
        if ws.cone_nodes.len() <= 256 {
            assert_cut_matches_full_reconstruction(
                graph,
                orientation,
                root,
                t,
                ws,
                has_mandatory,
                m_cut,
            );
        }

        debug_assert!(!ws.cut_arcs.is_empty());
        if ws.cut_arcs.is_empty() {
            ws.active_flags.set(t, false);
            cached_t = None;
            continue;
        }

        // Discard deactivated heap tops before comparing against `min_k`.
        while let Some((_, top_t)) = ws.active_heap.peek_min() {
            if ws.active_flags.get(top_t).copied().unwrap_or(false) {
                break;
            }
            ws.active_heap.pop_min();
        }

        // Lazy key refresh with 1.1x hysteresis: defer `t` only when its cut
        // grew meaningfully above both its stale key and the smallest active cut.
        let cut_size = ws.cut_arcs.len() as f64;
        if cut_size > stale_key
            && ws
                .active_heap
                .peek_min()
                .is_some_and(|(min_k, _)| cut_size > min_k * 1.1)
        {
            ws.active_heap.insert(cut_size, t);
            cached_t = None;
            continue;
        }

        // Determine ascent step Δ and update remaining budgets.
        let delta = if has_mandatory {
            // Mandatory-first rule: a mandatory terminal in C(t) supplies infinite
            // cut budget, so deduct zero from all finite vertex budgets in C(t).
            m_cut
        } else {
            // Downstream-first exact-prefix charging starting from `t` (cut_nodes[0]).
            let m_sum = NonnegExactSum::from_f64(m_cut);
            let mut acc = NonnegExactSum::new();
            let mut boundary: Option<(usize, f64)> = None;

            for (idx, &v) in ws.cut_nodes.iter().enumerate() {
                let bv = ws.budgets.get(v).copied().unwrap_or(0.0);
                if bv == 0.0 {
                    continue;
                }
                let mut next_acc = acc.clone();
                next_acc.add(bv);
                if next_acc.cmp_exact(&m_sum) != Ordering::Less {
                    let rem = acc.floor_excess_over_f64(bv, m_cut);
                    boundary = Some((idx, rem));
                    break;
                }
                acc = next_acc;
            }

            if let Some((b_idx, rem)) = boundary {
                for &v in &ws.cut_nodes[..b_idx] {
                    if ws.budgets.get(v).copied().unwrap_or(0.0) > 0.0 {
                        ws.budgets.set(v, 0.0);
                        if ws.active_flags.get(v).copied().unwrap_or(false) {
                            ws.active_flags.set(v, false);
                            deactivated_terminals.push(v);
                        }
                    }
                }
                let vb = ws.cut_nodes[b_idx];
                ws.budgets.set(vb, rem);
                if rem == 0.0 && ws.active_flags.get(vb).copied().unwrap_or(false) {
                    ws.active_flags.set(vb, false);
                    deactivated_terminals.push(vb);
                }
                m_cut
            } else {
                // Entire C(t) budget exhausted before any incoming arc becomes tight.
                let step = acc.finish_floor();
                for &v in &ws.cut_nodes {
                    if ws.budgets.get(v).copied().unwrap_or(0.0) > 0.0 {
                        ws.budgets.set(v, 0.0);
                        if ws.active_flags.get(v).copied().unwrap_or(false) {
                            ws.active_flags.set(v, false);
                            deactivated_terminals.push(v);
                        }
                    }
                }
                step
            }
        };

        // Directed-rounding-safe dual update; record newly tightened arcs in `tight_in`.
        dual_bound_sum.add(delta);
        ws.newly_tight_tails.clear();
        for i in 0..ws.cut_arcs.len() {
            let (arc_id, u, v) = ws.cut_arcs[i];
            let rc = *ws.reduced_costs.get(arc_id).unwrap();
            let new_rc = if rc == delta {
                0.0
            } else {
                sub_down_f64(rc, delta)
            };
            ws.reduced_costs.set(arc_id, new_rc);
            if new_rc == 0.0 {
                push_tight_in(&mut ws.tight_in_head, &mut ws.tight_in_pool, v, u);
                ws.newly_tight_tails.push(u);
                if ws.fwd_tight_marks.contains(u) && ws.fwd_tight_marks.insert(v) {
                    ws.bfs_queue.push(v);
                }
            }
        }
        flood_fwd_tight(ws);

        if ws.active_flags.get(t).copied().unwrap_or(false) {
            ws.active_heap.insert(cut_size, t);
            cached_t = Some(t);
        } else {
            cached_t = None;
        }
    }

    Ok(DualAscentRun {
        dual_bound: dual_bound_sum.finish_floor(),
        cone_target_count,
        satisfied_terminals,
        deactivated_terminals,
    })
}

/// Test-only invariant guard: independently reconstructs the exact reverse-tight
/// component `C(t)`, `has_mandatory`, incoming cut `δ^-(C(t))`, and `m_cut`
/// directly from `graph.for_each_backward` + `ws.reduced_costs`, verifying
/// exact set parity against both `tight_in` and incremental cut maintenance.
#[cfg(test)]
fn assert_cut_matches_full_reconstruction(
    graph: &DiGraph,
    orientation: Orientation,
    root: usize,
    t: usize,
    ws: &DirectedWorkspace,
    has_mandatory: bool,
    m_cut: f64,
) {
    let mut ref_marks = vec![false; graph.num_nodes()];
    let mut ref_nodes = vec![t];
    ref_marks[t] = true;
    let mut ref_mandatory = ws.mandatory_marks.contains(t);
    let mut cursor = 0usize;
    while cursor < ref_nodes.len() {
        let v = ref_nodes[cursor];
        cursor += 1;
        graph.for_each_backward(orientation, v, |arc_id, u| {
            if !ws.cone_marks.contains(u) || ref_marks[u] {
                return;
            }
            let rc = *ws.reduced_costs.get(arc_id).unwrap();
            if rc == 0.0 {
                assert_ne!(u, root, "incremental/tight_in cut missed root reachability");
                ref_marks[u] = true;
                if ws.mandatory_marks.contains(u) {
                    ref_mandatory = true;
                }
                ref_nodes.push(u);
            }
        });
    }

    let mut actual_nodes = ws.cut_nodes.clone();
    actual_nodes.sort_unstable();
    let mut expected_nodes = ref_nodes.clone();
    expected_nodes.sort_unstable();
    assert_eq!(actual_nodes, expected_nodes, "C(t) node set mismatch");
    assert_eq!(has_mandatory, ref_mandatory, "has_mandatory mismatch");

    let mut expected_arcs = Vec::new();
    let mut expected_m_cut = f64::INFINITY;
    for &v in &ref_nodes {
        graph.for_each_backward(orientation, v, |arc_id, u| {
            if ws.cone_marks.contains(u) && !ref_marks[u] {
                let rc = *ws.reduced_costs.get(arc_id).unwrap();
                assert!(rc > 0.0);
                expected_arcs.push((arc_id, u, v));
                if rc < expected_m_cut {
                    expected_m_cut = rc;
                }
            }
        });
    }
    expected_arcs.sort_unstable();

    let mut actual_arcs = ws.cut_arcs.clone();
    actual_arcs.sort_unstable();
    assert_eq!(actual_arcs, expected_arcs, "δ^-(C(t)) cut arc set mismatch");
    assert_eq!(m_cut.to_bits(), expected_m_cut.to_bits(), "m_cut mismatch");

    // Verify incremental forward tight reachability from `root` matches exact BFS.
    let mut ref_fwd = vec![false; graph.num_nodes()];
    let mut fq = vec![root];
    ref_fwd[root] = true;
    let mut f_cur = 0usize;
    while f_cur < fq.len() {
        let u = fq[f_cur];
        f_cur += 1;
        graph.for_each_forward(orientation, u, |arc_id, v| {
            if !ref_fwd[v] && ws.reduced_costs.get(arc_id) == Some(&0.0) {
                ref_fwd[v] = true;
                fq.push(v);
            }
        });
    }
    for &u in &ws.cone_nodes {
        assert_eq!(
            ws.fwd_tight_marks.contains(u),
            ref_fwd[u],
            "fwd_tight_marks mismatch at vertex {u}"
        );
    }
}
