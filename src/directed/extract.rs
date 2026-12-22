use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
    fmt,
    sync::Arc,
};

use super::{Arborescence, DirectedProblem, DirectedWorkspace, DualAscentResult, RootSpec};
use crate::{
    DiGraph, Orientation,
    collections::NONE,
    forest::{ExactPayoff, NonnegExactSum},
};

/// Primal arborescence extraction strategy from dual-ascent reduced costs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Extractor {
    /// Default: reverse-satisfaction / reverse-deactivation backward
    /// shortest-path heuristic inside the tight useful subgraph
    /// `(V_useful, A_0)` using original arc costs, with a work-budget fallback
    /// to forward multi-source Dijkstra.
    #[default]
    ReverseSph,
    /// Exact Chu–Liu–Edmonds minimum-cost spanning arborescence on the tight
    /// useful subgraph `(V_useful, A_0)` using original arc costs.
    Edmonds,
    /// Single forward Dijkstra from `root` minimizing lexicographic
    /// `(reduced_cost, original_cost)`.
    ShortestPath,
    /// Portfolio mode: evaluates both [`Extractor::ReverseSph`] and
    /// [`Extractor::Edmonds`] against the same dual-ascent result and retains
    /// the strictly lower-objective arborescence (breaking ties in favor of
    /// [`Extractor::ReverseSph`]). When invoked through the full solver
    /// pipeline on fixed-root problems, skips [`Extractor::Edmonds`]
    /// automatically if [`Extractor::ReverseSph`] already matches the certified
    /// dual lower bound.
    Best,
}

/// Error returned by [`extract_arborescence`].
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum ExtractError {
    /// `dual` and `problem` reference different [`DiGraph`] instances.
    GraphMismatch,
    /// `dual` and `problem` have different [`Orientation`] values.
    OrientationMismatch {
        /// Orientation requested by `problem`.
        expected: Orientation,
        /// Orientation of `dual`.
        actual: Orientation,
    },
    /// `problem` is not a fixed-root problem ([`RootSpec::Fixed`]).
    UnrootedNotSupported,
    /// `dual.root()` differed from `problem`'s fixed root.
    RootMismatch {
        /// Fixed root requested by `problem`.
        expected: usize,
        /// Root stored in `dual`.
        actual: usize,
    },
    /// A required terminal is unreachable via finite-reduced-cost arcs from `root`.
    Infeasible {
        /// Fixed root vertex ID.
        root: usize,
        /// An unreachable required terminal.
        unreachable_terminal: usize,
    },
    /// Graph vertex count exceeded the `u32`-indexed internal heap limit.
    CapacityExceeded {
        /// Requested vertex count.
        requested: usize,
        /// Maximum supported vertex count.
        limit: usize,
    },
}

impl fmt::Display for ExtractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GraphMismatch => {
                write!(
                    f,
                    "dual ascent result does not belong to the problem digraph"
                )
            }
            Self::OrientationMismatch { expected, actual } => {
                write!(f, "expected dual orientation {expected:?}, got {actual:?}")
            }
            Self::UnrootedNotSupported => {
                write!(
                    f,
                    "extract_arborescence requires a fixed root (RootSpec::Fixed)"
                )
            }
            Self::RootMismatch { expected, actual } => {
                write!(f, "expected fixed root {expected}, got dual root {actual}")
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
                    "graph vertex count {requested} exceeds supported extraction capacity {limit}"
                )
            }
        }
    }
}

impl std::error::Error for ExtractError {}

/// Extracts a feasible candidate [`Arborescence`] from `dual` for a fixed-root
/// [`DirectedProblem`] using the chosen [`Extractor`].
pub fn extract_arborescence(
    dual: &DualAscentResult,
    problem: &DirectedProblem,
    extractor: Extractor,
) -> Result<Arborescence, ExtractError> {
    if !Arc::ptr_eq(dual.graph_arc(), problem.graph_arc()) {
        return Err(ExtractError::GraphMismatch);
    }
    if dual.orientation() != problem.orientation() {
        return Err(ExtractError::OrientationMismatch {
            expected: problem.orientation(),
            actual: dual.orientation(),
        });
    }
    let RootSpec::Fixed(root) = *problem.root() else {
        return Err(ExtractError::UnrootedNotSupported);
    };
    if dual.root() != root {
        return Err(ExtractError::RootMismatch {
            expected: root,
            actual: dual.root(),
        });
    }

    let graph = problem.graph();
    let mut ws = DirectedWorkspace::try_new(graph.num_nodes(), graph.num_edges())
        .map_err(|(requested, limit)| ExtractError::CapacityExceeded { requested, limit })?;

    let prizes = problem.prizes();
    let reduced_costs = dual.reduced_costs();
    extract_arborescence_in_workspace(
        problem.graph_arc(),
        graph.edge_costs(),
        root,
        problem.orientation(),
        |v| prizes[v],
        problem.required_terminals(),
        |arc_id| reduced_costs[arc_id],
        dual.satisfied_terminals(),
        dual.deactivated_terminals(),
        extractor,
        &mut ws,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_arborescence_in_workspace<P, R>(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    orientation: Orientation,
    mut prize_of: P,
    required_terminals: &[usize],
    mut reduced_cost: R,
    satisfied_terminals: &[usize],
    deactivated_terminals: &[usize],
    extractor: Extractor,
    ws: &mut DirectedWorkspace,
) -> Result<Arborescence, ExtractError>
where
    P: FnMut(usize) -> f64,
    R: FnMut(usize) -> f64,
{
    if extractor == Extractor::ShortestPath {
        return extract_shortest_path(
            graph_arc,
            costs,
            root,
            orientation,
            required_terminals,
            &mut reduced_cost,
            ws,
        );
    }

    let graph = graph_arc.as_ref();

    // Step 1: Forward tight reachability Fwd_{A_0}(root).
    ws.fwd_tight_marks.reset();
    ws.bfs_queue.clear();
    ws.fwd_tight_marks.mark(root);
    ws.bfs_queue.push(root);
    let mut cursor = 0usize;
    while cursor < ws.bfs_queue.len() {
        let u = ws.bfs_queue[cursor];
        cursor += 1;
        graph.for_each_forward(orientation, u, |arc_id, v| {
            if reduced_cost(arc_id) == 0.0 && ws.fwd_tight_marks.insert(v) {
                ws.bfs_queue.push(v);
            }
        });
    }

    // If custom weights did not make all mandatory terminals tight-reachable, fall back to ShortestPath.
    for &t in required_terminals {
        if !ws.fwd_tight_marks.contains(t) {
            return extract_shortest_path(
                graph_arc,
                costs,
                root,
                orientation,
                required_terminals,
                &mut reduced_cost,
                ws,
            );
        }
    }

    // Step 2: Collect K_tight = (K ∩ Fwd_{A_0}(root)) \ {root}.
    ws.mandatory_marks.reset();
    for &t in required_terminals {
        ws.mandatory_marks.mark(t);
    }
    let mut k_tight = Vec::new();
    for &v in &ws.bfs_queue {
        if v != root && (ws.mandatory_marks.contains(v) || prize_of(v) > 0.0) {
            k_tight.push(v);
        }
    }

    if k_tight.is_empty() {
        return Ok(Arborescence::new_unchecked(
            Arc::clone(graph_arc),
            root,
            orientation,
            vec![root],
            Vec::new(),
        ));
    }

    // Step 3: Backward tight reachability from K_tight restricted to Fwd_{A_0}(root),
    // forming V_useful = {root} ∪ (Fwd_{A_0}(root) ∩ Bwd_{A_0}(K_tight)).
    ws.useful_marks.reset();
    ws.bfs_queue.clear();
    for &t in &k_tight {
        if ws.useful_marks.insert(t) {
            ws.bfs_queue.push(t);
        }
    }
    let mut b_cursor = 0usize;
    while b_cursor < ws.bfs_queue.len() {
        let v = ws.bfs_queue[b_cursor];
        b_cursor += 1;
        graph.for_each_backward(orientation, v, |arc_id, u| {
            if ws.fwd_tight_marks.contains(u)
                && reduced_cost(arc_id) == 0.0
                && ws.useful_marks.insert(u)
            {
                ws.bfs_queue.push(u);
            }
        });
    }
    if ws.useful_marks.insert(root) {
        ws.bfs_queue.push(root);
    }

    match extractor {
        Extractor::ReverseSph => extract_reverse_sph(
            graph_arc,
            costs,
            root,
            orientation,
            &k_tight,
            satisfied_terminals,
            deactivated_terminals,
            &mut reduced_cost,
            ws,
        ),
        Extractor::Edmonds => {
            extract_edmonds(graph_arc, costs, root, orientation, &mut reduced_cost, ws)
        }
        Extractor::Best => {
            let cand_rev = extract_reverse_sph(
                graph_arc,
                costs,
                root,
                orientation,
                &k_tight,
                satisfied_terminals,
                deactivated_terminals,
                &mut reduced_cost,
                ws,
            )?;
            let cand_edm =
                extract_edmonds(graph_arc, costs, root, orientation, &mut reduced_cost, ws)?;
            let mut sum_rev = NonnegExactSum::new();
            for &a in cand_rev.edge_indices() {
                sum_rev.add(costs[a]);
            }
            let mut sum_edm = NonnegExactSum::new();
            for &a in cand_edm.edge_indices() {
                sum_edm.add(costs[a]);
            }
            if sum_edm.cmp_exact(&sum_rev) == Ordering::Less {
                Ok(cand_edm)
            } else {
                Ok(cand_rev)
            }
        }
        Extractor::ShortestPath => unreachable!("handled above"),
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_reverse_sph<R: FnMut(usize) -> f64>(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    orientation: Orientation,
    k_tight: &[usize],
    satisfied_terminals: &[usize],
    deactivated_terminals: &[usize],
    reduced_cost: &mut R,
    ws: &mut DirectedWorkspace,
) -> Result<Arborescence, ExtractError> {
    let graph = graph_arc.as_ref();

    // Count tight arcs inside V_useful for the work-budget safeguard.
    let mut useful_arc_count = 0usize;
    for &u in &ws.bfs_queue {
        graph.for_each_forward(orientation, u, |arc_id, v| {
            if ws.useful_marks.contains(v) && reduced_cost(arc_id) == 0.0 {
                useful_arc_count += 1;
            }
        });
    }

    // Build target connection order:
    // 1. satisfied_terminals in reverse satisfaction order,
    // 2. deactivated_terminals in reverse deactivation order (recovers shared-stem siblings),
    // 3. any remaining K_tight vertices in ascending vertex-ID order.
    ws.target_marks.reset();
    let mut ordered_targets = Vec::with_capacity(k_tight.len());
    for &t in satisfied_terminals.iter().rev() {
        if t != root && ws.useful_marks.contains(t) && ws.target_marks.insert(t) {
            ordered_targets.push(t);
        }
    }
    for &t in deactivated_terminals.iter().rev() {
        if t != root && ws.useful_marks.contains(t) && ws.target_marks.insert(t) {
            ordered_targets.push(t);
        }
    }
    let mut remaining: Vec<usize> = k_tight
        .iter()
        .copied()
        .filter(|&t| ws.target_marks.insert(t))
        .collect();
    remaining.sort_unstable();
    ordered_targets.extend(remaining);

    ws.tree_marks.reset();
    ws.tree_parent.reset();
    ws.tree_marks.mark(root);
    let mut tree_nodes = vec![root];

    let work_budget = 8usize.saturating_mul(useful_arc_count).max(1024);
    let mut relaxed_arcs = 0usize;
    let mut budget_exceeded = false;

    for &target in &ordered_targets {
        if ws.tree_marks.contains(target) {
            continue;
        }
        if relaxed_arcs > work_budget {
            budget_exceeded = true;
            break;
        }

        // Localized backward Dijkstra from `target` inside (V_useful, A_0) on original costs,
        // stopping immediately upon settling any vertex already in the tree.
        ws.local_dist.reset();
        ws.local_settled.reset();
        ws.local_next.reset();
        ws.local_heap.clear();

        ws.local_dist.set(target, 0.0);
        ws.local_heap.insert(0.0, target);

        let mut hit_tree_node: Option<usize> = None;
        while let Some((d_v, v)) = ws.local_heap.pop_min() {
            ws.local_settled.mark(v);
            if ws.tree_marks.contains(v) {
                hit_tree_node = Some(v);
                break;
            }
            graph.for_each_backward(orientation, v, |arc_id, u| {
                if !ws.useful_marks.contains(u)
                    || ws.local_settled.contains(u)
                    || reduced_cost(arc_id) != 0.0
                {
                    return;
                }
                relaxed_arcs += 1;
                let cand = d_v + costs[arc_id];
                match ws.local_dist.get(u).copied() {
                    None => {
                        ws.local_dist.set(u, cand);
                        ws.local_next.set(u, (v, arc_id));
                        ws.local_heap.insert(cand, u);
                    }
                    Some(cur) => match cand.total_cmp(&cur) {
                        Ordering::Less => {
                            ws.local_dist.set(u, cand);
                            ws.local_next.set(u, (v, arc_id));
                            ws.local_heap.push_or_decrease_key(cand, u);
                        }
                        Ordering::Equal => {
                            let prev_arc = ws.local_next.get(u).unwrap().1;
                            if arc_id < prev_arc {
                                ws.local_next.set(u, (v, arc_id));
                            }
                        }
                        Ordering::Greater => {}
                    },
                }
            });
        }

        let mut cur = hit_tree_node.expect("target in V_useful must be reachable from tree in A_0");
        while cur != target {
            let (nxt, arc_id) = *ws.local_next.get(cur).unwrap();
            debug_assert!(!ws.tree_marks.contains(nxt));
            ws.tree_parent.set(nxt, (cur, arc_id));
            ws.tree_marks.mark(nxt);
            tree_nodes.push(nxt);
            cur = nxt;
        }
    }

    // Work-budget fallback: connect all remaining targets with one forward multi-source
    // Dijkstra from V_H inside (V_useful, A_0).
    if budget_exceeded {
        ws.local_dist.reset();
        ws.local_settled.reset();
        ws.local_next.reset();
        ws.local_heap.clear();

        for &u in &tree_nodes {
            ws.local_dist.set(u, 0.0);
            ws.local_heap.insert(0.0, u);
        }
        while let Some((d_u, u)) = ws.local_heap.pop_min() {
            ws.local_settled.mark(u);
            graph.for_each_forward(orientation, u, |arc_id, v| {
                if ws.tree_marks.contains(v)
                    || !ws.useful_marks.contains(v)
                    || ws.local_settled.contains(v)
                    || reduced_cost(arc_id) != 0.0
                {
                    return;
                }
                let cand = d_u + costs[arc_id];
                match ws.local_dist.get(v).copied() {
                    None => {
                        ws.local_dist.set(v, cand);
                        ws.local_next.set(v, (u, arc_id));
                        ws.local_heap.insert(cand, v);
                    }
                    Some(cur) => match cand.total_cmp(&cur) {
                        Ordering::Less => {
                            ws.local_dist.set(v, cand);
                            ws.local_next.set(v, (u, arc_id));
                            ws.local_heap.push_or_decrease_key(cand, v);
                        }
                        Ordering::Equal => {
                            let prev_arc = ws.local_next.get(v).unwrap().1;
                            if arc_id < prev_arc {
                                ws.local_next.set(v, (u, arc_id));
                            }
                        }
                        Ordering::Greater => {}
                    },
                }
            });
        }

        let mut chain = Vec::new();
        for &target in &ordered_targets {
            if ws.tree_marks.contains(target) {
                continue;
            }
            chain.clear();
            let mut cur = target;
            while !ws.tree_marks.contains(cur) {
                let (p, arc_id) = *ws.local_next.get(cur).unwrap();
                chain.push((cur, p, arc_id));
                cur = p;
            }
            for &(node, p, arc_id) in chain.iter().rev() {
                ws.tree_parent.set(node, (p, arc_id));
                ws.tree_marks.mark(node);
                tree_nodes.push(node);
            }
        }
    }

    tree_nodes.sort_unstable();
    let mut edge_indices = Vec::with_capacity(tree_nodes.len().saturating_sub(1));
    for &node in &tree_nodes {
        if node != root {
            let (_, arc_id) = *ws.tree_parent.get(node).unwrap();
            edge_indices.push(arc_id);
        }
    }

    Ok(Arborescence::new_unchecked(
        Arc::clone(graph_arc),
        root,
        orientation,
        tree_nodes,
        edge_indices,
    ))
}

#[derive(Clone, Copy, Debug)]
struct EdmondsEdge {
    u: usize,
    v: usize,
    weight: f64,
    orig_arc: usize,
}

fn dedup_parallel_edmonds_edges(edges: &mut Vec<EdmondsEdge>) {
    edges.sort_unstable_by(|a, b| {
        a.u.cmp(&b.u)
            .then_with(|| a.v.cmp(&b.v))
            .then_with(|| a.weight.total_cmp(&b.weight))
            .then_with(|| a.orig_arc.cmp(&b.orig_arc))
    });
    edges.dedup_by(|b, a| a.u == b.u && a.v == b.v);
}

struct SkewNode {
    u: usize,
    v: usize,
    orig_arc: usize,
    weight: ExactPayoff,
    lazy: ExactPayoff,
    left: usize,
    right: usize,
}

#[inline]
fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

#[inline]
fn skew_apply_sub(nodes: &mut [SkewNode], idx: usize, delta: &ExactPayoff) {
    if idx == NONE || delta.is_zero() {
        return;
    }
    nodes[idx].weight.sub_assign_saturating(delta);
    if nodes[idx].left != NONE || nodes[idx].right != NONE {
        // Every external edge has original finite weight `<= f64::MAX` and exact
        // reduced weight `>= 0`, so its cumulative subtraction never exceeds `f64::MAX`.
        // Overflow here proves every descendant in this subtree is an obsolete internal arc.
        if nodes[idx].lazy.add_assign(delta.clone()).is_err() {
            nodes[idx].left = NONE;
            nodes[idx].right = NONE;
            nodes[idx].lazy = ExactPayoff::One(0.0);
        }
    }
}

#[inline]
fn skew_push_down(nodes: &mut [SkewNode], idx: usize) {
    if !nodes[idx].lazy.is_zero() {
        let delta = std::mem::replace(&mut nodes[idx].lazy, ExactPayoff::One(0.0));
        let left = nodes[idx].left;
        let right = nodes[idx].right;
        skew_apply_sub(nodes, left, &delta);
        skew_apply_sub(nodes, right, &delta);
    }
}

/// Iterative lazy-offset skew-heap meld (zero recursion, exact weight ordering).
fn skew_meld(nodes: &mut [SkewNode], mut a: usize, mut b: usize) -> usize {
    if a == NONE {
        return b;
    }
    if b == NONE {
        return a;
    }
    let mut root = NONE;
    let mut tail = NONE;
    while a != NONE && b != NONE {
        let b_smaller = match nodes[b].weight.cmp_exact(&nodes[a].weight) {
            Ordering::Less => true,
            Ordering::Equal => nodes[b].orig_arc < nodes[a].orig_arc,
            Ordering::Greater => false,
        };
        if b_smaller {
            std::mem::swap(&mut a, &mut b);
        }
        skew_push_down(nodes, a);
        let next_a = nodes[a].right;
        nodes[a].right = nodes[a].left;
        nodes[a].left = NONE;
        if tail == NONE {
            root = a;
        } else {
            nodes[tail].left = a;
        }
        tail = a;
        a = next_a;
    }
    nodes[tail].left = if a != NONE { a } else { b };
    root
}

#[inline]
fn skew_pop(nodes: &mut [SkewNode], root: usize) -> (usize, usize) {
    skew_push_down(nodes, root);
    let left = nodes[root].left;
    let right = nodes[root].right;
    nodes[root].left = NONE;
    nodes[root].right = NONE;
    let new_root = skew_meld(nodes, left, right);
    (root, new_root)
}

/// Iterative $O(m \log n)$ Chu–Liu–Edmonds / Tarjan–Camerini–Fratta–Maffioli
/// minimum-cost spanning arborescence solver with exact Shewchuk contraction
/// arithmetic (`ExactPayoff`), $O(m + n)$ memory, and zero recursion.
fn edmonds_solve(num_nodes: usize, root: usize, edges: &[EdmondsEdge]) -> Vec<usize> {
    if num_nodes <= 1 {
        return Vec::new();
    }

    let max_comps = 2 * num_nodes;
    let mut nodes: Vec<SkewNode> = edges
        .iter()
        .map(|e| SkewNode {
            u: e.u,
            v: e.v,
            orig_arc: e.orig_arc,
            weight: ExactPayoff::from_nonneg_f64(e.weight),
            lazy: ExactPayoff::One(0.0),
            left: NONE,
            right: NONE,
        })
        .collect();

    let mut heap = vec![NONE; max_comps];
    for idx in 0..nodes.len() {
        let v = nodes[idx].v;
        if v != root {
            heap[v] = skew_meld(&mut nodes, heap[v], idx);
        }
    }

    let mut dsu_parent: Vec<usize> = (0..max_comps).collect();
    let mut seen = vec![0u8; max_comps];
    seen[root] = 2;
    let mut in_edge = vec![NONE; max_comps];
    let mut parent_comp = vec![NONE; max_comps];
    let mut child_head = vec![NONE; max_comps];
    let mut child_next = vec![NONE; max_comps];
    let mut path = Vec::new();
    let mut path_pos = vec![NONE; max_comps];
    let mut next_cid = num_nodes;

    // Phase 1: Iterative cycle contraction with lazy exact-weight skew heaps.
    for start in 0..num_nodes {
        let mut u = dsu_find(&mut dsu_parent, start);
        if seen[u] == 2 {
            continue;
        }
        path.clear();
        loop {
            seen[u] = 1;
            path_pos[u] = path.len();
            path.push(u);

            let mut h = heap[u];
            let popped = loop {
                debug_assert!(
                    h != NONE,
                    "V_useful component must have an external incoming tight arc"
                );
                let (e_idx, new_h) = skew_pop(&mut nodes, h);
                h = new_h;
                let src_comp = dsu_find(&mut dsu_parent, nodes[e_idx].u);
                if src_comp != u {
                    break e_idx;
                }
            };
            heap[u] = h;
            in_edge[u] = popped;

            let prev = dsu_find(&mut dsu_parent, nodes[popped].u);
            if seen[prev] == 2 {
                for &c in &path {
                    seen[c] = 2;
                    path_pos[c] = NONE;
                }
                break;
            }
            if seen[prev] == 0 {
                u = prev;
                continue;
            }

            // Directed cycle detected: contract `path[cyc_start..]` into super-node `cid`.
            let cyc_start = path_pos[prev];
            let cid = next_cid;
            next_cid += 1;
            let mut merged_heap = NONE;
            for &c in &path[cyc_start..] {
                path_pos[c] = NONE;
                seen[c] = 2;
                let w_c = nodes[in_edge[c]].weight.clone();
                skew_apply_sub(&mut nodes, heap[c], &w_c);
                merged_heap = skew_meld(&mut nodes, merged_heap, heap[c]);
                heap[c] = NONE;
                dsu_parent[c] = cid;
                parent_comp[c] = cid;
                child_next[c] = child_head[cid];
                child_head[cid] = c;
            }
            path.truncate(cyc_start);
            heap[cid] = merged_heap;
            u = cid;
        }
    }

    // Phase 2: O(n) iterative top-down contraction-tree expansion.
    let mut final_in = vec![NONE; num_nodes];
    let mut queue = Vec::with_capacity(next_cid);
    for c in 0..next_cid {
        if c != root && parent_comp[c] == NONE {
            debug_assert_ne!(in_edge[c], NONE);
            queue.push((c, in_edge[c]));
        }
    }
    let mut q_idx = 0usize;
    while q_idx < queue.len() {
        let (target_comp, edge_idx) = queue[q_idx];
        q_idx += 1;
        let entry_leaf = nodes[edge_idx].v;
        debug_assert!(entry_leaf < num_nodes && entry_leaf != root);
        debug_assert_eq!(final_in[entry_leaf], NONE);
        final_in[entry_leaf] = edge_idx;

        let mut cur = entry_leaf;
        while cur != target_comp {
            let p = parent_comp[cur];
            debug_assert_ne!(p, NONE);
            let mut ch = child_head[p];
            while ch != NONE {
                if ch != cur {
                    queue.push((ch, in_edge[ch]));
                }
                ch = child_next[ch];
            }
            cur = p;
        }
    }

    (0..num_nodes)
        .filter(|&v| v != root)
        .map(|v| {
            debug_assert_ne!(final_in[v], NONE);
            final_in[v]
        })
        .collect()
}

fn extract_edmonds<R: FnMut(usize) -> f64>(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    orientation: Orientation,
    reduced_cost: &mut R,
    ws: &mut DirectedWorkspace,
) -> Result<Arborescence, ExtractError> {
    let graph = graph_arc.as_ref();

    let mut useful_nodes = ws.bfs_queue.clone();
    useful_nodes.sort_unstable();
    let k = useful_nodes.len();
    let local_root = useful_nodes
        .binary_search(&root)
        .expect("root is always in V_useful");

    ws.node_to_local.reset();
    for (local_i, &global_v) in useful_nodes.iter().enumerate() {
        ws.node_to_local.set(global_v, local_i);
    }

    let mut edges = Vec::new();
    for (u_local, &u_global) in useful_nodes.iter().enumerate() {
        graph.for_each_forward(orientation, u_global, |arc_id, v_global| {
            if reduced_cost(arc_id) == 0.0 && ws.useful_marks.contains(v_global) {
                let v_local = *ws.node_to_local.get(v_global).unwrap();
                if v_local != local_root && u_local != v_local {
                    edges.push(EdmondsEdge {
                        u: u_local,
                        v: v_local,
                        weight: costs[arc_id],
                        orig_arc: arc_id,
                    });
                }
            }
        });
    }
    dedup_parallel_edmonds_edges(&mut edges);

    let chosen_indices = edmonds_solve(k, local_root, &edges);
    let edge_indices: Vec<usize> = chosen_indices
        .into_iter()
        .map(|idx| edges[idx].orig_arc)
        .collect();

    Ok(Arborescence::new_unchecked(
        Arc::clone(graph_arc),
        root,
        orientation,
        useful_nodes,
        edge_indices,
    ))
}

#[derive(Clone, Copy, Debug)]
struct OrderedF64(f64);

impl PartialEq for OrderedF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

fn extract_shortest_path<R: FnMut(usize) -> f64>(
    graph_arc: &Arc<DiGraph>,
    costs: &[f64],
    root: usize,
    orientation: Orientation,
    required_terminals: &[usize],
    reduced_cost: &mut R,
    ws: &mut DirectedWorkspace,
) -> Result<Arborescence, ExtractError> {
    let graph = graph_arc.as_ref();

    ws.sp_dist.reset();
    ws.local_settled.reset();
    ws.tree_parent.reset();
    let mut heap: BinaryHeap<Reverse<(OrderedF64, OrderedF64, usize)>> = BinaryHeap::new();

    ws.sp_dist.set(root, (0.0, 0.0));
    heap.push(Reverse((OrderedF64(0.0), OrderedF64(0.0), root)));

    let mut reached_nodes = Vec::new();
    while let Some(Reverse((rc_u, orig_u, u))) = heap.pop() {
        if ws.local_settled.contains(u) {
            continue;
        }
        ws.local_settled.mark(u);
        reached_nodes.push(u);

        graph.for_each_forward(orientation, u, |arc_id, v| {
            if ws.local_settled.contains(v) {
                return;
            }
            let rc = reduced_cost(arc_id);
            if !rc.is_finite() {
                return;
            }
            let cand = (
                OrderedF64(rc_u.0 + rc),
                OrderedF64(orig_u.0 + costs[arc_id]),
            );
            let replace = match ws.sp_dist.get(v).copied() {
                None => true,
                Some((cur_rc, cur_orig)) => {
                    let cur = (OrderedF64(cur_rc), OrderedF64(cur_orig));
                    match cand.cmp(&cur) {
                        Ordering::Less => true,
                        Ordering::Equal => {
                            ws.tree_parent.get(v).is_none_or(|&(_, prev)| arc_id < prev)
                        }
                        Ordering::Greater => false,
                    }
                }
            };
            if replace {
                ws.sp_dist.set(v, (cand.0.0, cand.1.0));
                ws.tree_parent.set(v, (u, arc_id));
                heap.push(Reverse((cand.0, cand.1, v)));
            }
        });
    }

    for &t in required_terminals {
        if !ws.local_settled.contains(t) {
            return Err(ExtractError::Infeasible {
                root,
                unreachable_terminal: t,
            });
        }
    }

    reached_nodes.sort_unstable();
    let mut edge_indices = Vec::with_capacity(reached_nodes.len().saturating_sub(1));
    for &node in &reached_nodes {
        if node != root {
            edge_indices.push(
                ws.tree_parent
                    .get(node)
                    .expect("settled non-root node has parent arc")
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
