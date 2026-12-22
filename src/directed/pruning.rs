use std::{cmp::Ordering, fmt, sync::Arc};

use super::{Arborescence, DirectedProblem, RootSpec};
use crate::{
    Orientation,
    forest::{ExactPayoff, NonnegExactSum},
};

/// Finds the exact optimal feasible sub-arborescence of `candidate` for `problem`.
///
/// Runs in $O(|V_H|)$ time using exact Shewchuk expansion arithmetic
/// (`ExactPayoff` and `NonnegExactSum`) so decisions are immune to
/// floating-point cancellation across arbitrary prize/cost scales:
///
/// - For [`RootSpec::Fixed`], keeps `candidate.root()` fixed, retains all
///   mandatory terminals and their ancestor paths, and retains every non-pinned
///   branch whose exact net gain is strictly positive.
/// - For [`RootSpec::Candidates`] and [`RootSpec::Any`], performs exact
///   **root-sliding**:
///   - When `required_terminals` is empty, chooses the allowed vertex
///     $v \in V_H \cap R$ maximizing optimal subtree net payoff (tie-breaking by
///     smallest vertex ID).
///   - When `required_terminals` is non-empty, slides the root along allowed
///     vertices on the unique spine `candidate.root() -> ... -> LCA_H(T)`,
///     comparing raw nonnegative saved arc costs against raw nonnegative lost
///     prizes via `NonnegExactSum::cmp_exact`.
pub fn directed_strong_prune(
    candidate: &Arborescence,
    problem: &DirectedProblem,
) -> Result<Arborescence, DirectedPruneError> {
    if !Arc::ptr_eq(candidate.graph_arc(), problem.graph_arc()) {
        return Err(DirectedPruneError::GraphMismatch);
    }
    if candidate.orientation() != problem.orientation() {
        return Err(DirectedPruneError::OrientationMismatch {
            expected: problem.orientation(),
            actual: candidate.orientation(),
        });
    }
    if let RootSpec::Fixed(expected) = *problem.root() {
        if candidate.root() != expected {
            return Err(DirectedPruneError::RootMismatch {
                expected,
                actual: candidate.root(),
            });
        }
    }

    let nodes = candidate.node_indices();
    let edges = candidate.edge_indices();
    let k = nodes.len();
    let root_local = nodes
        .binary_search(&candidate.root())
        .expect("validated Arborescence always contains its root");

    // Verify all mandatory terminals are present and mark their local indices.
    let mut is_required = vec![false; k];
    let mut sel_cursor = 0usize;
    for &terminal in problem.required_terminals() {
        while sel_cursor < k && nodes[sel_cursor] < terminal {
            sel_cursor += 1;
        }
        if sel_cursor == k || nodes[sel_cursor] != terminal {
            return Err(DirectedPruneError::MissingRequiredTerminal(terminal));
        }
        is_required[sel_cursor] = true;
    }

    let prizes = problem.prizes();
    directed_strong_prune_validated(
        candidate,
        candidate.graph().edge_costs(),
        root_local,
        &is_required,
        problem.root(),
        |node| prizes[node],
        edges,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn directed_strong_prune_validated<F>(
    candidate: &Arborescence,
    costs: &[f64],
    root_local: usize,
    is_required: &[bool],
    root_spec: &RootSpec,
    mut prize_of: F,
    edges: &[usize],
) -> Result<Arborescence, DirectedPruneError>
where
    F: FnMut(usize) -> f64,
{
    let nodes = candidate.node_indices();
    let k = nodes.len();
    let graph = candidate.graph();
    let orientation = candidate.orientation();

    // Build parent links and local child CSR in O(k).
    let mut parent_of: Vec<Option<(usize, usize)>> = vec![None; k];
    let mut child_counts = vec![0usize; k];
    for (local_edge, &arc_id) in edges.iter().enumerate() {
        let [u, v] = graph.edge_endpoints(arc_id);
        let local_u = nodes
            .binary_search(&u)
            .expect("validated Arborescence endpoint in node_indices");
        let local_v = nodes
            .binary_search(&v)
            .expect("validated Arborescence endpoint in node_indices");
        let (parent, child) = match orientation {
            Orientation::Out => (local_u, local_v),
            Orientation::In => (local_v, local_u),
        };
        parent_of[child] = Some((parent, local_edge));
        child_counts[parent] += 1;
    }

    let mut child_offsets = vec![0usize; k + 1];
    for i in 0..k {
        child_offsets[i + 1] = child_offsets[i] + child_counts[i];
    }
    let mut children = vec![0usize; edges.len()];
    let mut next_child = child_offsets[..k].to_vec();
    for (child, parent_opt) in parent_of.iter().enumerate() {
        if let Some((parent, _)) = *parent_opt {
            children[next_child[parent]] = child;
            next_child[parent] += 1;
        }
    }

    // BFS from root_local gives topological order (reverse is postorder).
    let mut order = Vec::with_capacity(k);
    order.push(root_local);
    let mut cursor = 0usize;
    while cursor < order.len() {
        let u = order[cursor];
        cursor += 1;
        for &c in &children[child_offsets[u]..child_offsets[u + 1]] {
            order.push(c);
        }
    }
    debug_assert_eq!(order.len(), k);

    // Pin mandatory terminals and their ancestors up to root_local.
    let mut pinned = is_required.to_vec();
    let has_required = is_required.iter().any(|&r| r);
    if has_required {
        for &v in order.iter().rev() {
            if pinned[v] {
                if let Some((p, _)) = parent_of[v] {
                    pinned[p] = true;
                }
            }
        }
    }

    // Bottom-up exact payoff DP over non-pinned branches.
    let mut payoffs: Vec<ExactPayoff> = nodes
        .iter()
        .map(|&global_node| ExactPayoff::from_nonneg_f64(prize_of(global_node)))
        .collect();
    let mut branch_kept = vec![false; k];

    let is_fixed = matches!(root_spec, RootSpec::Fixed(_));
    let mut best_unpinned_root = root_local;
    let mut best_unpinned_payoff = ExactPayoff::from_nonneg_f64(0.0);
    let mut has_best_unpinned = false;

    for &v in order.iter().rev() {
        if !is_fixed && !has_required && root_spec.contains_sorted(nodes[v]) {
            let better = !has_best_unpinned
                || match payoffs[v].cmp_exact(&best_unpinned_payoff) {
                    Ordering::Greater => true,
                    Ordering::Equal => v < best_unpinned_root,
                    Ordering::Less => false,
                };
            if better {
                best_unpinned_root = v;
                best_unpinned_payoff = payoffs[v].clone();
                has_best_unpinned = true;
            }
        }
        if let Some((p, local_edge)) = parent_of[v] {
            if !pinned[v] {
                let payoff = std::mem::replace(&mut payoffs[v], ExactPayoff::from_nonneg_f64(0.0));
                if let Some(gain) = payoff.into_positive_gain(costs[edges[local_edge]]) {
                    branch_kept[v] = true;
                    if !pinned[p] && !(is_fixed && p == root_local) {
                        payoffs[p]
                            .add_assign(gain)
                            .map_err(|()| DirectedPruneError::PayoffOverflow(nodes[p]))?;
                    }
                }
            }
        }
    }

    // Determine optimal valid root `start`.
    let start = if is_fixed {
        root_local
    } else if !has_required {
        if !has_best_unpinned {
            return Err(DirectedPruneError::NoValidRoot);
        }
        best_unpinned_root
    } else {
        // Walk the unique spine `root_local -> ... -> LCA_H(T)`.
        let mut spine = Vec::new();
        let mut cur = root_local;
        loop {
            spine.push(cur);
            if is_required[cur] {
                break;
            }
            let mut pinned_child: Option<usize> = None;
            let mut multiple_pinned = false;
            for &c in &children[child_offsets[cur]..child_offsets[cur + 1]] {
                if pinned[c] {
                    if pinned_child.is_some() {
                        multiple_pinned = true;
                        break;
                    }
                    pinned_child = Some(c);
                }
            }
            if multiple_pinned {
                break;
            }
            let Some(next_node) = pinned_child else {
                break;
            };
            cur = next_node;
        }

        let Some(first_valid_idx) = spine
            .iter()
            .position(|&v| root_spec.contains_sorted(nodes[v]))
        else {
            return Err(DirectedPruneError::NoValidRoot);
        };

        let mut best = spine[first_valid_idx];
        let mut saved_costs = NonnegExactSum::new();
        let mut lost_prizes = NonnegExactSum::new();
        let mut side_stack = Vec::new();

        for idx in first_valid_idx..(spine.len() - 1) {
            let w = spine[idx];
            let next_w = spine[idx + 1];
            let (_, spine_local_edge) =
                parent_of[next_w].expect("non-root spine vertex has parent arc");
            saved_costs.add(costs[edges[spine_local_edge]]);
            lost_prizes.add(prize_of(nodes[w]));

            // Accumulate raw nonnegative costs and prizes of kept non-pinned side branches of `w`.
            for &c in &children[child_offsets[w]..child_offsets[w + 1]] {
                if !pinned[c] && branch_kept[c] {
                    side_stack.push(c);
                    while let Some(u) = side_stack.pop() {
                        let (_, u_local_edge) =
                            parent_of[u].expect("side-branch vertex has parent arc");
                        saved_costs.add(costs[edges[u_local_edge]]);
                        lost_prizes.add(prize_of(nodes[u]));
                        for &gc in &children[child_offsets[u]..child_offsets[u + 1]] {
                            if branch_kept[gc] {
                                side_stack.push(gc);
                            }
                        }
                    }
                }
            }

            if root_spec.contains_sorted(nodes[next_w]) {
                let better = match saved_costs.cmp_exact(&lost_prizes) {
                    Ordering::Greater => true,
                    Ordering::Equal => next_w < best,
                    Ordering::Less => false,
                };
                if better {
                    best = next_w;
                    saved_costs = NonnegExactSum::new();
                    lost_prizes = NonnegExactSum::new();
                }
            }
        }
        best
    };

    // Top-down collection from `start`.
    let mut kept_nodes = vec![false; k];
    let mut kept_edges = vec![false; edges.len()];
    kept_nodes[start] = true;
    for &v in &order {
        let Some((p, local_edge)) = parent_of[v] else {
            continue;
        };
        if kept_nodes[p] && (pinned[v] || branch_kept[v]) {
            kept_nodes[v] = true;
            kept_edges[local_edge] = true;
        }
    }

    let pruned_nodes: Vec<usize> = nodes
        .iter()
        .zip(kept_nodes)
        .filter_map(|(&node, keep)| keep.then_some(node))
        .collect();
    let pruned_edges: Vec<usize> = edges
        .iter()
        .zip(kept_edges)
        .filter_map(|(&arc, keep)| keep.then_some(arc))
        .collect();

    Ok(Arborescence::new_unchecked(
        Arc::clone(candidate.graph_arc()),
        nodes[start],
        orientation,
        pruned_nodes,
        pruned_edges,
    ))
}

/// Invalid input or arithmetic overflow during [`directed_strong_prune`].
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum DirectedPruneError {
    /// The candidate arborescence and problem reference different [`crate::DiGraph`] instances.
    GraphMismatch,
    /// The candidate's orientation did not match the problem's orientation.
    OrientationMismatch {
        /// Orientation requested by the problem.
        expected: Orientation,
        /// Orientation of the candidate arborescence.
        actual: Orientation,
    },
    /// For a [`RootSpec::Fixed`] problem, the candidate's root differed from the fixed root.
    RootMismatch {
        /// Fixed root required by the problem.
        expected: usize,
        /// Root of the candidate arborescence.
        actual: usize,
    },
    /// A mandatory terminal required by the problem was absent from the candidate arborescence.
    MissingRequiredTerminal(usize),
    /// No vertex in the candidate arborescence (or on its `root -> LCA(T)` spine)
    /// belonged to the problem's allowed candidate root set.
    NoValidRoot,
    /// Exact subtree payoff accumulation exceeded the finite `f64` range at vertex `0`.
    PayoffOverflow(usize),
}

impl fmt::Display for DirectedPruneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GraphMismatch => {
                write!(
                    f,
                    "candidate arborescence does not belong to the problem digraph"
                )
            }
            Self::OrientationMismatch { expected, actual } => {
                write!(
                    f,
                    "expected candidate orientation {expected:?}, got {actual:?}"
                )
            }
            Self::RootMismatch { expected, actual } => {
                write!(
                    f,
                    "expected fixed root {expected}, got candidate root {actual}"
                )
            }
            Self::MissingRequiredTerminal(node) => {
                write!(
                    f,
                    "candidate arborescence is missing required terminal vertex {node}"
                )
            }
            Self::NoValidRoot => {
                write!(
                    f,
                    "candidate arborescence contains no valid root allowed by candidate_roots"
                )
            }
            Self::PayoffOverflow(node) => {
                write!(
                    f,
                    "pruning payoff overflowed the finite f64 range at vertex {node}"
                )
            }
        }
    }
}

impl std::error::Error for DirectedPruneError {}
