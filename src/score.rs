use std::{fmt, sync::Arc};

use crate::{Forest, Problem, forest::NonnegExactSum, storage::EpochSet};

/// Returns the order-independent exact rounded objective of `selection` for `problem`.
///
/// The objective is the sum of selected edge costs plus the prizes of all
/// omitted vertices. Both sets of nonnegative terms are accumulated together
/// using exact Shewchuk expansion arithmetic so the result is invariant to
/// edge/vertex ordering, preserves subnormal contributions, and returns
/// [`ScoreError::ObjectiveOverflow`] if and only if the exact mathematical sum
/// exceeds the finite `f64` rounding threshold (rounds to `+inf`).
///
/// Validates that `selection` belongs to the same [`crate::Graph`] instance as
/// `problem` (via [`Arc::ptr_eq`]), matches the requested component count, and
/// contains the required vertex if one is specified.
pub fn score(selection: &Forest, problem: &Problem) -> Result<f64, ScoreError> {
    if !Arc::ptr_eq(selection.graph_arc(), problem.graph_arc()) {
        return Err(ScoreError::GraphMismatch);
    }
    let expected_components = problem.num_trees();
    let actual_components = selection.num_components();
    if actual_components != expected_components {
        return Err(ScoreError::ComponentCountMismatch {
            expected: expected_components,
            actual: actual_components,
        });
    }
    if let Some(node) = problem
        .required_node()
        .filter(|node| selection.node_indices().binary_search(node).is_err())
    {
        return Err(ScoreError::MissingRequiredNode(node));
    }

    let mut remaining_selected = selection.node_indices();
    let mut total = NonnegExactSum::new();
    for (node_index, &prize) in problem.prizes().iter().enumerate() {
        if remaining_selected.first() == Some(&node_index) {
            remaining_selected = &remaining_selected[1..];
        } else {
            total.add(prize);
        }
    }

    finalize_objective(
        selection.edge_indices(),
        selection.graph().edge_costs(),
        total,
    )
}

/// Scores an already-validated selection against sparse `(node, prize)` entries
/// using a reusable generation-stamped mark set, avoiding full-graph clears.
#[cfg(test)]
pub(crate) fn score_sparse_validated(
    selection: &Forest,
    sparse_prizes: &[(usize, f64)],
    node_marks: &mut EpochSet,
) -> Result<f64, ScoreError> {
    score_sparse_slices_with_costs(
        selection.node_indices(),
        selection.edge_indices(),
        selection.graph().edge_costs(),
        sparse_prizes,
        1.0,
        node_marks,
    )
}

/// Scores already-validated selected node/edge slices against sparse
/// `(node, prize)` entries (optionally scaled by `prize_scale`) and explicit
/// `edge_costs` using a reusable generation-stamped mark set.
pub(crate) fn score_sparse_slices_with_costs(
    selected_nodes: &[usize],
    selected_edges: &[usize],
    edge_costs: &[f64],
    sparse_prizes: &[(usize, f64)],
    prize_scale: f64,
    node_marks: &mut EpochSet,
) -> Result<f64, ScoreError> {
    node_marks.reset();
    for &node in selected_nodes {
        node_marks.mark(node);
    }
    let mut total = NonnegExactSum::new();
    if prize_scale == 1.0 {
        for &(node, prize) in sparse_prizes {
            if !node_marks.contains(node) {
                total.add(prize);
            }
        }
    } else {
        for &(node, prize) in sparse_prizes {
            if !node_marks.contains(node) {
                let scaled = prize * prize_scale;
                if !scaled.is_finite() {
                    return Err(ScoreError::ObjectiveOverflow);
                }
                total.add(scaled);
            }
        }
    }
    finalize_objective(selected_edges, edge_costs, total)
}

fn finalize_objective(
    selected_edges: &[usize],
    costs: &[f64],
    mut total: NonnegExactSum,
) -> Result<f64, ScoreError> {
    for &edge in selected_edges {
        total.add(costs[edge]);
    }
    total.finish().ok_or(ScoreError::ObjectiveOverflow)
}

/// Invalid selection for a problem or an objective outside the finite `f64` range.
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum ScoreError {
    /// The selection and problem reference different [`crate::Graph`] instances.
    GraphMismatch,
    /// The selection's component count did not match the problem's target tree count.
    ComponentCountMismatch {
        /// Component count requested by the problem.
        expected: usize,
        /// Component count present in the selection.
        actual: usize,
    },
    /// The problem's required root vertex was not present in the selection.
    MissingRequiredNode(usize),
    /// The exact sum of selected edge costs and omitted prizes exceeded the finite `f64` range.
    ObjectiveOverflow,
}

impl fmt::Display for ScoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GraphMismatch => {
                write!(
                    formatter,
                    "selection does not belong to the problem's graph"
                )
            }
            Self::ComponentCountMismatch { expected, actual } => write!(
                formatter,
                "selection has {actual} components, expected {expected}"
            ),
            Self::MissingRequiredNode(node) => {
                write!(formatter, "required vertex {node} is not in the selection")
            }
            Self::ObjectiveOverflow => write!(formatter, "objective exceeds the finite f64 range"),
        }
    }
}

impl std::error::Error for ScoreError {}

#[cfg(test)]
mod tests {
    use super::{ScoreError, score};
    use crate::{Forest, Graph, Problem};
    use std::sync::Arc;

    #[test]
    fn scores_selected_edges_and_omitted_prizes() {
        let graph = Arc::new(Graph::new(3, vec![[0, 1], [1, 2]], vec![2.0, 4.0]).unwrap());
        let full = Forest::new(Arc::clone(&graph), vec![0, 1, 2], vec![0, 1]).unwrap();
        let pruned = Forest::new(Arc::clone(&graph), vec![0, 1], vec![0]).unwrap();
        let with_singleton = Forest::new(Arc::clone(&graph), vec![0, 1, 2], vec![0]).unwrap();

        let tree_problem = Problem::tree(Arc::clone(&graph), vec![6.0, 5.0, 1.0], None).unwrap();
        let forest_problem = Problem::forest(Arc::clone(&graph), vec![6.0, 5.0, 1.0], 2).unwrap();
        let huge_prize_problem =
            Problem::tree(Arc::clone(&graph), vec![1e30, 5.0, 1.0], None).unwrap();

        assert_eq!(score(&full, &tree_problem).unwrap(), 6.0);
        assert_eq!(score(&pruned, &tree_problem).unwrap(), 3.0);
        assert_eq!(score(&with_singleton, &forest_problem).unwrap(), 2.0);
        // A small omitted prize still counts when a selected prize is much larger.
        assert_eq!(score(&pruned, &huge_prize_problem).unwrap(), 3.0);
    }

    #[test]
    fn rejects_mismatched_selections_and_overflow() {
        let graph = Arc::new(Graph::new(3, vec![], vec![]).unwrap());
        let other = Arc::new(Graph::new(3, vec![], vec![]).unwrap());
        let forest = Forest::new(Arc::clone(&graph), vec![0], vec![]).unwrap();

        let other_problem = Problem::tree(other, vec![0.0, 1.0, 2.0], None).unwrap();
        assert_eq!(
            score(&forest, &other_problem).unwrap_err(),
            ScoreError::GraphMismatch
        );

        let forest_problem = Problem::forest(Arc::clone(&graph), vec![0.0, 1.0, 2.0], 2).unwrap();
        assert_eq!(
            score(&forest, &forest_problem).unwrap_err(),
            ScoreError::ComponentCountMismatch {
                expected: 2,
                actual: 1
            }
        );

        let rooted_problem =
            Problem::tree(Arc::clone(&graph), vec![0.0, 1.0, 2.0], Some(1)).unwrap();
        assert_eq!(
            score(&forest, &rooted_problem).unwrap_err(),
            ScoreError::MissingRequiredNode(1)
        );

        let overflow_problem = Problem::tree(graph, vec![0.0, f64::MAX, f64::MAX], None).unwrap();
        assert_eq!(
            score(&forest, &overflow_problem).unwrap_err(),
            ScoreError::ObjectiveOverflow
        );
    }

    #[test]
    fn score_is_permutation_invariant_near_f64_max_and_preserves_subnormals() {
        use super::score_sparse_validated;
        use crate::{forest::next_down_f64, storage::EpochSet};

        let w0 = 5.26997861866169e307;
        let w1 = 5.014558995967927e307;
        let w2 = 7.69239373399354e307;
        let perms = [
            [w0, w1, w2],
            [w0, w2, w1],
            [w1, w0, w2],
            [w1, w2, w0],
            [w2, w0, w1],
            [w2, w1, w0],
        ];

        // All 6 edge permutations on a 4-node path with zero prizes return exact f64::MAX.
        for weights in perms {
            let graph =
                Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], weights.to_vec()).unwrap());
            let forest = Forest::new(Arc::clone(&graph), vec![0, 1, 2, 3], vec![0, 1, 2]).unwrap();
            let problem = Problem::tree(Arc::clone(&graph), vec![0.0; 4], None).unwrap();
            assert_eq!(score(&forest, &problem).unwrap(), f64::MAX);

            let mut marks = EpochSet::new(4);
            assert_eq!(
                score_sparse_validated(&forest, &[], &mut marks).unwrap(),
                f64::MAX
            );
        }

        // All 6 permutations split across omitted prizes and selected edges agree identically.
        for weights in perms {
            let graph = Arc::new(Graph::new(4, vec![[0, 1]], vec![weights[0]]).unwrap());
            let forest = Forest::new(Arc::clone(&graph), vec![0, 1], vec![0]).unwrap();
            let prizes = vec![0.0, 0.0, weights[1], weights[2]];
            let problem = Problem::tree(Arc::clone(&graph), prizes, None).unwrap();
            assert_eq!(score(&forest, &problem).unwrap(), f64::MAX);

            let mut marks = EpochSet::new(4);
            let sparse = [(2, weights[1]), (3, weights[2])];
            assert_eq!(
                score_sparse_validated(&forest, &sparse, &mut marks).unwrap(),
                f64::MAX
            );
        }

        // Exact overflow threshold vs finite rounding boundary.
        let half_ulp_max = (f64::MAX - next_down_f64(f64::MAX)) * 0.5;
        let g2 = Arc::new(Graph::new(2, vec![[0, 1]], vec![f64::MAX]).unwrap());
        let f_edge = Forest::new(Arc::clone(&g2), vec![0, 1], vec![0]).unwrap();
        let f_node = Forest::new(Arc::clone(&g2), vec![0], vec![]).unwrap();

        let p_overflow = Problem::tree(Arc::clone(&g2), vec![0.0, half_ulp_max], None).unwrap();
        let p_finite = Problem::tree(Arc::clone(&g2), vec![0.0, half_ulp_max * 0.5], None).unwrap();
        assert_eq!(score(&f_edge, &p_overflow).unwrap(), f64::MAX);
        assert_eq!(score(&f_node, &p_overflow).unwrap(), half_ulp_max);

        let g_pair = Arc::new(Graph::new(3, vec![[0, 1]], vec![f64::MAX]).unwrap());
        let f_pair = Forest::new(Arc::clone(&g_pair), vec![0, 1], vec![0]).unwrap();
        let p_exact_ovf =
            Problem::tree(Arc::clone(&g_pair), vec![0.0, 0.0, half_ulp_max], None).unwrap();
        let p_exact_ok = Problem::tree(
            Arc::clone(&g_pair),
            vec![0.0, 0.0, half_ulp_max * 0.5],
            None,
        )
        .unwrap();
        assert_eq!(
            score(&f_pair, &p_exact_ovf).unwrap_err(),
            ScoreError::ObjectiveOverflow
        );
        assert_eq!(score(&f_pair, &p_exact_ok).unwrap(), f64::MAX);
        assert_eq!(score(&f_node, &p_finite).unwrap(), half_ulp_max * 0.5);

        // Subnormals are preserved accurately in both dense and sparse scoring.
        let tiny = f64::from_bits(1);
        let g_sub = Arc::new(Graph::new(3, vec![[0, 1]], vec![tiny]).unwrap());
        let f_sub = Forest::new(Arc::clone(&g_sub), vec![0, 1], vec![0]).unwrap();
        let p_sub = Problem::tree(Arc::clone(&g_sub), vec![0.0, 0.0, tiny], None).unwrap();
        assert_eq!(score(&f_sub, &p_sub).unwrap(), f64::from_bits(2));
        let mut marks = EpochSet::new(3);
        assert_eq!(
            score_sparse_validated(&f_sub, &[(2, tiny)], &mut marks).unwrap(),
            f64::from_bits(2)
        );
    }
}
