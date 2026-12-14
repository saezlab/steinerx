use std::{fmt, sync::Arc};

use crate::{Forest, Problem, storage::EpochSet};

/// Returns the selected edge costs plus the prizes of omitted vertices.
///
/// Validates that `selection` belongs to the same graph instance as `problem`,
/// matches the requested component count, and contains the required vertex if
/// one is specified.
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
    if let Some(node) = problem.required_node()
        && selection.node_indices().binary_search(&node).is_err()
    {
        return Err(ScoreError::MissingRequiredNode(node));
    }

    let mut remaining_selected = selection.node_indices();
    let mut omitted_prizes = 0.0;
    for (node_index, &prize) in problem.prizes().iter().enumerate() {
        if remaining_selected.first() == Some(&node_index) {
            remaining_selected = &remaining_selected[1..];
        } else {
            omitted_prizes += prize;
        }
    }

    finalize_objective(selection, omitted_prizes)
}

/// Scores an already-validated selection against sparse `(node, prize)` entries
/// using a reusable generation-stamped mark set, avoiding full-graph clears.
pub(crate) fn score_sparse_validated(
    selection: &Forest,
    sparse_prizes: &[(usize, f64)],
    node_marks: &mut EpochSet,
) -> Result<f64, ScoreError> {
    node_marks.reset();
    for &node in selection.node_indices() {
        node_marks.mark(node);
    }
    let mut omitted_prizes = 0.0;
    for &(node, prize) in sparse_prizes {
        if !node_marks.contains(node) {
            omitted_prizes += prize;
        }
    }
    finalize_objective(selection, omitted_prizes)
}

fn finalize_objective(selection: &Forest, omitted_prizes: f64) -> Result<f64, ScoreError> {
    let costs = selection.graph().edge_costs();
    let edge_cost: f64 = selection
        .edge_indices()
        .iter()
        .map(|&edge| costs[edge])
        .sum();
    let objective = edge_cost + omitted_prizes;
    if objective.is_finite() {
        Ok(objective)
    } else {
        Err(ScoreError::ObjectiveOverflow)
    }
}

/// Invalid selection for a problem or an objective outside the finite f64 range.
#[derive(Debug, PartialEq, Eq)]
pub enum ScoreError {
    GraphMismatch,
    ComponentCountMismatch { expected: usize, actual: usize },
    MissingRequiredNode(usize),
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
}
