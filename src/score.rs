use std::fmt;

use crate::Forest;

/// Returns the selected edge costs plus the prizes of omitted vertices.
///
/// Prizes are in the original graph's vertex order and must be finite and
/// nonnegative. The caller can reuse a forest to evaluate other prize vectors.
pub fn score(forest: &Forest, prizes: &[f64]) -> Result<f64, ScoreError> {
    let graph = forest.graph();
    check_prize_count(graph.num_nodes(), prizes.len())?;

    let mut remaining_selected = forest.node_indices();
    let mut omitted_prizes = 0.0;
    for (node_index, &prize) in prizes.iter().enumerate() {
        check_prize(node_index, prize)?;
        if remaining_selected.first() == Some(&node_index) {
            remaining_selected = &remaining_selected[1..];
        } else {
            omitted_prizes += prize;
        }
    }

    let edge_cost: f64 = forest
        .edge_indices()
        .iter()
        .map(|&edge| graph.edge_costs()[edge])
        .sum();
    let objective = edge_cost + omitted_prizes;
    if objective.is_finite() {
        Ok(objective)
    } else {
        Err(ScoreError::ObjectiveOverflow)
    }
}

pub(crate) fn check_prize_count(num_nodes: usize, num_prizes: usize) -> Result<(), ScoreError> {
    if num_nodes == num_prizes {
        Ok(())
    } else {
        Err(ScoreError::LengthMismatch {
            num_nodes,
            num_prizes,
        })
    }
}

pub(crate) fn check_prize(node_index: usize, prize: f64) -> Result<(), ScoreError> {
    if prize.is_finite() && prize >= 0.0 {
        Ok(())
    } else {
        Err(ScoreError::InvalidPrize { node_index, prize })
    }
}

/// Invalid prize input or an objective outside the finite floating-point range.
#[derive(Debug)]
pub enum ScoreError {
    LengthMismatch { num_nodes: usize, num_prizes: usize },
    InvalidPrize { node_index: usize, prize: f64 },
    ObjectiveOverflow,
}

impl fmt::Display for ScoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                num_nodes,
                num_prizes,
            } => write!(
                formatter,
                "received {num_prizes} prizes for {num_nodes} vertices"
            ),
            Self::InvalidPrize { node_index, prize } => write!(
                formatter,
                "vertex {node_index} has prize {prize}, which must be finite and nonnegative"
            ),
            Self::ObjectiveOverflow => write!(formatter, "objective exceeds the finite f64 range"),
        }
    }
}

impl std::error::Error for ScoreError {}

#[cfg(test)]
mod tests {
    use super::{ScoreError, score};
    use crate::{Forest, Graph};
    use std::sync::Arc;

    #[test]
    fn scores_selected_edges_and_omitted_prizes() {
        let graph = Arc::new(Graph::new(3, vec![[0, 1], [1, 2]], vec![2.0, 4.0]).unwrap());
        let full = Forest::new(Arc::clone(&graph), vec![0, 1, 2], vec![0, 1]).unwrap();
        let pruned = Forest::new(Arc::clone(&graph), vec![0, 1], vec![0]).unwrap();
        let with_singleton = Forest::new(graph, vec![0, 1, 2], vec![0]).unwrap();

        assert_eq!(score(&full, &[6.0, 5.0, 1.0]).unwrap(), 6.0);
        assert_eq!(score(&pruned, &[6.0, 5.0, 1.0]).unwrap(), 3.0);
        assert_eq!(score(&with_singleton, &[6.0, 5.0, 1.0]).unwrap(), 2.0);
        // A small omitted prize still counts when a selected prize is much larger.
        assert_eq!(score(&pruned, &[1e30, 5.0, 1.0]).unwrap(), 3.0);
    }

    #[test]
    fn rejects_invalid_prizes_and_overflow() {
        let graph = Arc::new(Graph::new(3, vec![], vec![]).unwrap());
        let forest = Forest::new(graph, vec![0], vec![]).unwrap();

        assert!(matches!(
            score(&forest, &[0.0]),
            Err(ScoreError::LengthMismatch { .. })
        ));
        assert!(matches!(
            score(&forest, &[f64::NAN, 1.0, 2.0]),
            Err(ScoreError::InvalidPrize { node_index: 0, .. })
        ));
        assert!(matches!(
            score(&forest, &[0.0, f64::MAX, f64::MAX]),
            Err(ScoreError::ObjectiveOverflow)
        ));
    }
}
