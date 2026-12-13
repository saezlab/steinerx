use std::{fmt, sync::Arc};

use crate::Graph;

/// Structural constraint for a prize-collecting Steiner problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constraint {
    /// A single connected component, optionally required to contain one vertex.
    Tree { required_node: Option<usize> },
    /// An exact number of connected components, counting singleton trees.
    Forest { num_trees: usize },
}

/// An immutable prize-collecting Steiner problem bound to a shared [`Graph`].
#[derive(Debug)]
pub struct Problem {
    graph: Arc<Graph>,
    prizes: Vec<f64>,
    constraint: Constraint,
}

impl Problem {
    /// Creates a tree problem with an optional required vertex.
    pub fn tree(
        graph: Arc<Graph>,
        mut prizes: Vec<f64>,
        required_node: Option<usize>,
    ) -> Result<Self, ProblemError> {
        let num_nodes = graph.num_nodes();
        if num_nodes == 0 {
            return Err(ProblemError::EmptyGraph);
        }
        if let Some(node) = required_node
            && node >= num_nodes
        {
            return Err(ProblemError::RequiredNodeOutOfRange { node, num_nodes });
        }
        validate_prizes(num_nodes, &mut prizes)?;
        Ok(Self {
            graph,
            prizes,
            constraint: Constraint::Tree { required_node },
        })
    }

    /// Creates a forest problem requiring exactly `num_trees` components.
    pub fn forest(
        graph: Arc<Graph>,
        mut prizes: Vec<f64>,
        num_trees: usize,
    ) -> Result<Self, ProblemError> {
        let num_nodes = graph.num_nodes();
        if num_nodes == 0 {
            return Err(ProblemError::EmptyGraph);
        }
        if num_trees == 0 {
            return Err(ProblemError::ZeroTrees);
        }
        if num_trees > num_nodes {
            return Err(ProblemError::TooManyTrees {
                num_trees,
                num_nodes,
            });
        }
        validate_prizes(num_nodes, &mut prizes)?;
        Ok(Self {
            graph,
            prizes,
            constraint: Constraint::Forest { num_trees },
        })
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn graph_arc(&self) -> &Arc<Graph> {
        &self.graph
    }

    pub fn prizes(&self) -> &[f64] {
        &self.prizes
    }

    pub fn constraint(&self) -> Constraint {
        self.constraint
    }

    pub fn required_node(&self) -> Option<usize> {
        match self.constraint {
            Constraint::Tree { required_node } => required_node,
            Constraint::Forest { .. } => None,
        }
    }

    pub fn num_trees(&self) -> usize {
        match self.constraint {
            Constraint::Tree { .. } => 1,
            Constraint::Forest { num_trees } => num_trees,
        }
    }

    pub(crate) fn target_num_active_clusters(&self) -> usize {
        match self.constraint {
            Constraint::Tree {
                required_node: Some(_),
            } => 0,
            Constraint::Tree {
                required_node: None,
            } => 1,
            Constraint::Forest { num_trees } => num_trees,
        }
    }
}

fn validate_prizes(num_nodes: usize, prizes: &mut [f64]) -> Result<(), ProblemError> {
    if prizes.len() != num_nodes {
        return Err(ProblemError::PrizeLengthMismatch {
            num_nodes,
            num_prizes: prizes.len(),
        });
    }
    for (node_index, prize) in prizes.iter_mut().enumerate() {
        if !prize.is_finite() || *prize < 0.0 {
            return Err(ProblemError::InvalidPrize {
                node_index,
                prize: *prize,
            });
        }
        if *prize == 0.0 {
            *prize = 0.0;
        }
    }
    Ok(())
}

/// Invalid input when constructing a [`Problem`].
#[derive(Debug, PartialEq)]
pub enum ProblemError {
    EmptyGraph,
    ZeroTrees,
    TooManyTrees { num_trees: usize, num_nodes: usize },
    RequiredNodeOutOfRange { node: usize, num_nodes: usize },
    PrizeLengthMismatch { num_nodes: usize, num_prizes: usize },
    PrizeNodeOutOfRange { node_index: usize, num_nodes: usize },
    DuplicatePrizeNode { node_index: usize },
    InvalidPrize { node_index: usize, prize: f64 },
}

impl fmt::Display for ProblemError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(formatter, "graph must contain at least one vertex"),
            Self::ZeroTrees => write!(formatter, "num_trees must be at least 1"),
            Self::TooManyTrees {
                num_trees,
                num_nodes,
            } => write!(
                formatter,
                "num_trees ({num_trees}) exceeds the graph vertex count ({num_nodes})"
            ),
            Self::RequiredNodeOutOfRange { node, num_nodes } => write!(
                formatter,
                "required vertex {node} is outside the range 0..{num_nodes}"
            ),
            Self::PrizeLengthMismatch {
                num_nodes,
                num_prizes,
            } => write!(
                formatter,
                "received {num_prizes} prizes for {num_nodes} vertices"
            ),
            Self::PrizeNodeOutOfRange {
                node_index,
                num_nodes,
            } => write!(
                formatter,
                "prize vertex {node_index} is outside the range 0..{num_nodes}"
            ),
            Self::DuplicatePrizeNode { node_index } => write!(
                formatter,
                "duplicate prize entry for vertex {node_index}"
            ),
            Self::InvalidPrize { node_index, prize } => write!(
                formatter,
                "vertex {node_index} has prize {prize}, which must be finite and nonnegative"
            ),
        }
    }
}

impl std::error::Error for ProblemError {}

#[cfg(test)]
mod tests {
    use super::{Constraint, Problem, ProblemError};
    use crate::Graph;
    use std::sync::Arc;

    #[test]
    fn constructs_valid_tree_and_forest_problems() {
        let graph = Arc::new(Graph::new(3, vec![[0, 1]], vec![1.0]).unwrap());
        let unrooted = Problem::tree(Arc::clone(&graph), vec![1.0, 2.0, 0.0], None).unwrap();
        assert_eq!(
            unrooted.constraint(),
            Constraint::Tree {
                required_node: None
            }
        );
        assert_eq!(unrooted.num_trees(), 1);
        assert_eq!(unrooted.required_node(), None);
        assert_eq!(unrooted.target_num_active_clusters(), 1);

        let rooted = Problem::tree(Arc::clone(&graph), vec![0.0, 2.0, 3.0], Some(0)).unwrap();
        assert_eq!(rooted.required_node(), Some(0));
        assert_eq!(rooted.target_num_active_clusters(), 0);

        let forest = Problem::forest(graph, vec![1.0, 2.0, 3.0], 3).unwrap();
        assert_eq!(forest.constraint(), Constraint::Forest { num_trees: 3 });
        assert_eq!(forest.num_trees(), 3);
        assert_eq!(forest.required_node(), None);
        assert_eq!(forest.target_num_active_clusters(), 3);
    }

    #[test]
    fn rejects_invalid_problem_inputs() {
        let empty = Arc::new(Graph::new(0, vec![], vec![]).unwrap());
        assert_eq!(
            Problem::tree(Arc::clone(&empty), vec![], None).unwrap_err(),
            ProblemError::EmptyGraph
        );
        assert_eq!(
            Problem::forest(empty, vec![], 1).unwrap_err(),
            ProblemError::EmptyGraph
        );

        let graph = Arc::new(Graph::new(2, vec![[0, 1]], vec![1.0]).unwrap());
        assert_eq!(
            Problem::forest(Arc::clone(&graph), vec![1.0, 1.0], 0).unwrap_err(),
            ProblemError::ZeroTrees
        );
        assert_eq!(
            Problem::forest(Arc::clone(&graph), vec![1.0, 1.0], 3).unwrap_err(),
            ProblemError::TooManyTrees {
                num_trees: 3,
                num_nodes: 2
            }
        );
        assert_eq!(
            Problem::tree(Arc::clone(&graph), vec![1.0, 1.0], Some(2)).unwrap_err(),
            ProblemError::RequiredNodeOutOfRange {
                node: 2,
                num_nodes: 2
            }
        );
        assert_eq!(
            Problem::tree(Arc::clone(&graph), vec![1.0], None).unwrap_err(),
            ProblemError::PrizeLengthMismatch {
                num_nodes: 2,
                num_prizes: 1
            }
        );
        for bad in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                Problem::tree(Arc::clone(&graph), vec![0.0, bad], None),
                Err(ProblemError::InvalidPrize { node_index: 1, .. })
            ));
        }
    }

    #[test]
    fn canonicalizes_negative_zero_prizes() {
        let graph = Arc::new(Graph::new(3, vec![[0, 1]], vec![1.0]).unwrap());
        let tree = Problem::tree(Arc::clone(&graph), vec![-0.0, 2.0, -0.0], None).unwrap();
        assert_eq!(tree.prizes(), &[0.0, 2.0, 0.0]);
        assert!(tree.prizes().iter().all(|p| p.is_sign_positive()));

        let forest = Problem::forest(graph, vec![-0.0, -0.0, 3.0], 2).unwrap();
        assert_eq!(forest.prizes(), &[0.0, 0.0, 3.0]);
        assert!(forest.prizes().iter().all(|p| p.is_sign_positive()));
    }
}
