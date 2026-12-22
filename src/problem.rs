use std::{fmt, sync::Arc};

use crate::Graph;

/// Structural constraint for a prize-collecting Steiner problem.
///
/// # Zero-prize behavior
///
/// Non-root vertices with prize `0.0` deactivate immediately at `t = 0` in
/// ascending vertex-ID order until either no zero-prize singletons remain or
/// the target active-cluster count is met:
/// - For `Constraint::Tree { required_node: Some(root) }`, `root` is always
///   retained even when all prizes are `0.0` (yielding the singleton `[root]`).
/// - For `Constraint::Tree { required_node: None }`, an all-zero problem
///   selects a single zero-prize singleton vertex.
/// - For `Constraint::Forest { num_trees }`, an all-zero problem selects
///   `num_trees` zero-prize singleton vertices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constraint {
    /// A single connected component, optionally required to contain one vertex.
    Tree {
        /// Optional vertex index (`0..num_nodes`) that must belong to the solution.
        required_node: Option<usize>,
    },
    /// An exact number of connected components, counting singleton trees.
    Forest {
        /// Exact number of connected components required (`1..=num_nodes`).
        num_trees: usize,
    },
}

impl Constraint {
    pub(crate) fn validate(self, num_nodes: usize) -> Result<(), ProblemError> {
        if num_nodes == 0 {
            return Err(ProblemError::EmptyGraph);
        }
        match self {
            Self::Tree {
                required_node: Some(node),
            } if node >= num_nodes => Err(ProblemError::RequiredNodeOutOfRange { node, num_nodes }),
            Self::Forest { num_trees: 0 } => Err(ProblemError::ZeroTrees),
            Self::Forest { num_trees } if num_trees > num_nodes => {
                Err(ProblemError::TooManyTrees {
                    num_trees,
                    num_nodes,
                })
            }
            _ => Ok(()),
        }
    }

    #[inline]
    pub(crate) const fn required_node(self) -> Option<usize> {
        match self {
            Self::Tree { required_node } => required_node,
            Self::Forest { .. } => None,
        }
    }

    #[inline]
    pub(crate) const fn num_trees(self) -> usize {
        match self {
            Self::Tree { .. } => 1,
            Self::Forest { num_trees } => num_trees,
        }
    }

    #[inline]
    pub(crate) const fn target_num_active_clusters(self) -> usize {
        match self {
            Self::Tree {
                required_node: Some(_),
            } => 0,
            Self::Tree {
                required_node: None,
            } => 1,
            Self::Forest { num_trees } => num_trees,
        }
    }
}

/// An immutable prize-collecting Steiner problem bound to a shared [`Graph`].
///
/// Validates the structural [`Constraint`] and finite nonnegative vertex prizes
/// (canonicalizing `-0.0` to `+0.0`). Sparse prize entry points on
/// [`crate::Solver`] and [`crate::BatchSolver`] share the same validation rules
/// and reject duplicate vertex IDs within a query with
/// [`ProblemError::DuplicatePrizeNode`].
///
/// # Capacity bounds
///
/// Solving a problem with adaptive moat growth requires graph dimensions to fit
/// within the `u32`-indexed internal heap and pool tables (such as
/// `2 * num_edges + headroom < u32::MAX`); graphs exceeding those bounds return
/// `GrowthError::CapacityExceeded` before allocating workspace buffers.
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
        let constraint = Constraint::Tree { required_node };
        let num_nodes = graph.num_nodes();
        constraint.validate(num_nodes)?;
        validate_prizes(num_nodes, &mut prizes)?;
        Ok(Self {
            graph,
            prizes,
            constraint,
        })
    }

    /// Creates a forest problem requiring exactly `num_trees` components.
    pub fn forest(
        graph: Arc<Graph>,
        mut prizes: Vec<f64>,
        num_trees: usize,
    ) -> Result<Self, ProblemError> {
        let constraint = Constraint::Forest { num_trees };
        let num_nodes = graph.num_nodes();
        constraint.validate(num_nodes)?;
        validate_prizes(num_nodes, &mut prizes)?;
        Ok(Self {
            graph,
            prizes,
            constraint,
        })
    }

    /// Returns a reference to the underlying [`Graph`].
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns a reference to the shared [`Arc<Graph>`].
    pub fn graph_arc(&self) -> &Arc<Graph> {
        &self.graph
    }

    /// Returns the validated, canonicalized dense prize slice (length `num_nodes`).
    pub fn prizes(&self) -> &[f64] {
        &self.prizes
    }

    /// Returns the structural [`Constraint`] (tree or fixed-component forest).
    pub fn constraint(&self) -> Constraint {
        self.constraint
    }

    /// Returns the required root vertex if this is a rooted tree problem, or `None`.
    pub fn required_node(&self) -> Option<usize> {
        self.constraint.required_node()
    }

    /// Returns the required number of connected components (`1` for tree problems).
    pub fn num_trees(&self) -> usize {
        self.constraint.num_trees()
    }

    pub(crate) fn target_num_active_clusters(&self) -> usize {
        self.constraint.target_num_active_clusters()
    }
}

#[inline]
pub(crate) fn validate_dense_prize_len(
    num_nodes: usize,
    num_prizes: usize,
) -> Result<(), ProblemError> {
    if num_prizes != num_nodes {
        return Err(ProblemError::PrizeLengthMismatch {
            num_nodes,
            num_prizes,
        });
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_and_canonicalize_prize(
    node_index: usize,
    raw_prize: f64,
) -> Result<f64, ProblemError> {
    if !raw_prize.is_finite() || raw_prize < 0.0 {
        return Err(ProblemError::InvalidPrize {
            node_index,
            prize: raw_prize,
        });
    }
    Ok(if raw_prize == 0.0 { 0.0 } else { raw_prize })
}

fn validate_prizes(num_nodes: usize, prizes: &mut [f64]) -> Result<(), ProblemError> {
    validate_dense_prize_len(num_nodes, prizes.len())?;
    for (node_index, prize) in prizes.iter_mut().enumerate() {
        *prize = validate_and_canonicalize_prize(node_index, *prize)?;
    }
    Ok(())
}

/// Invalid input when constructing a [`Problem`] or validating query prizes.
#[non_exhaustive]
#[derive(Debug, PartialEq)]
pub enum ProblemError {
    /// The graph has zero vertices.
    EmptyGraph,
    /// A forest constraint requested `0` trees.
    ZeroTrees,
    /// A forest constraint requested more trees than vertices in the graph.
    TooManyTrees {
        /// Requested component count.
        num_trees: usize,
        /// Number of vertices in the graph.
        num_nodes: usize,
    },
    /// A rooted tree constraint specified a vertex index outside `0..num_nodes`.
    RequiredNodeOutOfRange {
        /// Out-of-range required vertex index.
        node: usize,
        /// Number of vertices in the graph.
        num_nodes: usize,
    },
    /// A dense prize slice length did not match `graph.num_nodes()`.
    PrizeLengthMismatch {
        /// Expected vertex count in the graph.
        num_nodes: usize,
        /// Length of the provided dense prize slice.
        num_prizes: usize,
    },
    /// A sparse prize entry referenced a vertex index outside `0..num_nodes`.
    PrizeNodeOutOfRange {
        /// Out-of-range vertex index from the sparse prize input.
        node_index: usize,
        /// Number of vertices in the graph.
        num_nodes: usize,
    },
    /// A sparse prize input contained more than one entry for the same vertex.
    DuplicatePrizeNode {
        /// Duplicated vertex index.
        node_index: usize,
    },
    /// A vertex prize was negative, `NaN`, or infinite.
    InvalidPrize {
        /// Vertex index carrying the invalid prize.
        node_index: usize,
        /// Invalid prize value.
        prize: f64,
    },
    /// An edge-cost override slice length did not match `graph.num_edges()`.
    EdgeCostLengthMismatch {
        /// Expected edge count in the graph.
        num_edges: usize,
        /// Length of the provided edge-cost slice.
        num_costs: usize,
    },
    /// An overridden edge cost was negative, `NaN`, or infinite.
    InvalidEdgeCost {
        /// Edge index carrying the invalid cost.
        edge_index: usize,
        /// Invalid edge cost value.
        cost: f64,
    },
    /// A prize scaling factor was non-positive, `NaN`, infinite, or caused a
    /// scaled vertex prize to overflow `f64`.
    InvalidPrizeScale {
        /// Invalid scaling factor.
        scale: f64,
    },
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
            Self::DuplicatePrizeNode { node_index } => {
                write!(formatter, "duplicate prize entry for vertex {node_index}")
            }
            Self::InvalidPrize { node_index, prize } => write!(
                formatter,
                "vertex {node_index} has prize {prize}, which must be finite and nonnegative"
            ),
            Self::EdgeCostLengthMismatch {
                num_edges,
                num_costs,
            } => write!(
                formatter,
                "received {num_costs} edge costs for {num_edges} edges"
            ),
            Self::InvalidEdgeCost { edge_index, cost } => write!(
                formatter,
                "edge {edge_index} has cost {cost}, which must be finite and nonnegative"
            ),
            Self::InvalidPrizeScale { scale } => write!(
                formatter,
                "prize scale {scale} must be finite, nonnegative, and keep scaled prizes finite"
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

    #[test]
    fn constraint_validation_precedence_matches_problem_and_workspace() {
        // EmptyGraph takes precedence over invalid required_node, zero/too-many trees, and prizes.
        let empty = Arc::new(Graph::new(0, vec![], vec![]).unwrap());
        assert_eq!(
            Problem::tree(Arc::clone(&empty), vec![-1.0], Some(0)).unwrap_err(),
            ProblemError::EmptyGraph
        );
        assert_eq!(
            Problem::forest(Arc::clone(&empty), vec![f64::NAN], 0).unwrap_err(),
            ProblemError::EmptyGraph
        );

        // Constraint errors take precedence over prize length mismatch and invalid prizes.
        let graph = Arc::new(Graph::new(2, vec![[0, 1]], vec![1.0]).unwrap());
        assert_eq!(
            Problem::tree(Arc::clone(&graph), vec![f64::NAN], Some(5)).unwrap_err(),
            ProblemError::RequiredNodeOutOfRange {
                node: 5,
                num_nodes: 2
            }
        );
        assert_eq!(
            Problem::forest(Arc::clone(&graph), vec![-1.0], 0).unwrap_err(),
            ProblemError::ZeroTrees
        );
        assert_eq!(
            Problem::forest(Arc::clone(&graph), vec![-1.0], 5).unwrap_err(),
            ProblemError::TooManyTrees {
                num_trees: 5,
                num_nodes: 2
            }
        );

        // Prize length mismatch takes precedence over invalid element values.
        assert_eq!(
            Problem::tree(graph, vec![f64::NAN], None).unwrap_err(),
            ProblemError::PrizeLengthMismatch {
                num_nodes: 2,
                num_prizes: 1
            }
        );
    }
}
