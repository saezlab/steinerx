use std::{fmt, sync::Arc};

use crate::Graph;

mod exact_payoff;
pub(crate) mod pruning;

pub(crate) use exact_payoff::{
    ExactPayoff, NonnegExactSum, next_down_f64, next_up_f64, signed_halve, sub_down_f64,
    sub_up_f64, sum_nonneg_f64_exact, two_sum,
};
pub use pruning::{PruneError, gw_prune, strong_prune};

/// An acyclic selection of vertices and edges from one [`Graph`].
///
/// # Behavioral Contracts
///
/// - **Canonical vertices vs. preserved edges**: Selected vertex IDs returned by
///   [`Forest::node_indices`] are deduplicated and stored in strictly ascending
///   order, including singleton trees. Selected edge IDs returned by
///   [`Forest::edge_indices`] refer to original graph edge positions (so
///   parallel edges remain distinguishable) and preserve their caller/solver
///   order.
/// - **Instance identity**: A `Forest` retains an [`Arc<Graph>`] handle; APIs
///   that combine a `Forest` with a problem or graph check identity via
///   [`Arc::ptr_eq`].
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{Forest, Graph};
///
/// let graph = Arc::new(Graph::new(4, vec![[0, 1], [1, 0]], vec![3.0, 1.0])?);
/// let forest = Forest::new(Arc::clone(&graph), vec![3, 1, 0], vec![1])?;
/// assert_eq!(forest.node_indices(), &[0, 1, 3]);
/// assert_eq!(forest.edge_indices(), &[1]);
/// assert_eq!(forest.num_components(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct Forest {
    graph: Arc<Graph>,
    node_indices: Vec<usize>,
    edge_indices: Vec<usize>,
}

impl Forest {
    /// Validates a selection and stores its vertex IDs in ascending order.
    pub fn new(
        graph: Arc<Graph>,
        mut node_indices: Vec<usize>,
        edge_indices: Vec<usize>,
    ) -> Result<Self, ForestError> {
        if let Some(&node_index) = node_indices.iter().find(|&&node| node >= graph.num_nodes()) {
            return Err(ForestError::UnknownNode(node_index));
        }
        node_indices.sort_unstable();
        if let Some(duplicate) = node_indices.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(ForestError::DuplicateNode(duplicate[0]));
        }

        // Union-find is indexed by the positions in the selection, including singletons.
        let mut parents: Vec<_> = (0..node_indices.len()).collect();
        let mut sizes = vec![1; node_indices.len()];
        for &edge_index in &edge_indices {
            let &[u, v] = graph
                .endpoints()
                .get(edge_index)
                .ok_or(ForestError::UnknownEdge(edge_index))?;
            let local_index = |endpoint| {
                node_indices
                    .binary_search(&endpoint)
                    .map_err(|_| ForestError::MissingEndpoint {
                        edge_index,
                        endpoint,
                    })
            };
            if !uf_merge(&mut parents, &mut sizes, local_index(u)?, local_index(v)?) {
                return Err(ForestError::Cycle { edge_index });
            }
        }

        Ok(Self {
            graph,
            node_indices,
            edge_indices,
        })
    }

    /// Constructs a forest from already-validated, strictly ascending vertex IDs and acyclic edges.
    pub(crate) fn new_unchecked(
        graph: Arc<Graph>,
        node_indices: Vec<usize>,
        edge_indices: Vec<usize>,
    ) -> Self {
        debug_assert!(node_indices.windows(2).all(|pair| pair[0] < pair[1]));
        debug_assert!(
            Self::new(
                Arc::clone(&graph),
                node_indices.clone(),
                edge_indices.clone()
            )
            .is_ok()
        );
        Self {
            graph,
            node_indices,
            edge_indices,
        }
    }

    /// Returns a reference to the underlying [`Graph`].
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns the shared [`Arc<Graph>`] handle used for instance identity checks.
    pub fn graph_arc(&self) -> &Arc<Graph> {
        &self.graph
    }

    /// Returns the selected vertex IDs in strictly ascending order, including singletons.
    pub fn node_indices(&self) -> &[usize] {
        &self.node_indices
    }

    /// Returns the selected original graph edge IDs in their stored order.
    pub fn edge_indices(&self) -> &[usize] {
        &self.edge_indices
    }

    /// Returns the number of trees, counting singleton trees.
    pub fn num_components(&self) -> usize {
        self.node_indices.len() - self.edge_indices.len()
    }
}

/// Finds the representative of `node` with path halving.
#[inline]
pub(crate) fn uf_root(parents: &mut [usize], mut node: usize) -> usize {
    while parents[node] != node {
        let grandparent = parents[parents[node]];
        parents[node] = grandparent;
        node = grandparent;
    }
    node
}

/// Merges the components containing `a` and `b` by size. Returns `true` if
/// they were previously disjoint, or `false` if they were already connected.
#[inline]
pub(crate) fn uf_merge(parents: &mut [usize], sizes: &mut [usize], a: usize, b: usize) -> bool {
    let ra = uf_root(parents, a);
    let rb = uf_root(parents, b);
    if ra == rb {
        return false;
    }
    let (larger, smaller) = if sizes[ra] >= sizes[rb] {
        (ra, rb)
    } else {
        (rb, ra)
    };
    parents[smaller] = larger;
    sizes[larger] += sizes[smaller];
    true
}

/// Invalid vertex or edge selection for [`Forest::new`].
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum ForestError {
    /// A selected vertex ID was outside `0..num_nodes`.
    UnknownNode(usize),
    /// A vertex ID appeared more than once in `node_indices`.
    DuplicateNode(usize),
    /// A selected edge ID was outside `0..num_edges`.
    UnknownEdge(usize),
    /// A selected edge had an endpoint not present in `node_indices`.
    MissingEndpoint {
        /// Original edge ID whose endpoint was missing.
        edge_index: usize,
        /// Missing endpoint vertex ID.
        endpoint: usize,
    },
    /// Adding the edge closed a cycle (including self-loops and parallel edges).
    Cycle {
        /// Original edge ID that closed the cycle.
        edge_index: usize,
    },
}

impl fmt::Display for ForestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNode(node) => write!(formatter, "vertex {node} is outside the graph"),
            Self::DuplicateNode(node) => write!(formatter, "vertex {node} was selected twice"),
            Self::UnknownEdge(edge) => write!(formatter, "edge {edge} is outside the graph"),
            Self::MissingEndpoint {
                edge_index,
                endpoint,
            } => write!(
                formatter,
                "selected edge {edge_index} requires vertex {endpoint} in the selection"
            ),
            Self::Cycle { edge_index } => {
                write!(formatter, "selected edge {edge_index} would close a cycle")
            }
        }
    }
}

impl std::error::Error for ForestError {}

#[cfg(test)]
mod tests {
    use super::{Forest, ForestError};
    use crate::Graph;
    use std::sync::Arc;

    #[test]
    fn preserves_singletons_and_original_parallel_edge_ids() {
        let graph = Arc::new(Graph::new(4, vec![[0, 1], [1, 0]], vec![3.0, 1.0]).unwrap());
        let forest = Forest::new(graph, vec![3, 1, 0], vec![1]).unwrap();

        assert_eq!(forest.num_components(), 2);
        assert_eq!(forest.edge_indices(), &[1]);
        assert_eq!(forest.node_indices(), &[0, 1, 3]);
    }

    #[test]
    fn rejects_invalid_selection_ids_and_missing_endpoints() {
        let graph = Arc::new(Graph::new(3, vec![[0, 1]], vec![2.0]).unwrap());
        let cases = [
            (vec![0, 3], vec![], ForestError::UnknownNode(3)),
            (vec![1, 0, 1], vec![], ForestError::DuplicateNode(1)),
            (vec![0, 1], vec![2], ForestError::UnknownEdge(2)),
            (
                vec![0, 2],
                vec![0],
                ForestError::MissingEndpoint {
                    edge_index: 0,
                    endpoint: 1,
                },
            ),
        ];
        for (nodes, edges, error) in cases {
            assert_eq!(
                Forest::new(Arc::clone(&graph), nodes, edges).unwrap_err(),
                error
            );
        }
    }

    #[test]
    fn rejects_cycles_including_loops_and_parallel_edges() {
        let graph = Arc::new(
            Graph::new(
                3,
                vec![[0, 1], [1, 2], [2, 0], [1, 0], [2, 2]],
                vec![1.0; 5],
            )
            .unwrap(),
        );
        for (edges, edge_index) in [(vec![0, 1, 2], 2), (vec![0, 3], 3), (vec![4], 4)] {
            assert_eq!(
                Forest::new(Arc::clone(&graph), vec![0, 1, 2], edges).unwrap_err(),
                ForestError::Cycle { edge_index }
            );
        }
    }

    #[test]
    fn new_unchecked_constructs_valid_forest() {
        let graph = Arc::new(Graph::new(4, vec![[0, 1], [1, 2]], vec![1.0, 2.0]).unwrap());
        let forest = Forest::new_unchecked(graph, vec![0, 1, 3], vec![0]);

        assert_eq!(forest.node_indices(), &[0, 1, 3]);
        assert_eq!(forest.edge_indices(), &[0]);
        assert_eq!(forest.num_components(), 2);
    }
}
