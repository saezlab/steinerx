use std::{fmt, sync::Arc};

use crate::Graph;

mod exact_payoff;
pub(crate) mod pruning;

pub(crate) use exact_payoff::sum_nonneg_f64_exact;
pub use pruning::{PruneError, gw_prune, strong_prune};

/// A selection of vertices and edges from one graph, with no cycles.
///
/// The selected vertex IDs include singleton trees. Edge IDs refer to the
/// original graph, so parallel edges can be distinguished by ID.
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
            let u_root = find_root(&mut parents, local_index(u)?);
            let v_root = find_root(&mut parents, local_index(v)?);
            if u_root == v_root {
                return Err(ForestError::Cycle { edge_index });
            }

            let (larger, smaller) = if sizes[u_root] >= sizes[v_root] {
                (u_root, v_root)
            } else {
                (v_root, u_root)
            };
            parents[smaller] = larger;
            sizes[larger] += sizes[smaller];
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

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn graph_arc(&self) -> &Arc<Graph> {
        &self.graph
    }

    pub fn node_indices(&self) -> &[usize] {
        &self.node_indices
    }

    pub fn edge_indices(&self) -> &[usize] {
        &self.edge_indices
    }

    /// Returns the number of trees, counting singleton trees.
    pub fn num_components(&self) -> usize {
        self.node_indices.len() - self.edge_indices.len()
    }
}

fn find_root(parents: &mut [usize], mut node: usize) -> usize {
    while parents[node] != node {
        let grandparent = parents[parents[node]];
        parents[node] = grandparent;
        node = grandparent;
    }
    node
}

/// Invalid vertex or edge selection for a forest.
#[derive(Debug, PartialEq, Eq)]
pub enum ForestError {
    UnknownNode(usize),
    DuplicateNode(usize),
    UnknownEdge(usize),
    MissingEndpoint { edge_index: usize, endpoint: usize },
    Cycle { edge_index: usize },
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
