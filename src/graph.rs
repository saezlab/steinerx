use std::fmt;

/// A weighted undirected graph with dense vertex IDs.
///
/// An edge's ID is its position in the input arrays. The explicit vertex count
/// includes isolated vertices. Parallel edges and self-loops retain their IDs.
#[derive(Debug)]
pub struct Graph {
    num_nodes: usize,
    endpoints: Vec<[usize; 2]>,
    edge_costs: Vec<f64>,
}

impl Graph {
    /// Takes ownership of the edge arrays after checking their lengths and values.
    pub fn new(
        num_nodes: usize,
        endpoints: Vec<[usize; 2]>,
        mut edge_costs: Vec<f64>,
    ) -> Result<Self, GraphError> {
        if endpoints.len() != edge_costs.len() {
            return Err(GraphError::LengthMismatch {
                num_edges: endpoints.len(),
                num_costs: edge_costs.len(),
            });
        }

        for (edge_index, (&[u, v], cost)) in endpoints.iter().zip(&mut edge_costs).enumerate() {
            for endpoint in [u, v] {
                if endpoint >= num_nodes {
                    return Err(GraphError::EndpointOutOfRange {
                        edge_index,
                        endpoint,
                        num_nodes,
                    });
                }
            }
            if !cost.is_finite() || *cost < 0.0 {
                return Err(GraphError::InvalidCost {
                    edge_index,
                    cost: *cost,
                });
            }
            if *cost == 0.0 {
                *cost = 0.0;
            }
        }

        Ok(Self {
            num_nodes,
            endpoints,
            edge_costs,
        })
    }

    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    pub fn num_edges(&self) -> usize {
        self.endpoints.len()
    }

    pub fn endpoints(&self) -> &[[usize; 2]] {
        &self.endpoints
    }

    pub fn edge_costs(&self) -> &[f64] {
        &self.edge_costs
    }
}

/// Invalid input to the graph constructor.
#[derive(Debug)]
pub enum GraphError {
    LengthMismatch {
        num_edges: usize,
        num_costs: usize,
    },
    EndpointOutOfRange {
        edge_index: usize,
        endpoint: usize,
        num_nodes: usize,
    },
    InvalidCost {
        edge_index: usize,
        cost: f64,
    },
}

impl fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                num_edges,
                num_costs,
            } => write!(
                formatter,
                "received {num_edges} edges and {num_costs} costs"
            ),
            Self::EndpointOutOfRange {
                edge_index,
                endpoint,
                num_nodes,
            } => write!(
                formatter,
                "edge {edge_index} has endpoint {endpoint} outside the range 0..{num_nodes}"
            ),
            Self::InvalidCost { edge_index, cost } => write!(
                formatter,
                "edge {edge_index} has cost {cost}, which must be finite and nonnegative"
            ),
        }
    }
}

impl std::error::Error for GraphError {}

#[cfg(test)]
mod tests {
    use super::{Graph, GraphError};

    #[test]
    fn preserves_edge_order_and_isolated_vertices() {
        let graph = Graph::new(4, vec![[1, 0], [1, 0], [2, 2]], vec![3.0, 0.0, 1.0]).unwrap();

        assert_eq!(graph.num_nodes(), 4);
        assert_eq!(graph.endpoints(), &[[1, 0], [1, 0], [2, 2]]);
        assert_eq!(graph.edge_costs(), &[3.0, 0.0, 1.0]);
    }

    #[test]
    fn rejects_inconsistent_edge_data() {
        assert!(matches!(
            Graph::new(2, vec![[0, 1]], vec![]),
            Err(GraphError::LengthMismatch {
                num_edges: 1,
                num_costs: 0
            })
        ));
        assert!(matches!(
            Graph::new(2, vec![[0, 1], [1, 2]], vec![1.0, 1.0]),
            Err(GraphError::EndpointOutOfRange {
                edge_index: 1,
                endpoint: 2,
                num_nodes: 2
            })
        ));
        for cost in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                Graph::new(2, vec![[0, 1]], vec![cost]),
                Err(GraphError::InvalidCost { edge_index: 0, .. })
            ));
        }
    }

    #[test]
    fn canonicalizes_negative_zero_costs() {
        let graph = Graph::new(2, vec![[0, 1], [1, 0]], vec![-0.0, 2.5]).unwrap();
        assert_eq!(graph.edge_costs(), &[0.0, 2.5]);
        assert!(graph.edge_costs()[0].is_sign_positive());
    }
}
