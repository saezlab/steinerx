use std::{fmt, sync::OnceLock};

pub(crate) trait CsrInt: Copy {
    const ZERO: Self;
    fn from_usize(v: usize) -> Self;
    fn to_usize(self) -> usize;
    fn add_one(self) -> Self;
    fn wrapping_add(self, rhs: Self) -> Self;
}

/// Crate-internal read-only adjacency view shared by [`Graph`] and oriented
/// [`crate::DiGraph`] views so [`crate::shortest_path::DijkstraWorkspace`]
/// serves both undirected and directed graphs without code duplication.
pub(crate) trait Adjacency {
    fn num_nodes(&self) -> usize;
    fn edge_costs(&self) -> &[f64];
    fn for_each_incident(&self, node: usize, f: impl FnMut(usize, usize));
}

impl CsrInt for u32 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn from_usize(v: usize) -> Self {
        v as u32
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
    #[inline(always)]
    fn add_one(self) -> Self {
        self + 1
    }
    #[inline(always)]
    fn wrapping_add(self, rhs: Self) -> Self {
        self + rhs
    }
}

impl CsrInt for usize {
    const ZERO: Self = 0;
    #[inline(always)]
    fn from_usize(v: usize) -> Self {
        v
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self
    }
    #[inline(always)]
    fn add_one(self) -> Self {
        self + 1
    }
    #[inline(always)]
    fn wrapping_add(self, rhs: Self) -> Self {
        self + rhs
    }
}

fn build_csr_parts<T: CsrInt>(num_nodes: usize, endpoints: &[[usize; 2]]) -> (Vec<T>, Vec<T>) {
    let mut offsets = vec![T::ZERO; num_nodes + 1];
    for &[u, v] in endpoints {
        if u != v {
            offsets[u + 1] = offsets[u + 1].add_one();
            offsets[v + 1] = offsets[v + 1].add_one();
        }
    }
    for i in 1..offsets.len() {
        offsets[i] = offsets[i].wrapping_add(offsets[i - 1]);
    }
    let total = offsets[num_nodes].to_usize();
    let mut parts = vec![T::ZERO; total];
    let mut next = offsets[..num_nodes].to_vec();
    for (edge_index, &[u, v]) in endpoints.iter().enumerate() {
        if u != v {
            let u_part = T::from_usize(2 * edge_index);
            let u_slot = next[u].to_usize();
            parts[u_slot] = u_part;
            next[u] = next[u].add_one();

            let v_slot = next[v].to_usize();
            parts[v_slot] = u_part.add_one();
            next[v] = next[v].add_one();
        }
    }
    (offsets, parts)
}

/// Compressed sparse row index of incident half-edge IDs (`2 * edge_index + side`),
/// skipping self-loops and preserving original input edge order per vertex.
#[derive(Debug)]
pub(crate) enum IncidentParts {
    U32 {
        offsets: Vec<u32>,
        parts: Vec<u32>,
    },
    Usize {
        offsets: Vec<usize>,
        parts: Vec<usize>,
    },
}

impl IncidentParts {
    fn build(num_nodes: usize, endpoints: &[[usize; 2]]) -> Self {
        if endpoints
            .len()
            .checked_mul(2)
            .is_some_and(|n| n <= u32::MAX as usize)
        {
            let (offsets, parts) = build_csr_parts::<u32>(num_nodes, endpoints);
            Self::U32 { offsets, parts }
        } else {
            let (offsets, parts) = build_csr_parts::<usize>(num_nodes, endpoints);
            Self::Usize { offsets, parts }
        }
    }

    #[inline]
    pub(crate) fn for_each_part(&self, node: usize, mut f: impl FnMut(usize)) {
        match self {
            Self::U32 { offsets, parts } => {
                let start = offsets[node] as usize;
                let end = offsets[node + 1] as usize;
                for &part in &parts[start..end] {
                    f(part as usize);
                }
            }
            Self::Usize { offsets, parts } => {
                let start = offsets[node];
                let end = offsets[node + 1];
                for &part in &parts[start..end] {
                    f(part);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn degree(&self, node: usize) -> usize {
        match self {
            Self::U32 { offsets, .. } => (offsets[node + 1] - offsets[node]) as usize,
            Self::Usize { offsets, .. } => offsets[node + 1] - offsets[node],
        }
    }
}

/// A weighted undirected graph with dense vertex IDs `0..num_nodes`.
///
/// # Behavioral Contracts
///
/// - **Vertex & edge IDs**: Vertices are densely indexed `0..num_nodes`
///   (including isolated vertices). Each edge's stable ID is its `0..num_edges`
///   position in the input `endpoints` and `edge_costs` vectors.
/// - **Parallel edges & self-loops**: Parallel edges and self-loops are
///   accepted and retain their distinct original edge IDs. Self-loops are
///   ignored during shortest-path and moat-growth incidence traversal.
/// - **Edge costs**: Every edge cost must be finite and nonnegative (`>= 0.0`).
///   Negative zero (`-0.0`) is canonicalized to `+0.0`.
/// - **Instance identity**: Workspaces, forests, and problems validate graph
///   membership by [`std::sync::Arc::ptr_eq`] on the shared `Arc<Graph>`
///   instance rather than structural equality.
///
/// # Examples
///
/// ```
/// use steinerx::Graph;
///
/// let graph = Graph::new(
///     4,
///     vec![[0, 1], [1, 2], [0, 1], [3, 3]],
///     vec![2.5, 1.0, 0.5, 0.0],
/// )?;
/// assert_eq!(graph.num_nodes(), 4);
/// assert_eq!(graph.num_edges(), 4);
/// assert_eq!(graph.endpoints()[2], [0, 1]);
/// assert_eq!(graph.edge_costs()[2], 0.5);
/// # Ok::<(), steinerx::GraphError>(())
/// ```
#[derive(Debug)]
pub struct Graph {
    num_nodes: usize,
    endpoints: Vec<[usize; 2]>,
    edge_costs: Vec<f64>,
    incident_parts: OnceLock<IncidentParts>,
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
            incident_parts: OnceLock::new(),
        })
    }

    /// Returns the number of vertices (`0..num_nodes`), including isolated vertices.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the number of edges (`0..num_edges`), including parallel edges and self-loops.
    pub fn num_edges(&self) -> usize {
        self.endpoints.len()
    }

    /// Returns the undirected `[u, v]` endpoint pairs indexed by original edge ID.
    pub fn endpoints(&self) -> &[[usize; 2]] {
        &self.endpoints
    }

    /// Returns the finite, nonnegative edge costs indexed by original edge ID.
    pub fn edge_costs(&self) -> &[f64] {
        &self.edge_costs
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn edge_endpoints(&self, edge: usize) -> [usize; 2] {
        self.endpoints[edge]
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn edge_cost(&self, edge: usize) -> f64 {
        self.edge_costs[edge]
    }

    /// Returns the number of non-self-loop edges incident to `node` using the
    /// lazily built CSR incidence index.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn degree(&self, node: usize) -> usize {
        self.incident_parts().degree(node)
    }

    /// Visits every non-self-loop edge incident to `node` in input order as
    /// `(edge_index, neighbor_node)`.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn for_each_incident(&self, node: usize, mut f: impl FnMut(usize, usize)) {
        let endpoints = &self.endpoints;
        self.incident_parts().for_each_part(node, |part| {
            let edge_index = part >> 1;
            let neighbor = endpoints[edge_index][(part ^ 1) & 1];
            f(edge_index, neighbor);
        });
    }

    /// Lazily constructs and returns the CSR incident edge-part index for this graph.
    pub(crate) fn incident_parts(&self) -> &IncidentParts {
        self.incident_parts
            .get_or_init(|| IncidentParts::build(self.num_nodes, &self.endpoints))
    }

    /// Returns whether the CSR incident edge-part index has already been initialized.
    #[cfg(test)]
    pub(crate) fn has_incident_parts(&self) -> bool {
        self.incident_parts.get().is_some()
    }
}

impl Adjacency for Graph {
    #[inline]
    fn num_nodes(&self) -> usize {
        Graph::num_nodes(self)
    }

    #[inline]
    fn edge_costs(&self) -> &[f64] {
        Graph::edge_costs(self)
    }

    #[inline]
    fn for_each_incident(&self, node: usize, f: impl FnMut(usize, usize)) {
        Graph::for_each_incident(self, node, f);
    }
}

impl<A: Adjacency> Adjacency for std::sync::Arc<A> {
    #[inline]
    fn num_nodes(&self) -> usize {
        (**self).num_nodes()
    }

    #[inline]
    fn edge_costs(&self) -> &[f64] {
        (**self).edge_costs()
    }

    #[inline]
    fn for_each_incident(&self, node: usize, f: impl FnMut(usize, usize)) {
        (**self).for_each_incident(node, f);
    }
}

/// Invalid input to [`Graph::new`].
#[non_exhaustive]
#[derive(Debug)]
pub enum GraphError {
    /// `endpoints` and `edge_costs` had different lengths.
    LengthMismatch {
        /// Number of endpoint pairs supplied.
        num_edges: usize,
        /// Number of edge costs supplied.
        num_costs: usize,
    },
    /// An edge referenced a vertex ID outside `0..num_nodes`.
    EndpointOutOfRange {
        /// Original index of the invalid edge.
        edge_index: usize,
        /// Out-of-range vertex ID.
        endpoint: usize,
        /// Total number of vertices in the graph.
        num_nodes: usize,
    },
    /// An edge cost was negative, `NaN`, or infinite.
    InvalidCost {
        /// Original index of the edge with an invalid cost.
        edge_index: usize,
        /// Invalid edge cost value.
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

    #[test]
    fn lazily_builds_csr_preserving_order_and_skipping_self_loops() {
        let graph = Graph::new(
            4,
            vec![[1, 0], [2, 2], [1, 0], [0, 3]],
            vec![3.0, 1.0, 2.0, 4.0],
        )
        .unwrap();
        assert!(!graph.has_incident_parts());

        let csr = graph.incident_parts();
        assert!(graph.has_incident_parts());

        let collect = |node| {
            let mut out = Vec::new();
            csr.for_each_part(node, |p| out.push(p));
            assert_eq!(out.len(), csr.degree(node));
            out
        };

        // Edge 0: [1, 0] -> parts 0 (at 1), 1 (at 0)
        // Edge 1: [2, 2] -> self-loop skipped
        // Edge 2: [1, 0] -> parts 4 (at 1), 5 (at 0)
        // Edge 3: [0, 3] -> parts 6 (at 0), 7 (at 3)
        assert_eq!(collect(0), vec![1, 5, 6]);
        assert_eq!(collect(1), vec![0, 4]);
        assert_eq!(collect(2), Vec::<usize>::new());
        assert_eq!(collect(3), vec![7]);

        let collect_incident = |node| {
            let mut out = Vec::new();
            graph.for_each_incident(node, |edge, neighbor| out.push((edge, neighbor)));
            assert_eq!(out.len(), graph.degree(node));
            out
        };
        assert_eq!(collect_incident(0), vec![(0, 1), (2, 1), (3, 3)]);
        assert_eq!(collect_incident(1), vec![(0, 0), (2, 0)]);
        assert_eq!(collect_incident(2), Vec::<(usize, usize)>::new());
        assert_eq!(collect_incident(3), vec![(3, 0)]);
        assert_eq!(graph.edge_endpoints(3), [0, 3]);
        assert_eq!(graph.edge_cost(3), 4.0);
    }
}
