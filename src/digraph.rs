use std::sync::OnceLock;

use crate::graph::{Adjacency, CsrInt, Graph, GraphError};

/// Traversal and arborescence orientation on a [`DiGraph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Orientation {
    /// Out-arborescence / forward traversal: arcs point away from the root (`u -> v`).
    #[default]
    Out,
    /// In-arborescence / reverse traversal: arcs point toward the root (`u -> v`,
    /// traversed backward from the root).
    In,
}

impl Orientation {
    /// Returns the opposite orientation (`Out <-> In`).
    #[inline]
    pub const fn reversed(self) -> Self {
        match self {
            Self::Out => Self::In,
            Self::In => Self::Out,
        }
    }
}

fn build_directed_csr<T: CsrInt>(
    num_nodes: usize,
    endpoints: &[[usize; 2]],
    key_side: usize,
) -> (Vec<T>, Vec<T>) {
    let mut offsets = vec![T::ZERO; num_nodes + 1];
    for &[u, v] in endpoints {
        if u != v {
            let key = if key_side == 0 { u } else { v };
            offsets[key + 1] = offsets[key + 1].add_one();
        }
    }
    for i in 1..offsets.len() {
        offsets[i] = offsets[i].wrapping_add(offsets[i - 1]);
    }
    let total = offsets[num_nodes].to_usize();
    let mut arcs = vec![T::ZERO; total];
    let mut next = offsets[..num_nodes].to_vec();
    for (arc_index, &[u, v]) in endpoints.iter().enumerate() {
        if u != v {
            let key = if key_side == 0 { u } else { v };
            let slot = next[key].to_usize();
            arcs[slot] = T::from_usize(arc_index);
            next[key] = next[key].add_one();
        }
    }
    (offsets, arcs)
}

/// Compressed sparse row index of directed arc IDs (`0..m`) incident to each vertex,
/// skipping self-loops and preserving original input arc order per vertex.
#[derive(Debug)]
pub(crate) enum DirectedCsr {
    U32 {
        offsets: Vec<u32>,
        arcs: Vec<u32>,
    },
    Usize {
        offsets: Vec<usize>,
        arcs: Vec<usize>,
    },
}

impl DirectedCsr {
    fn build(num_nodes: usize, endpoints: &[[usize; 2]], key_side: usize) -> Self {
        if endpoints.len() <= u32::MAX as usize {
            let (offsets, arcs) = build_directed_csr::<u32>(num_nodes, endpoints, key_side);
            Self::U32 { offsets, arcs }
        } else {
            let (offsets, arcs) = build_directed_csr::<usize>(num_nodes, endpoints, key_side);
            Self::Usize { offsets, arcs }
        }
    }

    #[inline]
    pub(crate) fn for_each_arc(&self, node: usize, mut f: impl FnMut(usize)) {
        match self {
            Self::U32 { offsets, arcs } => {
                let start = offsets[node] as usize;
                let end = offsets[node + 1] as usize;
                for &arc in &arcs[start..end] {
                    f(arc as usize);
                }
            }
            Self::Usize { offsets, arcs } => {
                let start = offsets[node];
                let end = offsets[node + 1];
                for &arc in &arcs[start..end] {
                    f(arc);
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

/// A weighted directed multigraph with dense vertex IDs `0..num_nodes`.
///
/// # Behavioral Contracts
///
/// - **Vertex & arc IDs**: Vertices are densely indexed `0..num_nodes`
///   (including isolated vertices). Each directed arc `[u, v]` (`u -> v`) has
///   stable ID `0..num_edges` matching its input position in `endpoints` and
///   `edge_costs`.
/// - **Parallel arcs & self-loops**: Parallel arcs and self-loops are accepted
///   and retain their distinct original arc IDs. Self-loops are skipped in CSR
///   adjacency traversal and rejected in validated [`crate::Arborescence`]
///   selections.
/// - **Arc costs**: Every arc cost must be finite and nonnegative (`>= 0.0`).
///   Negative zero (`-0.0`) is canonicalized to `+0.0`.
/// - **Lazy dual-CSR**: Forward (`out`) and reverse (`in`) CSR incidence tables
///   are built lazily on first use with `u32` storage when `num_edges <= u32::MAX`
///   and reused across repeated queries and parallel workers.
/// - **Instance identity**: Workspaces, arborescences, and problems validate
///   graph membership by [`std::sync::Arc::ptr_eq`] on the shared
///   `Arc<DiGraph>` instance rather than structural equality.
///
/// # Examples
///
/// ```
/// use steinerx::DiGraph;
///
/// let digraph = DiGraph::new(
///     3,
///     vec![[0, 1], [1, 2], [0, 2]],
///     vec![1.0, 2.0, 4.0],
/// )?;
/// assert_eq!(digraph.num_nodes(), 3);
/// assert_eq!(digraph.num_edges(), 3);
/// assert_eq!(digraph.out_degree(0), 2);
/// assert_eq!(digraph.in_degree(2), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct DiGraph {
    num_nodes: usize,
    endpoints: Vec<[usize; 2]>,
    edge_costs: Vec<f64>,
    out_arcs: OnceLock<DirectedCsr>,
    in_arcs: OnceLock<DirectedCsr>,
}

impl DiGraph {
    /// Creates an immutable weighted directed multigraph from arc endpoints
    /// `[u, v]` (`u -> v`) and nonnegative finite costs.
    ///
    /// Returns [`GraphError`] if `endpoints.len() != edge_costs.len()`, if any
    /// endpoint is outside `0..num_nodes`, or if any arc cost is negative,
    /// `NaN`, or infinite.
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
        for (edge_index, (&[u, v], cost)) in endpoints.iter().zip(edge_costs.iter_mut()).enumerate()
        {
            if u >= num_nodes {
                return Err(GraphError::EndpointOutOfRange {
                    edge_index,
                    endpoint: u,
                    num_nodes,
                });
            }
            if v >= num_nodes {
                return Err(GraphError::EndpointOutOfRange {
                    edge_index,
                    endpoint: v,
                    num_nodes,
                });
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
            out_arcs: OnceLock::new(),
            in_arcs: OnceLock::new(),
        })
    }

    /// Expands an undirected [`Graph`] into an equivalent [`DiGraph`] together
    /// with a mapping from each directed arc ID back to its source undirected
    /// edge ID.
    ///
    /// Each non-self-loop undirected edge `e = [u, v]` produces two opposite
    /// arcs `[u, v]` and `[v, u]` with the same cost, both mapped to `e`. Each
    /// self-loop `[u, u]` produces one arc `[u, u]` mapped to `e`.
    pub fn from_undirected(graph: &Graph) -> (Self, Vec<usize>) {
        let num_nodes = graph.num_nodes();
        let src_endpoints = graph.endpoints();
        let src_costs = graph.edge_costs();

        let cap = src_endpoints.len().saturating_mul(2);
        let mut endpoints = Vec::with_capacity(cap);
        let mut edge_costs = Vec::with_capacity(cap);
        let mut source_edge_ids = Vec::with_capacity(cap);

        for (edge_index, (&[u, v], &cost)) in src_endpoints.iter().zip(src_costs.iter()).enumerate()
        {
            endpoints.push([u, v]);
            edge_costs.push(cost);
            source_edge_ids.push(edge_index);
            if u != v {
                endpoints.push([v, u]);
                edge_costs.push(cost);
                source_edge_ids.push(edge_index);
            }
        }

        let digraph = Self {
            num_nodes,
            endpoints,
            edge_costs,
            out_arcs: OnceLock::new(),
            in_arcs: OnceLock::new(),
        };
        (digraph, source_edge_ids)
    }

    /// Returns the number of vertices (`0..num_nodes`).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the number of directed arcs (`0..num_edges`).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.endpoints.len()
    }

    /// Returns the directed arc endpoint pairs `[u, v]` (`u -> v`) in input order.
    #[inline]
    pub fn endpoints(&self) -> &[[usize; 2]] {
        &self.endpoints
    }

    /// Returns the canonicalized arc costs aligned with [`DiGraph::endpoints`].
    #[inline]
    pub fn edge_costs(&self) -> &[f64] {
        &self.edge_costs
    }

    /// Returns `[u, v]` (`u -> v`) for arc `edge`.
    ///
    /// # Panics
    ///
    /// Panics if `edge >= self.num_edges()`.
    #[inline]
    pub fn edge_endpoints(&self, edge: usize) -> [usize; 2] {
        self.endpoints[edge]
    }

    /// Returns the canonicalized cost for arc `edge`.
    ///
    /// # Panics
    ///
    /// Panics if `edge >= self.num_edges()`.
    #[inline]
    pub fn edge_cost(&self, edge: usize) -> f64 {
        self.edge_costs[edge]
    }

    /// Returns the number of non-self-loop outgoing arcs leaving `node`.
    ///
    /// # Panics
    ///
    /// Panics if `node >= self.num_nodes()`.
    #[inline]
    pub fn out_degree(&self, node: usize) -> usize {
        self.out_arcs().degree(node)
    }

    /// Returns the number of non-self-loop incoming arcs entering `node`.
    ///
    /// # Panics
    ///
    /// Panics if `node >= self.num_nodes()`.
    #[inline]
    pub fn in_degree(&self, node: usize) -> usize {
        self.in_arcs().degree(node)
    }

    /// Returns the non-self-loop out-degree of every vertex (`0..num_nodes`).
    ///
    /// Reads directly from the forward CSR index in `O(num_nodes)` when already
    /// initialized; otherwise computes out-degrees in a single pass over
    /// [`DiGraph::endpoints`] without triggering CSR allocation.
    pub fn out_degrees(&self) -> Vec<usize> {
        if let Some(csr) = self.out_arcs.get() {
            (0..self.num_nodes).map(|u| csr.degree(u)).collect()
        } else {
            let mut deg = vec![0usize; self.num_nodes];
            for &[u, v] in &self.endpoints {
                if u != v {
                    deg[u] += 1;
                }
            }
            deg
        }
    }

    /// Returns the non-self-loop in-degree of every vertex (`0..num_nodes`).
    ///
    /// Reads directly from the reverse CSR index in `O(num_nodes)` when already
    /// initialized; otherwise computes in-degrees in a single pass over
    /// [`DiGraph::endpoints`] without triggering CSR allocation.
    pub fn in_degrees(&self) -> Vec<usize> {
        if let Some(csr) = self.in_arcs.get() {
            (0..self.num_nodes).map(|u| csr.degree(u)).collect()
        } else {
            let mut deg = vec![0usize; self.num_nodes];
            for &[u, v] in &self.endpoints {
                if u != v {
                    deg[v] += 1;
                }
            }
            deg
        }
    }

    /// Visits every non-self-loop outgoing arc `(arc_index, head)` leaving `node`
    /// in original input order.
    #[inline]
    pub(crate) fn for_each_out(&self, node: usize, mut f: impl FnMut(usize, usize)) {
        let endpoints = &self.endpoints;
        self.out_arcs().for_each_arc(node, |arc_index| {
            f(arc_index, endpoints[arc_index][1]);
        });
    }

    /// Visits every non-self-loop incoming arc `(arc_index, tail)` entering `node`
    /// in original input order.
    #[inline]
    pub(crate) fn for_each_in(&self, node: usize, mut f: impl FnMut(usize, usize)) {
        let endpoints = &self.endpoints;
        self.in_arcs().for_each_arc(node, |arc_index| {
            f(arc_index, endpoints[arc_index][0]);
        });
    }

    /// Visits every non-self-loop arc leaving `node` in the forward traversal
    /// direction for `orientation` (`out` for [`Orientation::Out`], `in` for
    /// [`Orientation::In`]).
    #[inline]
    pub(crate) fn for_each_forward(
        &self,
        orientation: Orientation,
        node: usize,
        f: impl FnMut(usize, usize),
    ) {
        match orientation {
            Orientation::Out => self.for_each_out(node, f),
            Orientation::In => self.for_each_in(node, f),
        }
    }

    /// Visits every non-self-loop arc entering `node` in the reverse traversal
    /// direction for `orientation` (`in` for [`Orientation::Out`], `out` for
    /// [`Orientation::In`]).
    #[inline]
    pub(crate) fn for_each_backward(
        &self,
        orientation: Orientation,
        node: usize,
        f: impl FnMut(usize, usize),
    ) {
        match orientation {
            Orientation::Out => self.for_each_in(node, f),
            Orientation::In => self.for_each_out(node, f),
        }
    }

    /// Returns the oriented `(parent, child)` endpoints of `arc_index`:
    /// `[u, v]` for [`Orientation::Out`] and `[v, u]` for [`Orientation::In`].
    #[inline]
    pub(crate) fn oriented_endpoints(
        &self,
        orientation: Orientation,
        arc_index: usize,
    ) -> [usize; 2] {
        let [u, v] = self.endpoints[arc_index];
        match orientation {
            Orientation::Out => [u, v],
            Orientation::In => [v, u],
        }
    }

    /// Returns a forward (`out`) [`Adjacency`] view over this digraph.
    #[inline]
    pub(crate) fn out_view(&self) -> DiGraphOutView<'_> {
        DiGraphOutView(self)
    }

    /// Returns a reverse (`in`) [`Adjacency`] view over this digraph.
    #[inline]
    pub(crate) fn in_view(&self) -> DiGraphInView<'_> {
        DiGraphInView(self)
    }

    /// Lazily constructs and returns the forward (`out`) CSR index.
    pub(crate) fn out_arcs(&self) -> &DirectedCsr {
        self.out_arcs
            .get_or_init(|| DirectedCsr::build(self.num_nodes, &self.endpoints, 0))
    }

    /// Lazily constructs and returns the reverse (`in`) CSR index.
    pub(crate) fn in_arcs(&self) -> &DirectedCsr {
        self.in_arcs
            .get_or_init(|| DirectedCsr::build(self.num_nodes, &self.endpoints, 1))
    }

    #[cfg(test)]
    pub(crate) fn has_out_arcs(&self) -> bool {
        self.out_arcs.get().is_some()
    }

    #[cfg(test)]
    pub(crate) fn has_in_arcs(&self) -> bool {
        self.in_arcs.get().is_some()
    }
}

/// Forward (`out`) adjacency view over a [`DiGraph`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DiGraphOutView<'a>(&'a DiGraph);

impl Adjacency for DiGraphOutView<'_> {
    #[inline]
    fn num_nodes(&self) -> usize {
        self.0.num_nodes()
    }

    #[inline]
    fn edge_costs(&self) -> &[f64] {
        self.0.edge_costs()
    }

    #[inline]
    fn for_each_incident(&self, node: usize, f: impl FnMut(usize, usize)) {
        self.0.for_each_out(node, f);
    }
}

/// Reverse (`in`) adjacency view over a [`DiGraph`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DiGraphInView<'a>(&'a DiGraph);

impl Adjacency for DiGraphInView<'_> {
    #[inline]
    fn num_nodes(&self) -> usize {
        self.0.num_nodes()
    }

    #[inline]
    fn edge_costs(&self) -> &[f64] {
        self.0.edge_costs()
    }

    #[inline]
    fn for_each_incident(&self, node: usize, f: impl FnMut(usize, usize)) {
        self.0.for_each_in(node, f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_inputs_and_canonicalizes_negative_zero() {
        let g = DiGraph::new(
            4,
            vec![[0, 1], [1, 2], [0, 1], [2, 2]],
            vec![-0.0, 2.5, 1.0, 0.0],
        )
        .unwrap();
        assert_eq!(g.num_nodes(), 4);
        assert_eq!(g.num_edges(), 4);
        assert!(g.edge_cost(0).is_sign_positive());
        assert_eq!(g.edge_cost(0), 0.0);
        assert!(!g.has_out_arcs());
        assert!(!g.has_in_arcs());
        // Bulk degree vectors skip self-loops and avoid forcing CSR allocation.
        assert_eq!(g.out_degrees(), vec![2, 1, 0, 0]);
        assert_eq!(g.in_degrees(), vec![0, 2, 1, 0]);
        assert!(!g.has_out_arcs());
        assert!(!g.has_in_arcs());

        // Lazy CSR skips self-loops and preserves parallel arc input order.
        let mut out_0 = Vec::new();
        g.for_each_out(0, |e, v| out_0.push((e, v)));
        assert_eq!(out_0, vec![(0, 1), (2, 1)]);
        assert!(g.has_out_arcs());
        assert!(!g.has_in_arcs());
        assert_eq!(g.out_degree(2), 0); // self-loop excluded from CSR
        assert_eq!(g.out_degree(3), 0); // isolated vertex
        assert_eq!(g.out_degrees(), vec![2, 1, 0, 0]);

        let mut in_1 = Vec::new();
        g.for_each_in(1, |e, u| in_1.push((e, u)));
        assert_eq!(in_1, vec![(0, 0), (2, 0)]);
        assert!(g.has_in_arcs());
        assert_eq!(g.in_degree(2), 1);
        assert_eq!(g.in_degree(0), 0);
        assert_eq!(g.in_degrees(), vec![0, 2, 1, 0]);
    }

    #[test]
    fn rejects_invalid_digraph_inputs() {
        assert!(matches!(
            DiGraph::new(2, vec![[0, 1]], vec![]),
            Err(GraphError::LengthMismatch {
                num_edges: 1,
                num_costs: 0
            })
        ));
        assert!(matches!(
            DiGraph::new(2, vec![[2, 0]], vec![1.0]),
            Err(GraphError::EndpointOutOfRange {
                edge_index: 0,
                endpoint: 2,
                num_nodes: 2
            })
        ));
        assert!(matches!(
            DiGraph::new(2, vec![[0, 2]], vec![1.0]),
            Err(GraphError::EndpointOutOfRange {
                edge_index: 0,
                endpoint: 2,
                num_nodes: 2
            })
        ));
        assert!(matches!(
            DiGraph::new(2, vec![[0, 1]], vec![-1.0]),
            Err(GraphError::InvalidCost { edge_index: 0, .. })
        ));
        assert!(matches!(
            DiGraph::new(2, vec![[0, 1]], vec![f64::NAN]),
            Err(GraphError::InvalidCost { edge_index: 0, .. })
        ));
        assert!(matches!(
            DiGraph::new(2, vec![[0, 1]], vec![f64::INFINITY]),
            Err(GraphError::InvalidCost { edge_index: 0, .. })
        ));
    }

    #[test]
    fn from_undirected_expands_edges_and_tracks_source_ids() {
        let g = Graph::new(3, vec![[0, 1], [1, 1], [1, 2]], vec![1.5, 0.0, 2.0]).unwrap();
        let (dg, src) = DiGraph::from_undirected(&g);
        assert_eq!(dg.num_nodes(), 3);
        assert_eq!(dg.endpoints(), &[[0, 1], [1, 0], [1, 1], [1, 2], [2, 1]]);
        assert_eq!(dg.edge_costs(), &[1.5, 1.5, 0.0, 2.0, 2.0]);
        assert_eq!(src, vec![0, 0, 1, 2, 2]);
        assert_eq!(dg.out_degree(1), 2);
        assert_eq!(dg.in_degree(1), 2);
    }

    #[test]
    fn orientation_reverses_symmetrically() {
        assert_eq!(Orientation::default(), Orientation::Out);
        assert_eq!(Orientation::Out.reversed(), Orientation::In);
        assert_eq!(Orientation::In.reversed(), Orientation::Out);
    }
}
