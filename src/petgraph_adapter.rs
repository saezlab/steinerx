//! Optional boundary adapter between undirected `petgraph` graphs and [`crate::Graph`].
//!
//! Converts an undirected [`petgraph::Graph`] or [`petgraph::stable_graph::StableGraph`]
//! into an immutable [`PetgraphSnapshot`] that owns an [`Arc<Graph>`] alongside
//! dense-to-source `NodeIndex` / `EdgeIndex` mappings. Reverse node lookups work
//! without allocating buffers proportional to sparse `NodeIndex::index()` holes.

use std::fmt;
use std::sync::Arc;

use petgraph::{
    Directed, Undirected,
    graph::{DefaultIx, EdgeIndex, Graph as PetGraph, IndexType, NodeIndex},
    stable_graph::StableGraph,
    visit::{EdgeRef, IntoEdgeReferences},
};

use crate::{Arborescence, DiGraph, DirectedSolution, Forest, Graph, GraphError, Solution};

/// Error returned when mapping a [`Forest`] or [`Solution`] back through a [`PetgraphSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PetgraphMapError {
    /// The provided [`Forest`] or [`Solution`] was constructed on a different [`Graph`]
    /// than this [`PetgraphSnapshot`].
    GraphMismatch,
}

impl fmt::Display for PetgraphMapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GraphMismatch => {
                write!(
                    f,
                    "forest or solution does not belong to this PetgraphSnapshot"
                )
            }
        }
    }
}

impl std::error::Error for PetgraphMapError {}

/// Immutable snapshot of an undirected `petgraph` graph bound to a dense [`Graph`].
///
/// Dense vertex IDs `0..graph().num_nodes()` map to `node_indices()[i]` and dense
/// edge IDs `0..graph().num_edges()` map to `edge_indices()[e]`. Because `StableGraph`
/// can retain non-contiguous indices after deletions, `PetgraphSnapshot` stores the
/// surviving source `NodeIndex` values in strictly ascending index order so reverse
/// lookup (`dense_node`) runs in $O(1)$ for contiguous graphs and $O(\log |V|)$ for
/// sparse graphs with holes, using $O(|V|)$ memory regardless of hole span.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use petgraph::stable_graph::StableUnGraph;
/// use steinerx::{PetgraphSnapshot, steiner_tree};
///
/// let mut g = StableUnGraph::<&str, f64>::default();
/// let removed = g.add_node("deleted");
/// let a = g.add_node("A");
/// let b = g.add_node("B");
/// let c = g.add_node("C");
/// let e1 = g.add_edge(a, b, 1.0);
/// let e2 = g.add_edge(b, c, 1.5);
/// g.remove_node(removed);
///
/// let snap = PetgraphSnapshot::from_stable_graph(&g, |&cost| cost)?;
/// assert_eq!(snap.dense_node(removed), None);
///
/// let terminals = snap.map_terminals([a, c]).expect("surviving nodes");
/// let sol = steiner_tree(Arc::clone(snap.graph_arc()), &terminals)?;
/// let (nodes, mut edges) = snap.map_solution(&sol)?;
/// edges.sort_unstable();
/// assert_eq!(nodes, vec![a, b, c]);
/// assert_eq!(edges, vec![e1, e2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct PetgraphSnapshot<Ix: IndexType = DefaultIx> {
    graph: Arc<Graph>,
    node_indices: Vec<NodeIndex<Ix>>,
    edge_indices: Vec<EdgeIndex<Ix>>,
    is_contiguous: bool,
}

impl<Ix: IndexType> PetgraphSnapshot<Ix> {
    /// Converts an undirected [`petgraph::Graph`] into a [`PetgraphSnapshot`].
    ///
    /// Preserves isolated vertices, parallel edges, and self-loops. Edge costs are
    /// extracted via `edge_cost` and validated by [`Graph::new`].
    pub fn from_graph<N, E, F>(
        graph: &PetGraph<N, E, Undirected, Ix>,
        mut edge_cost: F,
    ) -> Result<Self, GraphError>
    where
        F: FnMut(&E) -> f64,
    {
        let node_indices: Vec<NodeIndex<Ix>> = graph.node_indices().collect();
        let num_nodes = node_indices.len();
        let mut edge_indices = Vec::with_capacity(graph.edge_count());
        let mut endpoints = Vec::with_capacity(graph.edge_count());
        let mut edge_costs = Vec::with_capacity(graph.edge_count());

        for edge in graph.edge_references() {
            edge_indices.push(edge.id());
            endpoints.push([edge.source().index(), edge.target().index()]);
            edge_costs.push(edge_cost(edge.weight()));
        }

        let dense = Arc::new(Graph::new(num_nodes, endpoints, edge_costs)?);
        let is_contiguous = is_strict_identity(&node_indices);
        Ok(Self {
            graph: dense,
            node_indices,
            edge_indices,
            is_contiguous,
        })
    }

    /// Converts an undirected [`petgraph::stable_graph::StableGraph`] into a
    /// [`PetgraphSnapshot`], compacting surviving vertices around deleted holes.
    ///
    /// Preserves isolated vertices, parallel edges, and self-loops. Edge costs are
    /// extracted via `edge_cost` and validated by [`Graph::new`].
    pub fn from_stable_graph<N, E, F>(
        graph: &StableGraph<N, E, Undirected, Ix>,
        mut edge_cost: F,
    ) -> Result<Self, GraphError>
    where
        F: FnMut(&E) -> f64,
    {
        let mut node_indices: Vec<NodeIndex<Ix>> = graph.node_indices().collect();
        if !is_strictly_ascending(&node_indices) {
            node_indices.sort_unstable_by_key(|node| node.index());
        }
        let is_contiguous = is_strict_identity(&node_indices);
        let num_nodes = node_indices.len();

        let mut edge_indices = Vec::with_capacity(graph.edge_count());
        let mut endpoints = Vec::with_capacity(graph.edge_count());
        let mut edge_costs = Vec::with_capacity(graph.edge_count());

        for edge in graph.edge_references() {
            let u = lookup_dense(&node_indices, is_contiguous, edge.source())
                .expect("stable graph edge source must exist in node_indices");
            let v = lookup_dense(&node_indices, is_contiguous, edge.target())
                .expect("stable graph edge target must exist in node_indices");
            edge_indices.push(edge.id());
            endpoints.push([u, v]);
            edge_costs.push(edge_cost(edge.weight()));
        }

        let dense = Arc::new(Graph::new(num_nodes, endpoints, edge_costs)?);
        Ok(Self {
            graph: dense,
            node_indices,
            edge_indices,
            is_contiguous,
        })
    }

    /// Returns the underlying dense [`Graph`].
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns the shared [`Arc<Graph>`] for passing to [`crate::Solver`],
    /// [`crate::BatchSolver`], or one-shot solve functions.
    pub fn graph_arc(&self) -> &Arc<Graph> {
        &self.graph
    }

    /// Dense-to-source vertex index mapping (`dense_node -> NodeIndex`).
    pub fn node_indices(&self) -> &[NodeIndex<Ix>] {
        &self.node_indices
    }

    /// Dense-to-source edge index mapping (`dense_edge -> EdgeIndex`).
    pub fn edge_indices(&self) -> &[EdgeIndex<Ix>] {
        &self.edge_indices
    }

    /// Looks up the source `NodeIndex` for a dense vertex ID.
    #[inline]
    pub fn source_node(&self, dense_node: usize) -> Option<NodeIndex<Ix>> {
        self.node_indices.get(dense_node).copied()
    }

    /// Looks up the source `EdgeIndex` for a dense edge ID.
    #[inline]
    pub fn source_edge(&self, dense_edge: usize) -> Option<EdgeIndex<Ix>> {
        self.edge_indices.get(dense_edge).copied()
    }

    /// Looks up the dense vertex ID corresponding to a source `NodeIndex`.
    ///
    /// Returns `None` if `source_node` was deleted or was not present in the snapshot.
    #[inline]
    pub fn dense_node(&self, source_node: NodeIndex<Ix>) -> Option<usize> {
        lookup_dense(&self.node_indices, self.is_contiguous, source_node)
    }

    /// Maps an iterable of source `NodeIndex` terminals into dense vertex IDs.
    ///
    /// Returns `None` if any `NodeIndex` is not present in this snapshot.
    pub fn map_terminals<I>(&self, terminals: I) -> Option<Vec<usize>>
    where
        I: IntoIterator<Item = NodeIndex<Ix>>,
    {
        let iter = terminals.into_iter();
        let mut out = Vec::with_capacity(iter.size_hint().0);
        for node in iter {
            out.push(self.dense_node(node)?);
        }
        Some(out)
    }

    /// Maps an iterable of `(NodeIndex, prize)` entries into dense `(usize, f64)` pairs
    /// suitable for [`crate::Solver::prize_collecting_tree_sparse`] and
    /// [`crate::Solver::prize_collecting_forest_sparse`].
    ///
    /// Returns `None` if any `NodeIndex` is not present in this snapshot.
    pub fn map_sparse_prizes<I>(&self, prizes: I) -> Option<Vec<(usize, f64)>>
    where
        I: IntoIterator<Item = (NodeIndex<Ix>, f64)>,
    {
        let iter = prizes.into_iter();
        let mut out = Vec::with_capacity(iter.size_hint().0);
        for (node, prize) in iter {
            out.push((self.dense_node(node)?, prize));
        }
        Some(out)
    }

    /// Maps the selected vertices of `forest` back to source `NodeIndex` values.
    ///
    /// # Errors
    ///
    /// Returns [`PetgraphMapError::GraphMismatch`] if `forest` was not built against
    /// this snapshot's [`Graph`].
    pub fn map_forest_nodes(
        &self,
        forest: &Forest,
    ) -> Result<Vec<NodeIndex<Ix>>, PetgraphMapError> {
        if !Arc::ptr_eq(&self.graph, forest.graph_arc()) {
            return Err(PetgraphMapError::GraphMismatch);
        }
        Ok(forest
            .node_indices()
            .iter()
            .map(|&dense| self.node_indices[dense])
            .collect())
    }

    /// Maps the selected edges of `forest` back to source `EdgeIndex` values.
    ///
    /// # Errors
    ///
    /// Returns [`PetgraphMapError::GraphMismatch`] if `forest` was not built against
    /// this snapshot's [`Graph`].
    pub fn map_forest_edges(
        &self,
        forest: &Forest,
    ) -> Result<Vec<EdgeIndex<Ix>>, PetgraphMapError> {
        if !Arc::ptr_eq(&self.graph, forest.graph_arc()) {
            return Err(PetgraphMapError::GraphMismatch);
        }
        Ok(forest
            .edge_indices()
            .iter()
            .map(|&dense| self.edge_indices[dense])
            .collect())
    }

    /// Maps both selected vertices and selected edges of `forest` back to source IDs.
    ///
    /// # Errors
    ///
    /// Returns [`PetgraphMapError::GraphMismatch`] if `forest` was not built against
    /// this snapshot's [`Graph`].
    #[allow(clippy::type_complexity)]
    pub fn map_forest(
        &self,
        forest: &Forest,
    ) -> Result<(Vec<NodeIndex<Ix>>, Vec<EdgeIndex<Ix>>), PetgraphMapError> {
        Ok((
            self.map_forest_nodes(forest)?,
            self.map_forest_edges(forest)?,
        ))
    }

    /// Maps the selected vertices of `solution` back to source `NodeIndex` values.
    ///
    /// # Errors
    ///
    /// Returns [`PetgraphMapError::GraphMismatch`] if `solution` was not solved on
    /// this snapshot's [`Graph`].
    pub fn map_solution_nodes(
        &self,
        solution: &Solution,
    ) -> Result<Vec<NodeIndex<Ix>>, PetgraphMapError> {
        self.map_forest_nodes(solution.forest())
    }

    /// Maps the selected edges of `solution` back to source `EdgeIndex` values.
    ///
    /// # Errors
    ///
    /// Returns [`PetgraphMapError::GraphMismatch`] if `solution` was not solved on
    /// this snapshot's [`Graph`].
    pub fn map_solution_edges(
        &self,
        solution: &Solution,
    ) -> Result<Vec<EdgeIndex<Ix>>, PetgraphMapError> {
        self.map_forest_edges(solution.forest())
    }

    /// Maps both selected vertices and selected edges of `solution` back to source IDs.
    ///
    /// # Errors
    ///
    /// Returns [`PetgraphMapError::GraphMismatch`] if `solution` was not solved on
    /// this snapshot's [`Graph`].
    #[allow(clippy::type_complexity)]
    pub fn map_solution(
        &self,
        solution: &Solution,
    ) -> Result<(Vec<NodeIndex<Ix>>, Vec<EdgeIndex<Ix>>), PetgraphMapError> {
        self.map_forest(solution.forest())
    }
}

/// Immutable snapshot of a directed `petgraph` graph bound to a dense [`DiGraph`].
///
/// Mirrors [`PetgraphSnapshot`] for directed [`petgraph::Graph`] and
/// [`petgraph::stable_graph::StableGraph`] instances, preserving isolated
/// vertices, parallel arcs, self-loops, and exact arc orientation.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
/// use petgraph::stable_graph::StableDiGraph;
/// use steinerx::{Orientation, PetgraphDiSnapshot, RootSpec, steiner_arborescence};
///
/// let mut g = StableDiGraph::<&str, f64>::default();
/// let deleted = g.add_node("deleted");
/// let r = g.add_node("R");
/// let a = g.add_node("A");
/// let b = g.add_node("B");
/// let e1 = g.add_edge(r, a, 1.0);
/// let e2 = g.add_edge(a, b, 1.5);
/// g.remove_node(deleted);
///
/// let snap = PetgraphDiSnapshot::from_stable_graph(&g, |&cost| cost)?;
/// assert_eq!(snap.dense_node(deleted), None);
///
/// let root = snap.dense_node(r).unwrap();
/// let terminals = snap.map_terminals([b]).unwrap();
/// let sol = steiner_arborescence(
///     Arc::clone(snap.graph_arc()),
///     terminals,
///     RootSpec::Fixed(root),
///     Orientation::Out,
/// )?;
/// let (nodes, edges) = snap.map_directed_solution(&sol)?;
/// assert_eq!(snap.source_node(sol.root()), Some(r));
/// assert_eq!(nodes, vec![r, a, b]);
/// assert_eq!(edges, vec![e1, e2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct PetgraphDiSnapshot<Ix: IndexType = DefaultIx> {
    graph: Arc<DiGraph>,
    node_indices: Vec<NodeIndex<Ix>>,
    edge_indices: Vec<EdgeIndex<Ix>>,
    is_contiguous: bool,
}

impl<Ix: IndexType> PetgraphDiSnapshot<Ix> {
    /// Converts a directed [`petgraph::Graph`] into a [`PetgraphDiSnapshot`].
    pub fn from_graph<N, E, F>(
        graph: &PetGraph<N, E, Directed, Ix>,
        mut edge_cost: F,
    ) -> Result<Self, GraphError>
    where
        F: FnMut(&E) -> f64,
    {
        let node_indices: Vec<NodeIndex<Ix>> = graph.node_indices().collect();
        let num_nodes = node_indices.len();
        let mut edge_indices = Vec::with_capacity(graph.edge_count());
        let mut endpoints = Vec::with_capacity(graph.edge_count());
        let mut edge_costs = Vec::with_capacity(graph.edge_count());

        for edge in graph.edge_references() {
            edge_indices.push(edge.id());
            endpoints.push([edge.source().index(), edge.target().index()]);
            edge_costs.push(edge_cost(edge.weight()));
        }

        let dense = Arc::new(DiGraph::new(num_nodes, endpoints, edge_costs)?);
        let is_contiguous = is_strict_identity(&node_indices);
        Ok(Self {
            graph: dense,
            node_indices,
            edge_indices,
            is_contiguous,
        })
    }

    /// Converts a directed [`petgraph::stable_graph::StableGraph`] into a
    /// [`PetgraphDiSnapshot`], compacting surviving vertices around deleted holes.
    pub fn from_stable_graph<N, E, F>(
        graph: &StableGraph<N, E, Directed, Ix>,
        mut edge_cost: F,
    ) -> Result<Self, GraphError>
    where
        F: FnMut(&E) -> f64,
    {
        let mut node_indices: Vec<NodeIndex<Ix>> = graph.node_indices().collect();
        if !is_strictly_ascending(&node_indices) {
            node_indices.sort_unstable_by_key(|node| node.index());
        }
        let is_contiguous = is_strict_identity(&node_indices);
        let num_nodes = node_indices.len();

        let mut edge_indices = Vec::with_capacity(graph.edge_count());
        let mut endpoints = Vec::with_capacity(graph.edge_count());
        let mut edge_costs = Vec::with_capacity(graph.edge_count());

        for edge in graph.edge_references() {
            let u = lookup_dense(&node_indices, is_contiguous, edge.source())
                .expect("stable digraph edge source must exist in node_indices");
            let v = lookup_dense(&node_indices, is_contiguous, edge.target())
                .expect("stable digraph edge target must exist in node_indices");
            edge_indices.push(edge.id());
            endpoints.push([u, v]);
            edge_costs.push(edge_cost(edge.weight()));
        }

        let dense = Arc::new(DiGraph::new(num_nodes, endpoints, edge_costs)?);
        Ok(Self {
            graph: dense,
            node_indices,
            edge_indices,
            is_contiguous,
        })
    }

    /// Returns the underlying dense [`DiGraph`].
    pub fn graph(&self) -> &DiGraph {
        &self.graph
    }

    /// Returns the shared [`Arc<DiGraph>`].
    pub fn graph_arc(&self) -> &Arc<DiGraph> {
        &self.graph
    }

    /// Dense-to-source vertex index mapping (`dense_node -> NodeIndex`).
    pub fn node_indices(&self) -> &[NodeIndex<Ix>] {
        &self.node_indices
    }

    /// Dense-to-source arc index mapping (`dense_arc -> EdgeIndex`).
    pub fn edge_indices(&self) -> &[EdgeIndex<Ix>] {
        &self.edge_indices
    }

    /// Looks up the source `NodeIndex` for a dense vertex ID.
    #[inline]
    pub fn source_node(&self, dense_node: usize) -> Option<NodeIndex<Ix>> {
        self.node_indices.get(dense_node).copied()
    }

    /// Looks up the source `EdgeIndex` for a dense arc ID.
    #[inline]
    pub fn source_edge(&self, dense_edge: usize) -> Option<EdgeIndex<Ix>> {
        self.edge_indices.get(dense_edge).copied()
    }

    /// Looks up the dense vertex ID corresponding to a source `NodeIndex`.
    #[inline]
    pub fn dense_node(&self, source_node: NodeIndex<Ix>) -> Option<usize> {
        lookup_dense(&self.node_indices, self.is_contiguous, source_node)
    }

    /// Maps an iterable of source `NodeIndex` terminals into dense vertex IDs.
    pub fn map_terminals<I>(&self, terminals: I) -> Option<Vec<usize>>
    where
        I: IntoIterator<Item = NodeIndex<Ix>>,
    {
        let iter = terminals.into_iter();
        let mut out = Vec::with_capacity(iter.size_hint().0);
        for node in iter {
            out.push(self.dense_node(node)?);
        }
        Some(out)
    }

    /// Maps an iterable of `(NodeIndex, prize)` entries into dense `(usize, f64)` pairs.
    pub fn map_sparse_prizes<I>(&self, prizes: I) -> Option<Vec<(usize, f64)>>
    where
        I: IntoIterator<Item = (NodeIndex<Ix>, f64)>,
    {
        let iter = prizes.into_iter();
        let mut out = Vec::with_capacity(iter.size_hint().0);
        for (node, prize) in iter {
            out.push((self.dense_node(node)?, prize));
        }
        Some(out)
    }

    /// Maps the selected vertices of `arborescence` back to source `NodeIndex` values.
    pub fn map_arborescence_nodes(
        &self,
        arborescence: &Arborescence,
    ) -> Result<Vec<NodeIndex<Ix>>, PetgraphMapError> {
        if !Arc::ptr_eq(&self.graph, arborescence.graph_arc()) {
            return Err(PetgraphMapError::GraphMismatch);
        }
        Ok(arborescence
            .node_indices()
            .iter()
            .map(|&dense| self.node_indices[dense])
            .collect())
    }

    /// Maps the selected arcs of `arborescence` back to source `EdgeIndex` values.
    pub fn map_arborescence_edges(
        &self,
        arborescence: &Arborescence,
    ) -> Result<Vec<EdgeIndex<Ix>>, PetgraphMapError> {
        if !Arc::ptr_eq(&self.graph, arborescence.graph_arc()) {
            return Err(PetgraphMapError::GraphMismatch);
        }
        Ok(arborescence
            .edge_indices()
            .iter()
            .map(|&dense| self.edge_indices[dense])
            .collect())
    }

    /// Maps both selected vertices and selected arcs of `arborescence` back to source IDs.
    #[allow(clippy::type_complexity)]
    pub fn map_arborescence(
        &self,
        arborescence: &Arborescence,
    ) -> Result<(Vec<NodeIndex<Ix>>, Vec<EdgeIndex<Ix>>), PetgraphMapError> {
        Ok((
            self.map_arborescence_nodes(arborescence)?,
            self.map_arborescence_edges(arborescence)?,
        ))
    }

    /// Maps the selected vertices of `solution` back to source `NodeIndex` values.
    pub fn map_directed_solution_nodes(
        &self,
        solution: &DirectedSolution,
    ) -> Result<Vec<NodeIndex<Ix>>, PetgraphMapError> {
        self.map_arborescence_nodes(solution.arborescence())
    }

    /// Maps the selected arcs of `solution` back to source `EdgeIndex` values.
    pub fn map_directed_solution_edges(
        &self,
        solution: &DirectedSolution,
    ) -> Result<Vec<EdgeIndex<Ix>>, PetgraphMapError> {
        self.map_arborescence_edges(solution.arborescence())
    }

    /// Maps both selected vertices and selected arcs of `solution` back to source IDs.
    #[allow(clippy::type_complexity)]
    pub fn map_directed_solution(
        &self,
        solution: &DirectedSolution,
    ) -> Result<(Vec<NodeIndex<Ix>>, Vec<EdgeIndex<Ix>>), PetgraphMapError> {
        self.map_arborescence(solution.arborescence())
    }
}

#[inline]
fn is_strictly_ascending<Ix: IndexType>(nodes: &[NodeIndex<Ix>]) -> bool {
    nodes
        .windows(2)
        .all(|pair| pair[0].index() < pair[1].index())
}

#[inline]
fn is_strict_identity<Ix: IndexType>(nodes: &[NodeIndex<Ix>]) -> bool {
    match nodes.last() {
        None => true,
        Some(last) => is_strictly_ascending(nodes) && last.index() + 1 == nodes.len(),
    }
}

#[inline]
fn lookup_dense<Ix: IndexType>(
    nodes: &[NodeIndex<Ix>],
    is_contiguous: bool,
    source_node: NodeIndex<Ix>,
) -> Option<usize> {
    let raw = source_node.index();
    if is_contiguous {
        if raw < nodes.len() { Some(raw) } else { None }
    } else {
        nodes.binary_search_by_key(&raw, |node| node.index()).ok()
    }
}
