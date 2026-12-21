use std::{fmt, sync::Arc};

use crate::{DiGraph, Orientation};

/// A validated directed tree (arborescence) selection into one [`DiGraph`].
///
/// # Behavioral Contracts
///
/// - **Canonical vertices vs. preserved arcs**: Selected vertex IDs returned by
///   [`Arborescence::node_indices`] are deduplicated and stored in strictly
///   ascending order and always contain [`Arborescence::root`]. Selected arc IDs
///   returned by [`Arborescence::edge_indices`] refer to original graph arc
///   positions (preserving parallel arc identity and caller/solver order),
///   contain no duplicates or self-loops, and satisfy
///   `edge_indices.len() + 1 == node_indices.len()`.
/// - **Orientation invariant**: Under [`Orientation::Out`], `root` has in-degree
///   `0`, every other selected vertex has in-degree `1`, and every selected
///   vertex is reachable from `root` along selected arcs. Under
///   [`Orientation::In`], `root` has out-degree `0`, every other selected vertex
///   has out-degree `1`, and every selected vertex reaches `root` along selected
///   arcs.
/// - **Instance identity**: Retains an [`Arc<DiGraph>`] handle validated via
///   [`Arc::ptr_eq`].
#[derive(Debug)]
pub struct Arborescence {
    graph: Arc<DiGraph>,
    root: usize,
    orientation: Orientation,
    node_indices: Vec<usize>,
    edge_indices: Vec<usize>,
}

impl Arborescence {
    /// Validates a directed tree selection and stores its vertex IDs in ascending order.
    pub fn new(
        graph: Arc<DiGraph>,
        root: usize,
        orientation: Orientation,
        mut node_indices: Vec<usize>,
        edge_indices: Vec<usize>,
    ) -> Result<Self, ArborescenceError> {
        let num_nodes = graph.num_nodes();
        if root >= num_nodes {
            return Err(ArborescenceError::UnknownNode(root));
        }
        if let Some(&node) = node_indices.iter().find(|&&n| n >= num_nodes) {
            return Err(ArborescenceError::UnknownNode(node));
        }
        node_indices.sort_unstable();
        if let Some(pair) = node_indices.windows(2).find(|p| p[0] == p[1]) {
            return Err(ArborescenceError::DuplicateNode(pair[0]));
        }
        let Ok(root_local) = node_indices.binary_search(&root) else {
            return Err(ArborescenceError::MissingRoot(root));
        };

        let k = node_indices.len();
        let mut seen_edges = Vec::with_capacity(edge_indices.len());
        for &edge_index in &edge_indices {
            if edge_index >= graph.num_edges() {
                return Err(ArborescenceError::UnknownEdge(edge_index));
            }
            seen_edges.push(edge_index);
        }
        seen_edges.sort_unstable();
        if let Some(pair) = seen_edges.windows(2).find(|p| p[0] == p[1]) {
            return Err(ArborescenceError::DuplicateEdge(pair[0]));
        }

        let mut parent_local: Vec<Option<usize>> = vec![None; k];
        for &edge_index in &edge_indices {
            let [u, v] = graph.edge_endpoints(edge_index);
            if u == v {
                return Err(ArborescenceError::SelfLoop {
                    edge_index,
                    node: u,
                });
            }

            let local_u =
                node_indices
                    .binary_search(&u)
                    .map_err(|_| ArborescenceError::MissingEndpoint {
                        edge_index,
                        endpoint: u,
                    })?;
            let local_v =
                node_indices
                    .binary_search(&v)
                    .map_err(|_| ArborescenceError::MissingEndpoint {
                        edge_index,
                        endpoint: v,
                    })?;

            let (parent, child) = match orientation {
                Orientation::Out => (local_u, local_v),
                Orientation::In => (local_v, local_u),
            };
            if child == root_local {
                return Err(ArborescenceError::InvalidRootDegree { root, edge_index });
            }
            if parent_local[child].is_some() {
                return Err(ArborescenceError::MultipleParents {
                    node: node_indices[child],
                    edge_index,
                });
            }
            parent_local[child] = Some(parent);
        }

        if edge_indices.len() + 1 != k {
            return Err(ArborescenceError::InvalidEdgeCount {
                num_nodes: k,
                num_edges: edge_indices.len(),
            });
        }

        // Because root has 0 parents, every other node has at most 1 parent, and
        // there are exactly k - 1 arcs, every non-root node has exactly 1 parent.
        // Verifying acyclicity of the parent pointers therefore proves every node
        // connects to `root`.
        let mut state = vec![0u8; k];
        state[root_local] = 2;
        let mut path = Vec::new();
        for start in 0..k {
            if state[start] != 0 {
                continue;
            }
            path.clear();
            let mut cur = start;
            while state[cur] == 0 {
                state[cur] = 1;
                path.push(cur);
                cur =
                    parent_local[cur].expect("non-root vertex has a parent when edge count is k-1");
            }
            if state[cur] == 1 {
                return Err(ArborescenceError::Cycle {
                    node: node_indices[cur],
                });
            }
            for &node in &path {
                state[node] = 2;
            }
        }

        Ok(Self {
            graph,
            root,
            orientation,
            node_indices,
            edge_indices,
        })
    }

    /// Constructs an arborescence from already-validated canonical inputs.
    pub(crate) fn new_unchecked(
        graph: Arc<DiGraph>,
        root: usize,
        orientation: Orientation,
        node_indices: Vec<usize>,
        edge_indices: Vec<usize>,
    ) -> Self {
        debug_assert!(node_indices.windows(2).all(|p| p[0] < p[1]));
        debug_assert!(
            Self::new(
                Arc::clone(&graph),
                root,
                orientation,
                node_indices.clone(),
                edge_indices.clone(),
            )
            .is_ok(),
            "Arborescence::new_unchecked called with invalid arborescence"
        );
        Self {
            graph,
            root,
            orientation,
            node_indices,
            edge_indices,
        }
    }

    /// Returns a reference to the underlying [`DiGraph`].
    #[inline]
    pub fn graph(&self) -> &DiGraph {
        &self.graph
    }

    /// Returns the shared `Arc<DiGraph>` handle for identity checks.
    #[inline]
    pub fn graph_arc(&self) -> &Arc<DiGraph> {
        &self.graph
    }

    /// Returns the dense vertex ID of the arborescence root.
    #[inline]
    pub fn root(&self) -> usize {
        self.root
    }

    /// Returns the arborescence [`Orientation`].
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Returns the selected dense vertex IDs in strictly ascending order.
    #[inline]
    pub fn node_indices(&self) -> &[usize] {
        &self.node_indices
    }

    /// Returns the selected original arc IDs.
    #[inline]
    pub fn edge_indices(&self) -> &[usize] {
        &self.edge_indices
    }
}

/// Invalid selection passed to [`Arborescence::new`].
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum ArborescenceError {
    /// A vertex ID was outside `0..graph.num_nodes()`.
    UnknownNode(usize),
    /// A vertex ID appeared more than once in `node_indices`.
    DuplicateNode(usize),
    /// The designated `root` vertex was not present in `node_indices`.
    MissingRoot(usize),
    /// An arc ID was outside `0..graph.num_edges()`.
    UnknownEdge(usize),
    /// An arc ID appeared more than once in `edge_indices`.
    DuplicateEdge(usize),
    /// A selected arc was a self-loop.
    SelfLoop {
        /// Original arc ID of the self-loop.
        edge_index: usize,
        /// Self-loop vertex ID.
        node: usize,
    },
    /// A selected arc referenced a vertex not present in `node_indices`.
    MissingEndpoint {
        /// Original arc ID with the missing endpoint.
        edge_index: usize,
        /// Missing vertex ID.
        endpoint: usize,
    },
    /// A selected arc entered `root` (for `Out`) or left `root` (for `In`).
    InvalidRootDegree {
        /// Root vertex ID.
        root: usize,
        /// Offending arc ID.
        edge_index: usize,
    },
    /// A non-root vertex had more than one parent arc under the chosen orientation.
    MultipleParents {
        /// Vertex ID with multiple parent arcs.
        node: usize,
        /// Second offending arc ID.
        edge_index: usize,
    },
    /// The number of arcs did not equal `num_nodes - 1`.
    InvalidEdgeCount {
        /// Number of selected vertices.
        num_nodes: usize,
        /// Number of selected arcs.
        num_edges: usize,
    },
    /// The selected arcs contained a directed cycle (disconnecting a component from `root`).
    Cycle {
        /// A vertex belonging to the detected cycle.
        node: usize,
    },
}

impl fmt::Display for ArborescenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNode(node) => write!(f, "vertex {node} is out of range for digraph"),
            Self::DuplicateNode(node) => write!(f, "vertex {node} appeared more than once"),
            Self::MissingRoot(root) => write!(f, "root vertex {root} is missing from node_indices"),
            Self::UnknownEdge(edge) => write!(f, "arc {edge} is out of range for digraph"),
            Self::DuplicateEdge(edge) => write!(f, "arc {edge} appeared more than once"),
            Self::SelfLoop { edge_index, node } => {
                write!(f, "arc {edge_index} is a self-loop on vertex {node}")
            }
            Self::MissingEndpoint {
                edge_index,
                endpoint,
            } => {
                write!(
                    f,
                    "arc {edge_index} references endpoint {endpoint}, which is not in node_indices"
                )
            }
            Self::InvalidRootDegree { root, edge_index } => {
                write!(
                    f,
                    "arc {edge_index} violates zero parent degree at root vertex {root}"
                )
            }
            Self::MultipleParents { node, edge_index } => {
                write!(
                    f,
                    "arc {edge_index} gives vertex {node} more than one parent"
                )
            }
            Self::InvalidEdgeCount {
                num_nodes,
                num_edges,
            } => {
                write!(
                    f,
                    "arborescence with {num_nodes} vertices must have {} arcs, got {num_edges}",
                    num_nodes.saturating_sub(1)
                )
            }
            Self::Cycle { node } => {
                write!(
                    f,
                    "selected arcs contain a directed cycle through vertex {node}"
                )
            }
        }
    }
}

impl std::error::Error for ArborescenceError {}
