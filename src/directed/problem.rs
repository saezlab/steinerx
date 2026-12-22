use std::{fmt, sync::Arc};

use crate::{DiGraph, Orientation};

/// Root selection specification for a directed Steiner arborescence problem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RootSpec {
    /// Fixed root vertex (rooted arborescence).
    Fixed(usize),
    /// Unrooted over an explicit nonempty set of allowed candidate root vertices.
    Candidates(Vec<usize>),
    /// Unrooted over all vertices in the graph.
    Any,
}

impl RootSpec {
    /// Returns whether `node` is an allowed root under this specification.
    ///
    /// Expects `Candidates` to be sorted in ascending order (guaranteed for any
    /// `RootSpec` stored inside a validated [`DirectedProblem`]).
    #[inline]
    pub(crate) fn contains_sorted(&self, node: usize) -> bool {
        match self {
            Self::Fixed(root) => node == *root,
            Self::Candidates(candidates) => candidates.binary_search(&node).is_ok(),
            Self::Any => true,
        }
    }
}

/// An immutable directed prize-collecting / mandatory-terminal Steiner
/// arborescence problem bound to a shared [`DiGraph`].
///
/// Validates non-empty graph, finite nonnegative vertex prizes (canonicalizing
/// `-0.0` to `+0.0`), in-range mandatory terminals (stored sorted and
/// deduplicated), and valid root specification (`Candidates` is non-empty,
/// in-range, and stored sorted and deduplicated).
#[derive(Debug)]
pub struct DirectedProblem {
    graph: Arc<DiGraph>,
    prizes: Vec<f64>,
    required_terminals: Vec<usize>,
    root: RootSpec,
    orientation: Orientation,
}

impl DirectedProblem {
    /// Creates a validated directed Steiner arborescence problem.
    pub fn new(
        graph: Arc<DiGraph>,
        mut prizes: Vec<f64>,
        mut required_terminals: Vec<usize>,
        root: RootSpec,
        orientation: Orientation,
    ) -> Result<Self, DirectedProblemError> {
        let num_nodes = graph.num_nodes();
        if num_nodes == 0 {
            return Err(DirectedProblemError::EmptyGraph);
        }
        if prizes.len() != num_nodes {
            return Err(DirectedProblemError::PrizeLengthMismatch {
                expected: num_nodes,
                actual: prizes.len(),
            });
        }
        for (node, prize) in prizes.iter_mut().enumerate() {
            if !prize.is_finite() || *prize < 0.0 {
                return Err(DirectedProblemError::InvalidPrize {
                    node,
                    prize: *prize,
                });
            }
            if *prize == 0.0 {
                *prize = 0.0;
            }
        }
        for &node in &required_terminals {
            if node >= num_nodes {
                return Err(DirectedProblemError::TerminalOutOfRange { node, num_nodes });
            }
        }
        required_terminals.sort_unstable();
        required_terminals.dedup();

        let root = match root {
            RootSpec::Fixed(node) => {
                if node >= num_nodes {
                    return Err(DirectedProblemError::RootOutOfRange { node, num_nodes });
                }
                RootSpec::Fixed(node)
            }
            RootSpec::Candidates(mut candidates) => {
                if candidates.is_empty() {
                    return Err(DirectedProblemError::EmptyCandidateRoots);
                }
                for &node in &candidates {
                    if node >= num_nodes {
                        return Err(DirectedProblemError::RootOutOfRange { node, num_nodes });
                    }
                }
                candidates.sort_unstable();
                candidates.dedup();
                RootSpec::Candidates(candidates)
            }
            RootSpec::Any => RootSpec::Any,
        };

        Ok(Self {
            graph,
            prizes,
            required_terminals,
            root,
            orientation,
        })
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

    /// Returns the validated, canonicalized dense vertex prizes (`len == num_nodes`).
    #[inline]
    pub fn prizes(&self) -> &[f64] {
        &self.prizes
    }

    /// Returns the sorted, deduplicated mandatory terminal vertex IDs.
    #[inline]
    pub fn required_terminals(&self) -> &[usize] {
        &self.required_terminals
    }

    /// Returns the validated root specification (`Candidates` is sorted and deduplicated).
    #[inline]
    pub fn root(&self) -> &RootSpec {
        &self.root
    }

    /// Returns the target arborescence [`Orientation`].
    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Returns whether `node` is an allowed root for this problem.
    #[inline]
    pub(crate) fn root_contains(&self, node: usize) -> bool {
        self.root.contains_sorted(node)
    }
}

/// Invalid input to [`DirectedProblem::new`].
#[non_exhaustive]
#[derive(Debug, PartialEq)]
pub enum DirectedProblemError {
    /// The underlying graph contains zero vertices.
    EmptyGraph,
    /// The dense prize slice length did not match `graph.num_nodes()`.
    PrizeLengthMismatch {
        /// Expected prize count (`graph.num_nodes()`).
        expected: usize,
        /// Actual prize count provided.
        actual: usize,
    },
    /// A vertex prize was negative, `NaN`, or infinite.
    InvalidPrize {
        /// Vertex ID with the invalid prize.
        node: usize,
        /// Invalid prize value.
        prize: f64,
    },
    /// A sparse prize query contained a vertex ID outside `0..num_nodes`.
    PrizeNodeOutOfRange {
        /// Out-of-range vertex ID.
        node: usize,
        /// Number of vertices in the graph.
        num_nodes: usize,
    },
    /// A sparse prize query listed the same vertex ID more than once.
    DuplicatePrizeNode(usize),
    /// A mandatory terminal vertex ID was outside `0..num_nodes`.
    TerminalOutOfRange {
        /// Invalid terminal vertex ID.
        node: usize,
        /// Number of vertices in the graph.
        num_nodes: usize,
    },
    /// A fixed or candidate root vertex ID was outside `0..num_nodes`.
    RootOutOfRange {
        /// Invalid root vertex ID.
        node: usize,
        /// Number of vertices in the graph.
        num_nodes: usize,
    },
    /// [`RootSpec::Candidates`] was constructed with an empty candidate root list.
    EmptyCandidateRoots,
    /// An edge-cost override slice length did not match `graph.num_edges()`.
    EdgeCostLengthMismatch {
        /// Expected arc count (`graph.num_edges()`).
        expected: usize,
        /// Actual arc-cost count provided.
        actual: usize,
    },
    /// An overridden arc cost was negative, `NaN`, or infinite.
    InvalidEdgeCost {
        /// Arc index carrying the invalid cost.
        edge_index: usize,
        /// Invalid arc cost value.
        cost: f64,
    },
}

impl fmt::Display for DirectedProblemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(f, "directed graph must contain at least one vertex"),
            Self::PrizeLengthMismatch { expected, actual } => {
                write!(f, "expected {expected} prizes, got {actual}")
            }
            Self::InvalidPrize { node, prize } => {
                write!(
                    f,
                    "vertex {node} has prize {prize}, which must be finite and nonnegative"
                )
            }
            Self::PrizeNodeOutOfRange { node, num_nodes } => {
                write!(f, "prize vertex {node} is outside the range 0..{num_nodes}")
            }
            Self::DuplicatePrizeNode(node) => {
                write!(f, "vertex {node} appeared more than once in sparse prizes")
            }
            Self::TerminalOutOfRange { node, num_nodes } => {
                write!(
                    f,
                    "required terminal {node} is outside the range 0..{num_nodes}"
                )
            }
            Self::RootOutOfRange { node, num_nodes } => {
                write!(f, "root vertex {node} is outside the range 0..{num_nodes}")
            }
            Self::EmptyCandidateRoots => {
                write!(f, "candidate_roots must contain at least one vertex")
            }
            Self::EdgeCostLengthMismatch { expected, actual } => {
                write!(f, "expected {expected} arc costs, got {actual}")
            }
            Self::InvalidEdgeCost { edge_index, cost } => write!(
                f,
                "arc {edge_index} has cost {cost}, which must be finite and nonnegative"
            ),
        }
    }
}

impl std::error::Error for DirectedProblemError {}
