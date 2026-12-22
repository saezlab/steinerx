//! Mandatory-terminal Steiner tree approximation via Mehlhorn's Voronoi algorithm.
//!
//! Reference: Kurt Mehlhorn (1988), *"A faster approximation algorithm for the
//! Steiner problem in graphs"*, Information Processing Letters 27(3):125–128.
//!
//! Achieves a $2(1 - 1/|T|)$-approximation for undirected graphs with
//! nonnegative edge weights:
//! 1. Single-pass multi-source Voronoi Dijkstra from the $k = |T|$ terminals
//!    using [`crate::shortest_path::DijkstraWorkspace`], discovering settled-to-settled
//!    cross-Voronoi boundary edges incrementally as vertices settle (eliminating
//!    any secondary full-graph boundary scan).
//! 2. Online Kruskal MST over the $k$ terminals: before settling each vertex at
//!    distance $d_{\min}$, every undiscovered cross-Voronoi boundary edge has
//!    contracted weight $\ge 2 d_{\min}$ (since any unsettled endpoint satisfies
//!    $d(y) \ge d_{\min}$ and any already-settled neighbor relaxed it so
//!    $d(x) + c(x, y) \ge d(y)$). Zero-cost bridges commit immediately; positive
//!    bridges commit once $w < 2 d_{\min}$ (strictly below the threshold so all
//!    equal-weight positive ties have already been discovered), preserving
//!    full-Mehlhorn tie-breaking on positive-weight and unweighted graphs while
//!    terminating as soon as $k - 1$ MST bridges are finalized. For $k \le 256$,
//!    parallel inter-region edges are deduplicated per terminal pair in a
//!    reusable triangular table; for $k = 2$, a specialized balanced
//!    bidirectional Voronoi search avoids heap/union-find overhead and exits
//!    early on disconnected components.
//! 3. Predecessor-path expansion of the $k - 1$ selected bridges. Because
//!    Voronoi regions are pairwise vertex-disjoint predecessor trees joined by
//!    a tree of $k - 1$ bridges, the expanded subgraph is already connected,
//!    acyclic, and leaf-minimal—no secondary MST or leaf-pruning pass is needed.
//!
//! Worst-case complexity is $O((n + m) \log n + b \log b)$ with exploration
//! bounded by the MST bottleneck radius $B^*/2$ on localized terminal sets.

use std::{cmp::Ordering, collections::BinaryHeap, fmt, sync::Arc};

use crate::graph::{CostSlice, EdgeCostError, validate_and_canonicalize_edge_costs};
use crate::growth::RawSelection;
use crate::shortest_path::{ShortestPathError, validate_dijkstra_capacity};
use crate::{
    Forest, Graph, Solution,
    forest::{sum_nonneg_f64_exact, uf_merge, uf_root},
    shortest_path::{DijkstraWorkspace, Dist, TwoTerminalSearch, VoronoiEarlyObserver},
    storage::{EpochArray, EpochSet},
};

/// Upper bound on terminal count `k` for using the $O(k^2)$ triangular
/// inter-region boundary deduplication table ($\binom{256}{2} = 32{,}640$ pairs).
const SMALL_K_DEDUP_LIMIT: usize = 256;

/// Min-heap entry for incremental Kruskal over discovered Voronoi bridges.
#[derive(Clone, Copy, Debug)]
struct BridgeEntry {
    weight: Dist,
    edge_index: usize,
    lu: usize,
    lv: usize,
}

impl PartialEq for BridgeEntry {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.weight.cmp_approx(&other.weight) == Ordering::Equal
            && self.edge_index == other.edge_index
    }
}

impl Eq for BridgeEntry {}

impl PartialOrd for BridgeEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BridgeEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so `BinaryHeap` pops the smallest `(weight, edge_index)` first.
        other
            .weight
            .cmp_approx(&self.weight)
            .then_with(|| other.edge_index.cmp(&self.edge_index))
    }
}

/// Exploration counters from a `Solver::steiner_tree_with_stats` solve.
#[doc(hidden)]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SteinerTreeStats {
    /// Number of vertices settled during Voronoi Dijkstra exploration.
    pub settled_vertices: usize,
    /// Number of incident edge scans performed during Dijkstra relaxation.
    pub dijkstra_scanned_edges: usize,
    /// Number of edge scans performed in any separate boundary pass (currently `0`).
    pub boundary_scanned_edges: usize,
    /// Total incident edge scans (`dijkstra_scanned_edges + boundary_scanned_edges`).
    pub scanned_edges: usize,
}

/// Failure during mandatory-terminal Steiner tree construction.
#[non_exhaustive]
#[derive(Debug, PartialEq)]
pub enum SteinerTreeError {
    /// The graph has zero vertices.
    EmptyGraph,
    /// The `terminals` slice was empty.
    EmptyTerminals,
    /// A terminal vertex ID was outside `0..num_nodes`.
    TerminalOutOfRange {
        /// Out-of-range terminal vertex ID.
        node: usize,
        /// Total number of vertices in the graph.
        num_nodes: usize,
    },
    /// The requested terminals do not lie in a single connected component.
    DisconnectedTerminals,
    /// Connecting the terminals requires a tree whose exact edge-cost sum
    /// exceeds the finite `f64` rounding threshold (`> f64::MAX`).
    CostOverflow,
    /// Graph vertex count exceeded the `u32`-indexed Dijkstra heap capacity limit.
    CapacityExceeded {
        /// Requested vertex count that exceeded `limit`.
        requested: usize,
        /// Maximum supported vertex count.
        limit: usize,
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
}

impl fmt::Display for SteinerTreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(formatter, "graph must contain at least one vertex"),
            Self::EmptyTerminals => write!(formatter, "terminals must contain at least one vertex"),
            Self::TerminalOutOfRange { node, num_nodes } => {
                write!(
                    formatter,
                    "terminal vertex {node} is outside the range 0..{num_nodes}"
                )
            }
            Self::DisconnectedTerminals => {
                write!(
                    formatter,
                    "terminals do not belong to a single connected component"
                )
            }
            Self::CostOverflow => {
                write!(formatter, "Steiner tree cost exceeded the finite f64 range")
            }
            Self::CapacityExceeded { requested, limit } => write!(
                formatter,
                "dijkstra heap requested capacity {requested} exceeds supported limit {limit}"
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
        }
    }
}

impl std::error::Error for SteinerTreeError {}

/// Computes a mandatory-terminal Steiner tree spanning `terminals`.
///
/// # Behavioral Contracts
///
/// - **Two terminals (`|T| = 2`)**: Runs a balanced bidirectional shortest-path
///   search with compensated double-double distances and exact-path tie/overlap
///   comparison, guaranteeing an exact minimum-cost shortest path.
/// - **Three or more terminals (`|T| >= 3`)**: Runs early-terminating Mehlhorn
///   Voronoi search with online Kruskal MST, achieving a `2 * (1 - 1 / |T|)`
///   approximation bound on undirected nonnegative-weight graphs.
/// - **Determinism & ties**: Duplicate terminals are deduplicated and terminal
///   order is canonicalized, so selection is independent of input terminal
///   ordering. For `|T| >= 3`, positive-weight bridges wait until certifiably
///   below `2 * d_min` and online Kruskal orders bridges deterministically by
///   compensated double-double `(hi, lo)` weight then `edge_index`, preserving
///   the `2 * (1 - 1 / |T|)` approximation bound; zero-cost ties (and
///   equal-cost optimal paths for `|T| = 2`) may pick any equal-cost optimal tie.
/// - **Objective & overflow**: The returned [`Solution`] holds a
///   single-component, leaf-minimal [`Forest`] whose [`Solution::objective`] is
///   the order-independent exact rounded sum of selected edge costs. Returns
///   [`SteinerTreeError::CostOverflow`] when the connected terminals' tree cost
///   exceeds the finite `f64` rounding threshold (`> f64::MAX`).
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use steinerx::{Graph, steiner_tree};
///
/// // Star around hub 3 connecting terminals 0, 1, 2 at total cost 4.0.
/// let graph = Arc::new(Graph::new(
///     4,
///     vec![[0, 3], [1, 3], [2, 3], [0, 1]],
///     vec![2.0, 1.0, 1.0, 5.0],
/// )?);
/// let sol = steiner_tree(Arc::clone(&graph), &[0, 1, 2])?;
/// assert_eq!(sol.node_indices(), &[0, 1, 2, 3]);
/// assert_eq!(sol.objective(), 4.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn steiner_tree(graph: Arc<Graph>, terminals: &[usize]) -> Result<Solution, SteinerTreeError> {
    let mut dijkstra = DijkstraWorkspace::try_new(graph.num_nodes()).map_err(map_capacity_err)?;
    let mut scratch = MehlhornScratch::new(&graph);
    scratch.solve(&graph, &mut dijkstra, terminals)
}

#[inline]
pub(crate) fn map_capacity_err(err: ShortestPathError) -> SteinerTreeError {
    match err {
        ShortestPathError::CapacityExceeded { requested, limit } => {
            SteinerTreeError::CapacityExceeded { requested, limit }
        }
        _ => unreachable!("only CapacityExceeded is produced by workspace capacity validation"),
    }
}

/// Reusable Mehlhorn scratch buffers paired with a shared [`DijkstraWorkspace`].
#[derive(Debug)]
pub(crate) struct MehlhornScratch {
    num_nodes: usize,
    terminal_local: EpochArray<usize>,
    unique_terminals: Vec<usize>,
    pair_gen: Vec<u32>,
    pair_best: Vec<(Dist, usize)>,
    pair_gen_counter: u32,
    #[cfg(test)]
    touched_pairs: Vec<(usize, usize, usize)>,
    #[cfg(test)]
    boundary_edges: Vec<(Dist, usize, usize, usize)>,
    bridge_heap: BinaryHeap<BridgeEntry>,
    mst_bridges: Vec<usize>,
    uf_parent: Vec<usize>,
    uf_size: Vec<usize>,
    sub_node_seen: EpochSet,
    sub_edge_seen: EpochSet,
    sub_nodes: Vec<usize>,
    sub_edges: Vec<usize>,
    canonical_costs: Vec<f64>,
    last_used_dijkstra: bool,
}

impl MehlhornScratch {
    pub(crate) fn new(graph: &Graph) -> Self {
        let num_nodes = graph.num_nodes();
        let num_edges = graph.num_edges();
        Self {
            num_nodes,
            terminal_local: EpochArray::new(num_nodes),
            unique_terminals: Vec::new(),
            pair_gen: Vec::new(),
            pair_best: Vec::new(),
            pair_gen_counter: 0,
            #[cfg(test)]
            touched_pairs: Vec::new(),
            #[cfg(test)]
            boundary_edges: Vec::new(),
            bridge_heap: BinaryHeap::new(),
            mst_bridges: Vec::new(),
            uf_parent: Vec::new(),
            uf_size: Vec::new(),
            sub_node_seen: EpochSet::new(num_nodes),
            sub_edge_seen: EpochSet::new(num_edges),
            sub_nodes: Vec::new(),
            sub_edges: Vec::new(),
            canonical_costs: Vec::new(),
            last_used_dijkstra: false,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn last_stats(
        &self,
        graph: &Graph,
        dijkstra: &DijkstraWorkspace,
    ) -> SteinerTreeStats {
        if !self.last_used_dijkstra {
            return SteinerTreeStats {
                settled_vertices: 0,
                dijkstra_scanned_edges: 0,
                boundary_scanned_edges: 0,
                scanned_edges: 0,
            };
        }
        let settled = dijkstra.settled_nodes();
        let dijkstra_scanned_edges: usize = settled.iter().map(|&u| graph.degree(u)).sum();
        SteinerTreeStats {
            settled_vertices: settled.len(),
            dijkstra_scanned_edges,
            boundary_scanned_edges: 0,
            scanned_edges: dijkstra_scanned_edges,
        }
    }

    pub(crate) fn solve(
        &mut self,
        graph: &Arc<Graph>,
        dijkstra: &mut DijkstraWorkspace,
        terminals: &[usize],
    ) -> Result<Solution, SteinerTreeError> {
        self.solve_with_costs(graph, CostSlice::Default, dijkstra, terminals)
    }

    pub(crate) fn solve_with_costs(
        &mut self,
        graph: &Arc<Graph>,
        edge_costs: CostSlice<'_>,
        dijkstra: &mut DijkstraWorkspace,
        terminals: &[usize],
    ) -> Result<Solution, SteinerTreeError> {
        let raw = self.solve_to_scratch(graph.as_ref(), edge_costs, dijkstra, terminals)?;
        let forest =
            Forest::new_unchecked(Arc::clone(graph), raw.nodes.to_vec(), raw.edges.to_vec());
        Ok(Solution::from_parts(forest, raw.objective))
    }

    pub(crate) fn solve_to_scratch(
        &mut self,
        graph: &Graph,
        edge_costs: CostSlice<'_>,
        dijkstra: &mut DijkstraWorkspace,
        terminals: &[usize],
    ) -> Result<RawSelection<'_>, SteinerTreeError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        let num_nodes = self.num_nodes;
        if num_nodes == 0 {
            return Err(SteinerTreeError::EmptyGraph);
        }
        if terminals.is_empty() {
            return Err(SteinerTreeError::EmptyTerminals);
        }

        let mut canonical_scratch = std::mem::take(&mut self.canonical_costs);
        let res = (|| -> Result<f64, SteinerTreeError> {
            let costs = match edge_costs {
                CostSlice::Default => graph.edge_costs(),
                CostSlice::Validated(valid_costs) => valid_costs,
                CostSlice::Unvalidated(override_costs) => validate_and_canonicalize_edge_costs(
                    override_costs,
                    graph.num_edges(),
                    &mut canonical_scratch,
                )
                .map_err(|err| match err {
                    EdgeCostError::LengthMismatch {
                        num_edges,
                        num_costs,
                    } => SteinerTreeError::EdgeCostLengthMismatch {
                        num_edges,
                        num_costs,
                    },
                    EdgeCostError::InvalidCost { edge_index, cost } => {
                        SteinerTreeError::InvalidEdgeCost { edge_index, cost }
                    }
                })?,
            };

            self.terminal_local.reset();
            self.unique_terminals.clear();
            for &node in terminals {
                if node >= num_nodes {
                    return Err(SteinerTreeError::TerminalOutOfRange { node, num_nodes });
                }
                if self
                    .terminal_local
                    .try_insert(node, self.unique_terminals.len())
                {
                    self.unique_terminals.push(node);
                }
            }

            match self.unique_terminals.len() {
                1 => {
                    self.last_used_dijkstra = false;
                    self.sub_nodes.clear();
                    self.sub_edges.clear();
                    self.sub_nodes.push(self.unique_terminals[0]);
                    Ok(0.0)
                }
                2 => {
                    validate_dijkstra_capacity(num_nodes).map_err(map_capacity_err)?;
                    self.solve_two_terminal_into_scratch(graph, costs, dijkstra)
                }
                _ => {
                    validate_dijkstra_capacity(num_nodes).map_err(map_capacity_err)?;
                    self.solve_multi_terminal_into_scratch(graph, costs, dijkstra)
                }
            }
        })();
        self.canonical_costs = canonical_scratch;
        let objective = res?;
        Ok(RawSelection {
            nodes: &self.sub_nodes,
            edges: &self.sub_edges,
            num_components: 1,
            objective,
        })
    }

    fn solve_two_terminal_into_scratch(
        &mut self,
        graph: &Graph,
        costs: &[f64],
        dijkstra: &mut DijkstraWorkspace,
    ) -> Result<f64, SteinerTreeError> {
        self.last_used_dijkstra = true;
        let s = self.unique_terminals[0];
        let t = self.unique_terminals[1];
        let bridge_edge = match dijkstra.search_two_terminal(graph, costs, s, t) {
            TwoTerminalSearch::Connected { edge_index } => edge_index,
            TwoTerminalSearch::NoFinitePath { saw_overflow } => {
                if saw_overflow && self.terminals_are_connected(graph) {
                    return Err(SteinerTreeError::CostOverflow);
                }
                return Err(SteinerTreeError::DisconnectedTerminals);
            }
        };

        self.sub_nodes.clear();
        self.sub_edges.clear();
        self.sub_edges.push(bridge_edge);
        let [u, v] = graph.endpoints()[bridge_edge];
        for mut cur in [u, v] {
            self.sub_nodes.push(cur);
            while let Some((parent, pred_edge)) = dijkstra.predecessor(cur) {
                self.sub_edges.push(pred_edge);
                self.sub_nodes.push(parent);
                cur = parent;
            }
        }

        debug_assert_eq!(self.sub_edges.len() + 1, self.sub_nodes.len());

        self.sub_nodes.sort_unstable();
        sum_edge_costs(&self.sub_edges, costs).ok_or(SteinerTreeError::CostOverflow)
    }

    fn solve_multi_terminal_into_scratch(
        &mut self,
        graph: &Graph,
        costs: &[f64],
        dijkstra: &mut DijkstraWorkspace,
    ) -> Result<f64, SteinerTreeError> {
        let k = self.unique_terminals.len();

        // Step 1 & 2 (fused): Multi-source Voronoi Dijkstra with incremental
        // settled-to-settled boundary discovery and online Kruskal MST.
        //
        // Canonicalize terminal order so local IDs and tie-breaking are
        // independent of input terminal ordering.
        self.unique_terminals.sort_unstable();
        self.terminal_local.reset();
        for (local_idx, &node) in self.unique_terminals.iter().enumerate() {
            self.terminal_local.set(node, local_idx);
        }

        // Fast fail: any isolated terminal makes connectivity impossible.
        for &node in &self.unique_terminals {
            if graph.degree(node) == 0 {
                self.last_used_dijkstra = false;
                return Err(SteinerTreeError::DisconnectedTerminals);
            }
        }

        self.last_used_dijkstra = true;

        self.bridge_heap.clear();
        self.init_union_find(k);
        self.mst_bridges.clear();

        let use_pair_dedup = k <= SMALL_K_DEDUP_LIMIT;
        let cur_gen = if use_pair_dedup {
            self.next_pair_generation(k)
        } else {
            0
        };

        let mut observer = OnlineKruskalObserver {
            target_bridges: k - 1,
            use_pair_dedup,
            cur_gen,
            terminal_local: &self.terminal_local,
            pair_gen: &mut self.pair_gen,
            pair_best: &mut self.pair_best,
            bridge_heap: &mut self.bridge_heap,
            mst_bridges: &mut self.mst_bridges,
            uf_parent: &mut self.uf_parent,
            uf_size: &mut self.uf_size,
        };

        let saw_overflow =
            dijkstra.search_voronoi_early(graph, costs, &self.unique_terminals, &mut observer);

        // Drain any remaining queued bridges if Dijkstra exhausted the reachable
        // components before `2 * dist_u` reached the final bridge weight.
        while self.mst_bridges.len() < k - 1 {
            let Some(top) = self.bridge_heap.pop() else {
                break;
            };
            if uf_merge(&mut self.uf_parent, &mut self.uf_size, top.lu, top.lv) {
                self.mst_bridges.push(top.edge_index);
            }
        }

        if self.mst_bridges.len() < k - 1 {
            if saw_overflow && self.terminals_are_connected(graph) {
                return Err(SteinerTreeError::CostOverflow);
            }
            return Err(SteinerTreeError::DisconnectedTerminals);
        }

        // Step 3: Expand the k - 1 selected bridge edges along Voronoi predecessor trees.
        // Because Voronoi regions are vertex-disjoint predecessor trees joined by a tree
        // of k - 1 bridges, the expanded subgraph is already connected, acyclic, and
        // leaf-minimal.
        self.expand_bridges_into_scratch(graph, costs, dijkstra)
    }

    fn next_pair_generation(&mut self, k: usize) -> u32 {
        let num_pairs = k * (k - 1) / 2;
        if self.pair_gen.len() < num_pairs {
            self.pair_gen.resize(num_pairs, 0);
            self.pair_best.resize(num_pairs, (Dist::ZERO, 0));
        }
        if self.pair_gen_counter == u32::MAX {
            self.pair_gen.fill(0);
            self.pair_gen_counter = 1;
        } else {
            self.pair_gen_counter += 1;
        }
        self.pair_gen_counter
    }

    fn expand_bridges_into_scratch(
        &mut self,
        graph: &Graph,
        costs: &[f64],
        dijkstra: &DijkstraWorkspace,
    ) -> Result<f64, SteinerTreeError> {
        self.sub_node_seen.reset();
        self.sub_edge_seen.reset();
        self.sub_nodes.clear();
        self.sub_edges.clear();

        let endpoints = graph.endpoints();
        for i in 0..self.mst_bridges.len() {
            let bridge_edge = self.mst_bridges[i];
            if self.sub_edge_seen.insert(bridge_edge) {
                self.sub_edges.push(bridge_edge);
            }
            let [u, v] = endpoints[bridge_edge];
            for mut cur in [u, v] {
                if self.sub_node_seen.insert(cur) {
                    self.sub_nodes.push(cur);
                }
                while let Some((parent, pred_edge)) = dijkstra.predecessor(cur) {
                    if !self.sub_edge_seen.insert(pred_edge) {
                        debug_assert!(self.sub_node_seen.contains(parent));
                        break;
                    }
                    self.sub_edges.push(pred_edge);
                    if self.sub_node_seen.insert(parent) {
                        self.sub_nodes.push(parent);
                    }
                    cur = parent;
                }
            }
        }

        debug_assert_eq!(self.sub_edges.len() + 1, self.sub_nodes.len());

        self.sub_nodes.sort_unstable();
        sum_edge_costs(&self.sub_edges, costs).ok_or(SteinerTreeError::CostOverflow)
    }

    #[cold]
    #[inline(never)]
    fn terminals_are_connected(&mut self, graph: &Graph) -> bool {
        self.sub_node_seen.reset();
        self.sub_nodes.clear();
        let start = self.unique_terminals[0];
        self.sub_node_seen.mark(start);
        self.sub_nodes.push(start);
        let mut found_terminals = 1usize;
        let target = self.unique_terminals.len();
        let mut cursor = 0;
        while cursor < self.sub_nodes.len() {
            let u = self.sub_nodes[cursor];
            cursor += 1;
            graph.for_each_incident(u, |_, v| {
                if self.sub_node_seen.insert(v) {
                    if self.terminal_local.contains(v) {
                        found_terminals += 1;
                    }
                    self.sub_nodes.push(v);
                }
            });
            if found_terminals == target {
                return true;
            }
        }
        false
    }

    fn init_union_find(&mut self, n: usize) {
        self.uf_parent.clear();
        self.uf_parent.extend(0..n);
        self.uf_size.clear();
        self.uf_size.resize(n, 1);
    }

    /// Reference full-exploration Mehlhorn implementation retained for test
    /// parity verification against the early-terminating online Kruskal solver.
    #[cfg(test)]
    pub(crate) fn solve_full_reference(
        &mut self,
        graph: &Arc<Graph>,
        dijkstra: &mut DijkstraWorkspace,
        terminals: &[usize],
    ) -> Result<Solution, SteinerTreeError> {
        let num_nodes = self.num_nodes;
        if num_nodes == 0 {
            return Err(SteinerTreeError::EmptyGraph);
        }
        if terminals.is_empty() {
            return Err(SteinerTreeError::EmptyTerminals);
        }

        self.terminal_local.reset();
        self.unique_terminals.clear();
        for &node in terminals {
            if node >= num_nodes {
                return Err(SteinerTreeError::TerminalOutOfRange { node, num_nodes });
            }
            if self
                .terminal_local
                .try_insert(node, self.unique_terminals.len())
            {
                self.unique_terminals.push(node);
            }
        }

        let k = self.unique_terminals.len();
        if k == 1 {
            let forest = Forest::new_unchecked(
                Arc::clone(graph),
                vec![self.unique_terminals[0]],
                Vec::new(),
            );
            return Ok(Solution::from_parts(forest, 0.0));
        }

        dijkstra
            .search(graph, &self.unique_terminals, None, None, false)
            .map_err(|err| match err {
                ShortestPathError::DistanceOverflow { .. } => SteinerTreeError::CostOverflow,
                ShortestPathError::CapacityExceeded { requested, limit } => {
                    SteinerTreeError::CapacityExceeded { requested, limit }
                }
                ShortestPathError::EmptyGraph => SteinerTreeError::EmptyGraph,
                ShortestPathError::EmptySources => SteinerTreeError::EmptyTerminals,
                ShortestPathError::SourceOutOfRange { node, num_nodes } => {
                    SteinerTreeError::TerminalOutOfRange { node, num_nodes }
                }
                ShortestPathError::TargetOutOfRange { .. }
                | ShortestPathError::InvalidCutoff { .. }
                | ShortestPathError::EdgeCostLengthMismatch { .. }
                | ShortestPathError::InvalidEdgeCost { .. } => unreachable!(),
            })?;

        self.boundary_edges.clear();

        let saw_overflow_boundary = if k <= SMALL_K_DEDUP_LIMIT {
            let cur_gen = self.next_pair_generation(k);
            self.touched_pairs.clear();

            let pair_gen = &mut self.pair_gen;
            let pair_best = &mut self.pair_best;
            let touched_pairs = &mut self.touched_pairs;
            let saw_overflow = for_each_voronoi_boundary_edge(
                graph,
                dijkstra,
                &self.terminal_local,
                |weight, edge_index, lu, lv| {
                    let (a, b) = if lu < lv { (lu, lv) } else { (lv, lu) };
                    let idx = b * (b - 1) / 2 + a;
                    if pair_gen[idx] != cur_gen {
                        pair_gen[idx] = cur_gen;
                        pair_best[idx] = (weight, edge_index);
                        touched_pairs.push((a, b, idx));
                    } else {
                        let (best_w, best_e) = pair_best[idx];
                        if weight
                            .cmp_approx(&best_w)
                            .then_with(|| edge_index.cmp(&best_e))
                            .is_lt()
                        {
                            pair_best[idx] = (weight, edge_index);
                        }
                    }
                },
            );

            self.boundary_edges.reserve(self.touched_pairs.len());
            for &(a, b, idx) in &self.touched_pairs {
                let (w, e) = self.pair_best[idx];
                self.boundary_edges.push((w, e, a, b));
            }
            saw_overflow
        } else {
            let boundary_edges = &mut self.boundary_edges;
            for_each_voronoi_boundary_edge(
                graph,
                dijkstra,
                &self.terminal_local,
                |weight, edge_index, lu, lv| {
                    boundary_edges.push((weight, edge_index, lu, lv));
                },
            )
        };

        self.boundary_edges
            .sort_unstable_by(|a, b| a.0.cmp_approx(&b.0).then_with(|| a.1.cmp(&b.1)));

        self.init_union_find(k);
        self.mst_bridges.clear();
        for i in 0..self.boundary_edges.len() {
            let (_, edge_index, lu, lv) = self.boundary_edges[i];
            if uf_merge(&mut self.uf_parent, &mut self.uf_size, lu, lv) {
                self.mst_bridges.push(edge_index);
                if self.mst_bridges.len() == k - 1 {
                    break;
                }
            }
        }

        if self.mst_bridges.len() < k - 1 {
            if (saw_overflow_boundary || dijkstra.has_unsettled_overflow())
                && self.terminals_are_connected(graph)
            {
                return Err(SteinerTreeError::CostOverflow);
            }
            return Err(SteinerTreeError::DisconnectedTerminals);
        }

        let total_cost =
            self.expand_bridges_into_scratch(graph.as_ref(), graph.edge_costs(), dijkstra)?;
        let forest = Forest::new_unchecked(
            Arc::clone(graph),
            self.sub_nodes.clone(),
            self.sub_edges.clone(),
        );
        Ok(Solution::from_parts(forest, total_cost))
    }
}

struct OnlineKruskalObserver<'a> {
    target_bridges: usize,
    use_pair_dedup: bool,
    cur_gen: u32,
    terminal_local: &'a EpochArray<usize>,
    pair_gen: &'a mut [u32],
    pair_best: &'a mut [(Dist, usize)],
    bridge_heap: &'a mut BinaryHeap<BridgeEntry>,
    mst_bridges: &'a mut Vec<usize>,
    uf_parent: &'a mut [usize],
    uf_size: &'a mut [usize],
}

impl VoronoiEarlyObserver for OnlineKruskalObserver<'_> {
    #[inline]
    fn on_threshold(&mut self, threshold: f64) -> bool {
        // Every undiscovered cross-Voronoi edge has contracted weight >= threshold.
        // Zero-cost bridges commit immediately; positive-weight bridges wait until
        // strictly below `threshold` so all equal-weight ties (which may share
        // physical predecessor edges upon expansion) are discovered first.
        while let Some(&top) = self.bridge_heap.peek() {
            if top.weight.is_positive() && !top.weight.is_certified_lt_f64(threshold) {
                break;
            }
            self.bridge_heap.pop();
            if uf_merge(self.uf_parent, self.uf_size, top.lu, top.lv) {
                self.mst_bridges.push(top.edge_index);
                if self.mst_bridges.len() == self.target_bridges {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn on_settled_bridge(&mut self, weight: Dist, edge_index: usize, src_u: usize, src_v: usize) {
        let lu = self.terminal_local.get_or_default(src_u);
        let lv = self.terminal_local.get_or_default(src_v);
        if uf_root(self.uf_parent, lu) == uf_root(self.uf_parent, lv) {
            return;
        }
        let (a, b) = if lu < lv { (lu, lv) } else { (lv, lu) };
        if self.use_pair_dedup {
            let idx = b * (b - 1) / 2 + a;
            let improved = if self.pair_gen[idx] != self.cur_gen {
                self.pair_gen[idx] = self.cur_gen;
                self.pair_best[idx] = (weight, edge_index);
                true
            } else {
                let (best_w, best_e) = self.pair_best[idx];
                if weight
                    .cmp_approx(&best_w)
                    .then_with(|| edge_index.cmp(&best_e))
                    .is_lt()
                {
                    self.pair_best[idx] = (weight, edge_index);
                    true
                } else {
                    false
                }
            };
            if !improved {
                return;
            }
        }
        self.bridge_heap.push(BridgeEntry {
            weight,
            edge_index,
            lu: a,
            lv: b,
        });
    }
}

/// Sums nonnegative edge costs with order-independent exact rounding.
#[inline]
fn sum_edge_costs(edges: &[usize], costs: &[f64]) -> Option<f64> {
    sum_nonneg_f64_exact(edges.iter().map(|&e| costs[e]))
}

/// Visits every finite undirected edge crossing two distinct Voronoi regions
/// once (`u < v`), invoking `on_edge(contracted_weight, edge_index, lu, lv)`.
/// Returns `true` if any boundary edge's contracted weight overflowed `f64`.
#[cfg(test)]
#[inline]
fn for_each_voronoi_boundary_edge(
    graph: &Graph,
    dijkstra: &DijkstraWorkspace,
    terminal_local: &EpochArray<usize>,
    mut on_edge: impl FnMut(Dist, usize, usize, usize),
) -> bool {
    let mut saw_overflow_boundary = false;
    for &u in dijkstra.settled_nodes() {
        let su = dijkstra
            .nearest_source(u)
            .expect("settled node must have Voronoi source");
        let du = dijkstra.dist(u).expect("settled node must have distance");
        let lu = terminal_local.get_or_default(su);
        graph.for_each_incident(u, |edge_index, v| {
            if u >= v {
                return;
            }
            let Some(sv) = dijkstra.nearest_source(v) else {
                return;
            };
            if su == sv {
                return;
            }
            let Some(weight) =
                dijkstra.compute_bridge_weight(graph, graph.edge_costs(), u, du, v, edge_index)
            else {
                saw_overflow_boundary = true;
                return;
            };
            let lv = terminal_local.get_or_default(sv);
            on_edge(weight, edge_index, lu, lv);
        });
    }
    saw_overflow_boundary
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{MehlhornScratch, SteinerTreeError, steiner_tree, sum_edge_costs};
    use crate::{Forest, Graph, shortest_path::DijkstraWorkspace};

    /// Exact minimum-cost Steiner tree oracle on small graphs (n <= 10) via
    /// exhaustive connected-subset enumeration + Kruskal MST per subset.
    fn exact_steiner_tree_cost(graph: &Graph, terminals: &[usize]) -> f64 {
        let n = graph.num_nodes();
        assert!(n <= 10);
        let mut term_mask = 0u32;
        for &t in terminals {
            term_mask |= 1u32 << t;
        }
        let endpoints = graph.endpoints();
        let costs = graph.edge_costs();
        let mut sorted_edges: Vec<usize> = (0..graph.num_edges()).collect();
        sorted_edges.sort_by(|&a, &b| costs[a].total_cmp(&costs[b]));

        let mut best = f64::INFINITY;
        for mask in 1u32..(1u32 << n) {
            if (mask & term_mask) != term_mask {
                continue;
            }
            let target_nodes = mask.count_ones() as usize;
            let mut parent: Vec<usize> = (0..n).collect();
            let find = |parent: &mut [usize], mut x: usize| {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            };
            let mut chosen = 0usize;
            let mut total = 0.0;
            for &e in &sorted_edges {
                let [u, v] = endpoints[e];
                if u == v || (mask & (1u32 << u)) == 0 || (mask & (1u32 << v)) == 0 {
                    continue;
                }
                let ru = find(&mut parent, u);
                let rv = find(&mut parent, v);
                if ru != rv {
                    parent[rv] = ru;
                    chosen += 1;
                    total += costs[e];
                    if chosen + 1 == target_nodes {
                        break;
                    }
                }
            }
            if chosen + 1 == target_nodes && total < best {
                best = total;
            }
        }
        best
    }

    fn assert_valid_leaf_minimal_steiner_tree(
        graph: &Arc<Graph>,
        terminals: &[usize],
        sol: &crate::Solution,
    ) {
        // Re-validate acyclicity & endpoints with checked Forest::new.
        let validated = Forest::new(
            Arc::clone(graph),
            sol.node_indices().to_vec(),
            sol.edge_indices().to_vec(),
        )
        .expect("Mehlhorn output must be a valid Forest");
        assert_eq!(validated.num_components(), 1);
        for &t in terminals {
            assert!(
                sol.node_indices().binary_search(&t).is_ok(),
                "terminal {t} missing from Steiner tree"
            );
        }
        let expected_cost = sum_edge_costs(sol.edge_indices(), graph.edge_costs())
            .expect("valid solution cost must be finite");
        assert!((sol.objective() - expected_cost).abs() <= 1e-12 * (1.0 + expected_cost));

        // Leaf minimality: every degree-1 node must be a terminal.
        if sol.node_indices().len() > 1 {
            let mut deg = vec![0usize; graph.num_nodes()];
            for &e in sol.edge_indices() {
                let [u, v] = graph.endpoints()[e];
                deg[u] += 1;
                deg[v] += 1;
            }
            for &node in sol.node_indices() {
                if deg[node] == 1 {
                    assert!(
                        terminals.contains(&node),
                        "non-terminal leaf {node} was not pruned"
                    );
                }
            }
        }
    }

    #[test]
    fn solves_star_parallel_zero_cost_and_single_terminal_cases() {
        // Star around hub X=3: A(0)-2-X(3), B(1)-1-X(3), C(2)-1-X(3), plus direct A-B=5, parallel B-X=9, self-loop.
        let graph = Arc::new(
            Graph::new(
                5,
                vec![[0, 3], [1, 3], [2, 3], [0, 1], [1, 3], [3, 3]],
                vec![2.0, 1.0, 1.0, 5.0, 9.0, 0.0],
            )
            .unwrap(),
        );
        let sol = steiner_tree(Arc::clone(&graph), &[0, 1, 2, 1]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&graph, &[0, 1, 2], &sol);
        assert_eq!(sol.node_indices(), &[0, 1, 2, 3]);
        assert_eq!(sol.objective(), 4.0);

        // Single terminal (with duplicates) returns singleton with 0.0 cost.
        let single = steiner_tree(Arc::clone(&graph), &[4, 4]).unwrap();
        assert_eq!(single.node_indices(), &[4]);
        assert!(single.edge_indices().is_empty());
        assert_eq!(single.objective(), 0.0);

        // Zero-cost chain of terminals preserves connectivity and exact 0.0 cost.
        let zero_graph =
            Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], vec![0.0, 0.0, 0.0]).unwrap());
        let zero_sol = steiner_tree(Arc::clone(&zero_graph), &[0, 2, 3]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&zero_graph, &[0, 2, 3], &zero_sol);
        assert_eq!(zero_sol.objective(), 0.0);
    }

    #[test]
    fn ignores_overflowing_irrelevant_boundaries_and_distinguishes_true_overflow() {
        // Finite direct bridge 0-1 (1.0), plus an overflowing detour 0-2 (1e308), 2-3 (1e308), 3-1 (1e308).
        let with_detour = Arc::new(
            Graph::new(
                4,
                vec![[0, 1], [0, 2], [2, 3], [3, 1]],
                vec![1.0, 1.0e308, 1.0e308, 1.0e308],
            )
            .unwrap(),
        );
        let sol = steiner_tree(Arc::clone(&with_detour), &[0, 1]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&with_detour, &[0, 1], &sol);
        assert_eq!(sol.node_indices(), &[0, 1]);
        assert_eq!(sol.edge_indices(), &[0]);
        assert_eq!(sol.objective(), 1.0);

        // Connected terminals whose ONLY path overflows -> CostOverflow (not DisconnectedTerminals).
        let only_overflow = Arc::new(
            Graph::new(
                4,
                vec![[0, 1], [1, 2], [2, 3]],
                vec![1.0e308, 1.0e308, 1.0e308],
            )
            .unwrap(),
        );
        assert_eq!(
            steiner_tree(only_overflow, &[0, 3]).unwrap_err(),
            SteinerTreeError::CostOverflow
        );

        // Truly disconnected terminals even with an unrelated overflowing edge -> DisconnectedTerminals.
        let disconnected_with_overflow = Arc::new(
            Graph::new(5, vec![[0, 1], [1, 2], [3, 4]], vec![1.0e308, 1.0e308, 1.0]).unwrap(),
        );
        assert_eq!(
            steiner_tree(disconnected_with_overflow, &[0, 3]).unwrap_err(),
            SteinerTreeError::DisconnectedTerminals
        );
    }

    #[test]
    fn rejects_invalid_and_disconnected_inputs() {
        let empty = Arc::new(Graph::new(0, vec![], vec![]).unwrap());
        assert_eq!(
            steiner_tree(empty, &[0]).unwrap_err(),
            SteinerTreeError::EmptyGraph
        );

        let graph = Arc::new(Graph::new(4, vec![[0, 1], [2, 3]], vec![1.0, 1.0]).unwrap());
        assert_eq!(
            steiner_tree(Arc::clone(&graph), &[]).unwrap_err(),
            SteinerTreeError::EmptyTerminals
        );
        assert_eq!(
            steiner_tree(Arc::clone(&graph), &[4]).unwrap_err(),
            SteinerTreeError::TerminalOutOfRange {
                node: 4,
                num_nodes: 4
            }
        );
        assert_eq!(
            steiner_tree(Arc::clone(&graph), &[0, 2]).unwrap_err(),
            SteinerTreeError::DisconnectedTerminals
        );
    }

    #[test]
    fn satisfies_mehlhorn_approximation_bound_and_workspace_reuse_on_randomized_graphs() {
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for case in 0..40 {
            let n = 6 + (next_u64() as usize % 4); // 6..=9
            let m = n + (next_u64() as usize % 12);
            let mut edges = Vec::with_capacity(m);
            let mut costs = Vec::with_capacity(m);
            // Ensure base connectivity via a random spanning tree.
            for v in 1..n {
                let u = next_u64() as usize % v;
                edges.push([u, v]);
                let c = if case % 5 == 0 {
                    (next_u64() % 4) as f64 // tied + zero weights
                } else {
                    0.5 + ((next_u64() % 1000) as f64) * 0.01
                };
                costs.push(c);
            }
            for _ in (n - 1)..m {
                let u = next_u64() as usize % n;
                let v = next_u64() as usize % n;
                edges.push([u, v]);
                let c = if case % 5 == 0 {
                    (next_u64() % 4) as f64
                } else {
                    0.5 + ((next_u64() % 1000) as f64) * 0.01
                };
                costs.push(c);
            }
            let graph = Arc::new(Graph::new(n, edges, costs).unwrap());
            let mut dijkstra = DijkstraWorkspace::new(graph.num_nodes());
            let mut scratch = MehlhornScratch::new(&graph);

            for _ in 0..6 {
                let k = 2 + (next_u64() as usize % (n - 1));
                let mut terminals = Vec::with_capacity(k);
                for _ in 0..k {
                    terminals.push(next_u64() as usize % n);
                }
                let sol = scratch.solve(&graph, &mut dijkstra, &terminals).unwrap();
                let oneshot = steiner_tree(Arc::clone(&graph), &terminals).unwrap();
                assert_eq!(sol.node_indices(), oneshot.node_indices());
                assert_eq!(sol.edge_indices(), oneshot.edge_indices());
                assert_eq!(sol.objective().to_bits(), oneshot.objective().to_bits());

                assert_valid_leaf_minimal_steiner_tree(&graph, &terminals, &sol);

                let mut uniq = terminals.clone();
                uniq.sort_unstable();
                uniq.dedup();
                if uniq.len() >= 2 {
                    let opt = exact_steiner_tree_cost(&graph, &uniq);
                    let bound = 2.0 * (1.0 - 1.0 / (uniq.len() as f64)) * opt + 1e-9;
                    assert!(
                        sol.objective() <= bound,
                        "case {case}: Mehlhorn cost {} exceeded 2*(1-1/k)*OPT = {bound} (OPT={opt})",
                        sol.objective()
                    );
                }
            }
        }
    }

    #[test]
    fn two_terminal_handles_asymmetric_paths_ties_and_unique_edge_order() {
        // Direct 0-3 (8.0) vs 2-hop 0-1-3 (6.0) vs 3-hop 0-1-2-3 (5.5), with parallel tie & self-loop.
        let asym = Arc::new(
            Graph::new(
                4,
                vec![
                    [0, 3], // 0: 8.0
                    [0, 1], // 1: 2.0
                    [1, 3], // 2: 4.0
                    [1, 2], // 3: 1.0
                    [2, 3], // 4: 2.5
                    [2, 3], // 5: 2.5 parallel tie
                    [1, 1], // 6: self-loop
                ],
                vec![8.0, 2.0, 4.0, 1.0, 2.5, 2.5, 0.0],
            )
            .unwrap(),
        );
        let fwd = steiner_tree(Arc::clone(&asym), &[0, 3]).unwrap();
        let rev = steiner_tree(Arc::clone(&asym), &[3, 0]).unwrap();
        let dup = steiner_tree(Arc::clone(&asym), &[3, 0, 3, 0]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&asym, &[0, 3], &fwd);
        assert_eq!(fwd.objective(), 5.5);
        assert_eq!(fwd.node_indices(), rev.node_indices());
        assert_eq!(fwd.edge_indices(), rev.edge_indices());
        assert_eq!(fwd.objective().to_bits(), rev.objective().to_bits());
        assert_eq!(fwd.node_indices(), dup.node_indices());
        assert_eq!(fwd.edge_indices(), dup.edge_indices());

        // Unique 3-edge path preserves bridge endpoint traversal order [1, 0, 2].
        let path =
            Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], vec![1.0, 1.0, 1.0]).unwrap());
        let path_sol = steiner_tree(Arc::clone(&path), &[0, 3]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&path, &[0, 3], &path_sol);
        assert_eq!(path_sol.edge_indices(), &[1, 0, 2]);
        assert_eq!(path_sol.objective(), 3.0);
    }

    #[test]
    fn two_terminal_explores_locally_on_zero_cost_and_grid_graphs() {
        use crate::multi_source_distances;

        // Zero-cost ring of 500 nodes: direct 0-cost bridge settles only the 2 terminals.
        let n_zero = 500;
        let z_edges: Vec<[usize; 2]> = (0..n_zero).map(|i| [i, (i + 1) % n_zero]).collect();
        let z_costs = vec![0.0; n_zero];
        let zero_ring = Arc::new(Graph::new(n_zero, z_edges, z_costs).unwrap());
        let mut dijkstra = DijkstraWorkspace::new(n_zero);
        let mut scratch = MehlhornScratch::new(&zero_ring);
        let z_sol = scratch.solve(&zero_ring, &mut dijkstra, &[10, 11]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&zero_ring, &[10, 11], &z_sol);
        assert_eq!(z_sol.objective(), 0.0);
        assert_eq!(dijkstra.settled_nodes().len(), 2);

        // Localized query on a 50x50 grid (2,500 vertices) settles only a tiny neighborhood.
        let side = 50usize;
        let n_grid = side * side;
        let mut g_edges = Vec::new();
        let mut g_costs = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                if c + 1 < side {
                    g_edges.push([u, u + 1]);
                    g_costs.push(1.0 + ((u % 7) as f64) * 0.1);
                }
                if r + 1 < side {
                    g_edges.push([u, u + side]);
                    g_costs.push(1.0 + (((u + 3) % 7) as f64) * 0.1);
                }
            }
        }
        let grid = Arc::new(Graph::new(n_grid, g_edges, g_costs).unwrap());
        let center = (side / 2) * side + (side / 2);
        let nearby = center + side + 1;
        let mut grid_dijk = DijkstraWorkspace::new(n_grid);
        let mut grid_scratch = MehlhornScratch::new(&grid);
        let local_sol = grid_scratch
            .solve(&grid, &mut grid_dijk, &[center, nearby])
            .unwrap();
        assert_valid_leaf_minimal_steiner_tree(&grid, &[center, nearby], &local_sol);
        let expected_dist = multi_source_distances(&grid, &[center], Some(&[nearby]), None)
            .unwrap()
            .distances()[0];
        assert!((local_sol.objective() - expected_dist).abs() <= 1e-12);
        assert!(
            grid_dijk.settled_nodes().len() < 32,
            "expected local exploration (<32 settled), got {}",
            grid_dijk.settled_nodes().len()
        );
    }

    #[test]
    fn two_terminal_exits_early_on_disconnected_components() {
        let side = 50usize;
        let n_grid = side * side;
        let mut g_edges = Vec::new();
        let mut g_costs = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                if c + 1 < side {
                    g_edges.push([u, u + 1]);
                    g_costs.push(1.0);
                }
                if r + 1 < side {
                    g_edges.push([u, u + side]);
                    g_costs.push(1.0);
                }
            }
        }
        // Attach a small disconnected 3-node component at n_grid..n_grid+3.
        let n_total = n_grid + 3;
        g_edges.push([n_grid, n_grid + 1]);
        g_costs.push(1.0);
        g_edges.push([n_grid + 1, n_grid + 2]);
        g_costs.push(1.0);
        let graph = Arc::new(Graph::new(n_total, g_edges, g_costs).unwrap());

        let center = (side / 2) * side + (side / 2);
        let mut dijkstra = DijkstraWorkspace::new(n_total);
        let mut scratch = MehlhornScratch::new(&graph);
        for pair in [[n_grid, center], [center, n_grid]] {
            let err = scratch.solve(&graph, &mut dijkstra, &pair).unwrap_err();
            assert_eq!(err, SteinerTreeError::DisconnectedTerminals);
            assert!(
                dijkstra.settled_nodes().len() < 32,
                "expected early disconnected exit (<32 settled), got {}",
                dijkstra.settled_nodes().len()
            );
        }
    }

    #[test]
    fn two_terminal_handles_representable_max_f64_path_without_false_overflow() {
        // Exact sum equals f64::MAX, though `(c1 + c2) + c0` overflows in naive f64 addition.
        let costs = vec![
            5.26997861866169e307,
            5.014558995967927e307,
            7.69239373399354e307,
        ];
        for bridge_endpoints in [[1, 2], [2, 1]] {
            let graph = Arc::new(
                Graph::new(4, vec![[0, 1], bridge_endpoints, [2, 3]], costs.clone()).unwrap(),
            );
            for pair in [[0, 3], [3, 0]] {
                let sol = steiner_tree(Arc::clone(&graph), &pair).unwrap();
                assert_valid_leaf_minimal_steiner_tree(&graph, &pair, &sol);
                assert_eq!(sol.node_indices(), &[0, 1, 2, 3]);
                assert_eq!(sol.objective(), f64::MAX);
            }
        }

        // Genuinely overflowing 2-hop path still reports CostOverflow.
        let two_hop_overflow =
            Arc::new(Graph::new(3, vec![[0, 1], [1, 2]], vec![1.0e308, 1.0e308]).unwrap());
        assert_eq!(
            steiner_tree(two_hop_overflow, &[0, 2]).unwrap_err(),
            SteinerTreeError::CostOverflow
        );
    }

    #[test]
    fn two_terminal_matches_single_source_dijkstra_on_randomized_graphs() {
        use crate::Solver;

        let mut seed = 0x2222_BEEF_9876_5432u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..30 {
            let n = 12 + (next_u64() as usize % 20);
            let m = n * 2 + (next_u64() as usize % 20);
            let mut edges = Vec::with_capacity(m);
            let mut costs = Vec::with_capacity(m);
            for v in 1..n {
                let u = next_u64() as usize % v;
                edges.push([u, v]);
                let c = if case % 3 == 0 {
                    (next_u64() % 4) as f64
                } else {
                    0.25 + ((next_u64() % 500) as f64) * 0.03
                };
                costs.push(c);
            }
            for _ in (n - 1)..m {
                edges.push([next_u64() as usize % n, next_u64() as usize % n]);
                let c = if case % 3 == 0 {
                    (next_u64() % 4) as f64
                } else {
                    0.25 + ((next_u64() % 500) as f64) * 0.03
                };
                costs.push(c);
            }
            let g = Arc::new(Graph::new(n, edges, costs).unwrap());
            let mut solver = Solver::new(Arc::clone(&g));

            for _ in 0..8 {
                let s = next_u64() as usize % n;
                let t = next_u64() as usize % n;
                if s == t {
                    continue;
                }
                let sol_st = solver.steiner_tree(&[s, t]).unwrap();
                let sol_ts = solver.steiner_tree(&[t, s]).unwrap();
                let dist = solver
                    .multi_source_distances(&[s], Some(&[t]), None)
                    .unwrap()
                    .distances()[0];
                assert_valid_leaf_minimal_steiner_tree(&g, &[s, t], &sol_st);
                assert!(
                    (sol_st.objective() - dist).abs() <= 1e-11 * (1.0 + dist),
                    "case {case}: two-terminal objective {} != exact shortest distance {dist}",
                    sol_st.objective()
                );
                assert_eq!(sol_st.node_indices(), sol_ts.node_indices());
                assert_eq!(sol_st.edge_indices(), sol_ts.edge_indices());
                assert_eq!(sol_st.objective().to_bits(), sol_ts.objective().to_bits());
            }
        }
    }

    #[test]
    fn steiner_tree_with_stats_reports_settled_and_scanned_counts_across_regimes() {
        use crate::Solver;

        // 5-node path 0-1-2-3-4 (8 half-edges total).
        let graph = Arc::new(
            Graph::new(
                5,
                vec![[0, 1], [1, 2], [2, 3], [3, 4]],
                vec![1.0, 1.0, 1.0, 1.0],
            )
            .unwrap(),
        );
        let mut solver = Solver::new(Arc::clone(&graph));

        // k >= 3: incremental Voronoi boundary discovery eliminates the separate boundary pass.
        let (sol3, stats3) = solver.steiner_tree_with_stats(&[0, 2, 4]).unwrap();
        assert_eq!(sol3.objective(), 4.0);
        assert_eq!(stats3.settled_vertices, 5);
        assert_eq!(stats3.dijkstra_scanned_edges, 8);
        assert_eq!(stats3.boundary_scanned_edges, 0);
        assert_eq!(stats3.scanned_edges, 8);

        // k == 2: localized bidirectional search, no separate boundary pass.
        let (sol2, stats2) = solver.steiner_tree_with_stats(&[0, 1]).unwrap();
        assert_eq!(sol2.objective(), 1.0);
        assert_eq!(stats2.settled_vertices, 2);
        assert_eq!(stats2.dijkstra_scanned_edges, 3); // deg(0)=1 + deg(1)=2
        assert_eq!(stats2.boundary_scanned_edges, 0);
        assert_eq!(stats2.scanned_edges, 3);

        // k == 1 after k >= 2 resets stats cleanly to 0 (no stale counts).
        let (sol1, stats1) = solver.steiner_tree_with_stats(&[3]).unwrap();
        assert_eq!(sol1.objective(), 0.0);
        assert_eq!(stats1.settled_vertices, 0);
        assert_eq!(stats1.scanned_edges, 0);
    }

    #[test]
    fn early_mehlhorn_matches_full_reference_exactly_on_continuous_graphs() {
        let mut seed = 0x4444_C0DE_1122_3344u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for case in 0..40 {
            let n = 24 + (next_u64() as usize % 64);
            let m = n * 2 + (next_u64() as usize % (n * 2));
            let mut edges = Vec::with_capacity(m);
            let mut costs = Vec::with_capacity(m);
            for v in 1..n {
                let u = next_u64() as usize % v;
                edges.push([u, v]);
                // Distinct continuous weights to eliminate ties.
                let base = 0.5 + ((next_u64() % 10_000) as f64) * 1e-3;
                costs.push(base + (edges.len() as f64) * 1e-7);
            }
            for _ in (n - 1)..m {
                edges.push([next_u64() as usize % n, next_u64() as usize % n]);
                let base = 0.5 + ((next_u64() % 10_000) as f64) * 1e-3;
                costs.push(base + (edges.len() as f64) * 1e-7);
            }
            let g = Arc::new(Graph::new(n, edges, costs).unwrap());
            let mut dijk_early = DijkstraWorkspace::new(n);
            let mut scratch_early = MehlhornScratch::new(&g);
            let mut dijk_full = DijkstraWorkspace::new(n);
            let mut scratch_full = MehlhornScratch::new(&g);

            for q in 0..5 {
                let k = 3 + (next_u64() as usize % 12).min(n - 3);
                let mut terms = Vec::with_capacity(k);
                while terms.len() < k {
                    let v = next_u64() as usize % n;
                    if !terms.contains(&v) {
                        terms.push(v);
                    }
                }
                let sol_early = scratch_early.solve(&g, &mut dijk_early, &terms).unwrap();
                let sol_full = scratch_full
                    .solve_full_reference(&g, &mut dijk_full, &terms)
                    .unwrap();

                assert_valid_leaf_minimal_steiner_tree(&g, &terms, &sol_early);
                assert_eq!(
                    sol_early.node_indices(),
                    sol_full.node_indices(),
                    "case {case} query {q}: node mismatch"
                );
                assert_eq!(
                    sol_early.edge_indices(),
                    sol_full.edge_indices(),
                    "case {case} query {q}: edge mismatch"
                );
                assert_eq!(
                    sol_early.objective().to_bits(),
                    sol_full.objective().to_bits(),
                    "case {case} query {q}: objective mismatch"
                );

                // Permuted terminal input order must yield bit-for-bit identical output.
                let mut rev_terms = terms.clone();
                rev_terms.reverse();
                let sol_rev = scratch_early
                    .solve(&g, &mut dijk_early, &rev_terms)
                    .unwrap();
                assert_eq!(sol_early.node_indices(), sol_rev.node_indices());
                assert_eq!(sol_early.edge_indices(), sol_rev.edge_indices());
                assert_eq!(
                    sol_early.objective().to_bits(),
                    sol_rev.objective().to_bits()
                );
            }
        }
    }

    #[test]
    fn early_mehlhorn_handles_tied_zero_cost_expensive_shortcut_and_large_k() {
        // 1. Expensive direct bridge (0-1 cost 10.0) beaten by 0-2 (2.0) and 1-2 (2.0),
        // with long tail of extra nodes off node 0 that must NOT be explored past d = 1.0.
        let mut edges = vec![[0, 1], [0, 3], [3, 2], [2, 4], [4, 1]];
        let mut costs = vec![10.0, 1.0, 1.0, 1.0, 1.0];
        // Attach a 200-node chain off vertex 0 with unit edges.
        let mut prev = 0;
        for node in 5..205 {
            edges.push([prev, node]);
            costs.push(1.0);
            prev = node;
        }
        let g = Arc::new(Graph::new(205, edges, costs).unwrap());
        let mut dijk = DijkstraWorkspace::new(205);
        let mut scratch = MehlhornScratch::new(&g);
        let sol = scratch.solve(&g, &mut dijk, &[0, 1, 2]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&g, &[0, 1, 2], &sol);
        assert_eq!(sol.objective(), 4.0);
        // True bottleneck is 2.0 -> stops at 2 * dist_u >= 2.0 (dist_u >= 1.0), settling <= 6 nodes!
        assert!(
            dijk.settled_nodes().len() <= 8,
            "expected early stop at true bottleneck 2.0 (<=8 settled), got {}",
            dijk.settled_nodes().len()
        );

        // 2. Large zero-cost ring with 4 adjacent terminals settles only the 4 terminals.
        let n_zero = 400;
        let z_edges: Vec<[usize; 2]> = (0..n_zero).map(|i| [i, (i + 1) % n_zero]).collect();
        let z_costs = vec![0.0; n_zero];
        let zero_ring = Arc::new(Graph::new(n_zero, z_edges, z_costs).unwrap());
        let mut z_dijk = DijkstraWorkspace::new(n_zero);
        let mut z_scratch = MehlhornScratch::new(&zero_ring);
        let z_sol = z_scratch
            .solve(&zero_ring, &mut z_dijk, &[50, 51, 52, 53])
            .unwrap();
        assert_valid_leaf_minimal_steiner_tree(&zero_ring, &[50, 51, 52, 53], &z_sol);
        assert_eq!(z_sol.objective(), 0.0);
        assert_eq!(z_dijk.settled_nodes().len(), 4);

        // 3. Large k > SMALL_K_DEDUP_LIMIT (k = 270 on a 300-node graph) matches full reference.
        let n_big = 300;
        let mut b_edges = Vec::new();
        let mut b_costs = Vec::new();
        for i in 0..(n_big - 1) {
            b_edges.push([i, i + 1]);
            b_costs.push(1.0 + (i as f64) * 1e-4);
            if i + 7 < n_big {
                b_edges.push([i, i + 7]);
                b_costs.push(2.5 + (i as f64) * 1.3e-4);
            }
        }
        let g_big = Arc::new(Graph::new(n_big, b_edges, b_costs).unwrap());
        let big_terms: Vec<usize> = (0..270).collect();
        let mut d_e = DijkstraWorkspace::new(n_big);
        let mut s_e = MehlhornScratch::new(&g_big);
        let mut d_f = DijkstraWorkspace::new(n_big);
        let mut s_f = MehlhornScratch::new(&g_big);
        let sol_e = s_e.solve(&g_big, &mut d_e, &big_terms).unwrap();
        let sol_f = s_f
            .solve_full_reference(&g_big, &mut d_f, &big_terms)
            .unwrap();
        assert_valid_leaf_minimal_steiner_tree(&g_big, &big_terms, &sol_e);
        assert_eq!(sol_e.node_indices(), sol_f.node_indices());
        assert_eq!(sol_e.edge_indices(), sol_f.edge_indices());
        assert_eq!(sol_e.objective().to_bits(), sol_f.objective().to_bits());
    }

    #[test]
    fn early_mehlhorn_explores_locally_on_grid_and_preserves_overflow_and_disconnection() {
        // 50x50 grid (2,500 vertices) + 5 nearby terminals -> settles tiny neighborhood.
        let side = 50usize;
        let n_grid = side * side;
        let mut edges = Vec::new();
        let mut costs = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                if c + 1 < side {
                    edges.push([u, u + 1]);
                    costs.push(1.0 + ((u % 13) as f64) * 0.07);
                }
                if r + 1 < side {
                    edges.push([u, u + side]);
                    costs.push(1.0 + (((u + 5) % 11) as f64) * 0.09);
                }
            }
        }
        let grid = Arc::new(Graph::new(n_grid, edges, costs).unwrap());
        let c = side / 2;
        let center = c * side + c;
        let terms = [
            center,
            center + 1,
            center + side,
            center + side + 2,
            center + 2 * side + 1,
        ];

        let mut d_early = DijkstraWorkspace::new(n_grid);
        let mut s_early = MehlhornScratch::new(&grid);
        let mut d_full = DijkstraWorkspace::new(n_grid);
        let mut s_full = MehlhornScratch::new(&grid);

        let sol_early = s_early.solve(&grid, &mut d_early, &terms).unwrap();
        let sol_full = s_full
            .solve_full_reference(&grid, &mut d_full, &terms)
            .unwrap();
        assert_eq!(sol_early.node_indices(), sol_full.node_indices());
        assert_eq!(sol_early.edge_indices(), sol_full.edge_indices());
        assert_eq!(
            sol_early.objective().to_bits(),
            sol_full.objective().to_bits()
        );
        assert!(
            d_early.settled_nodes().len() < 32,
            "expected local 5-terminal exploration (<32 settled), got {}",
            d_early.settled_nodes().len()
        );

        // 3 terminals where one is isolated -> DisconnectedTerminals immediately.
        let g_iso = Arc::new(Graph::new(4, vec![[0, 1], [1, 2]], vec![1.0, 1.0]).unwrap());
        assert_eq!(
            steiner_tree(g_iso, &[0, 1, 3]).unwrap_err(),
            SteinerTreeError::DisconnectedTerminals
        );

        // 3 terminals connected only via an overflowing bridge -> CostOverflow.
        let g_ovf = Arc::new(
            Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], vec![1.0, 1.0e308, 1.0e308]).unwrap(),
        );
        assert_eq!(
            steiner_tree(g_ovf, &[0, 1, 3]).unwrap_err(),
            SteinerTreeError::CostOverflow
        );

        // 3 terminals in 2 non-trivial disconnected components with unrelated overflow -> DisconnectedTerminals.
        let g_disc_ovf = Arc::new(
            Graph::new(5, vec![[0, 1], [1, 2], [3, 4]], vec![1.0e308, 1.0e308, 1.0]).unwrap(),
        );
        assert_eq!(
            steiner_tree(g_disc_ovf, &[0, 1, 3]).unwrap_err(),
            SteinerTreeError::DisconnectedTerminals
        );
    }

    #[test]
    fn early_mehlhorn_preserves_shared_steiner_tie_and_avoids_tie_overflow() {
        // Shared Steiner node 3 connects terminals [0, 1, 2] at total cost 3,
        // while direct edges 0-1 and 0-2 have equal contracted bridge weight 2
        // but expand to cost 4. Strict `< threshold` for positive weights must
        // settle node 3 before committing the weight-2 bridges.
        let edges = vec![[0, 3], [1, 3], [2, 3], [0, 1], [0, 2]];
        let g = Arc::new(Graph::new(4, edges.clone(), vec![1.0, 1.0, 1.0, 2.0, 2.0]).unwrap());
        let mut d_e = DijkstraWorkspace::new(4);
        let mut s_e = MehlhornScratch::new(&g);
        let mut d_f = DijkstraWorkspace::new(4);
        let mut s_f = MehlhornScratch::new(&g);

        let sol_e = s_e.solve(&g, &mut d_e, &[0, 1, 2]).unwrap();
        let sol_f = s_f.solve_full_reference(&g, &mut d_f, &[0, 1, 2]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&g, &[0, 1, 2], &sol_e);
        assert_eq!(sol_e.objective(), 3.0);
        assert_eq!(sol_e.node_indices(), sol_f.node_indices());
        assert_eq!(sol_e.edge_indices(), sol_f.edge_indices());

        // Scaled by 5e307: shared-Steiner solution is representable (1.5e308),
        // whereas picking 0-1 + 0-2 would overflow f64 (2.0e308 > f64::MAX).
        let g_big =
            Arc::new(Graph::new(4, edges, vec![5e307, 5e307, 5e307, 1e308, 1e308]).unwrap());
        let sol_big = steiner_tree(Arc::clone(&g_big), &[0, 1, 2]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&g_big, &[0, 1, 2], &sol_big);
        assert_eq!(sol_big.node_indices(), &[0, 1, 2, 3]);
        assert_eq!(sol_big.edge_indices(), &[1, 0, 2]);
        assert_eq!(sol_big.objective(), 1.5e308);
    }

    #[test]
    fn early_mehlhorn_matches_full_reference_on_randomized_unweighted_tied_and_zero_graphs() {
        let mut seed = 0x71ED_5EED_CAFE_BABEu64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Regimes: 0 = unweighted (all 1.0), 1 = tied positive integers ({1, 2, 3}),
        // 2 = mixed zero-cost ({0, 1, 2}).
        for case in 0..60 {
            let regime = case % 3;
            let n = 16 + (next_u64() as usize % 48);
            let m = n * 2 + (next_u64() as usize % (n * 2));
            let mut edges = Vec::with_capacity(m);
            let mut costs = Vec::with_capacity(m);
            let sample_cost = |rng: &mut dyn FnMut() -> u64| match regime {
                0 => 1.0,
                1 => (1 + (rng() % 3)) as f64,
                _ => (rng() % 3) as f64,
            };
            for v in 1..n {
                let u = next_u64() as usize % v;
                edges.push([u, v]);
                costs.push(sample_cost(&mut next_u64));
            }
            for _ in (n - 1)..m {
                edges.push([next_u64() as usize % n, next_u64() as usize % n]);
                costs.push(sample_cost(&mut next_u64));
            }

            let g = Arc::new(Graph::new(n, edges, costs).unwrap());
            let mut d_e = DijkstraWorkspace::new(n);
            let mut s_e = MehlhornScratch::new(&g);
            let mut d_f = DijkstraWorkspace::new(n);
            let mut s_f = MehlhornScratch::new(&g);

            for q in 0..4 {
                let k = 3 + (next_u64() as usize % 10).min(n - 3);
                let mut terms = Vec::with_capacity(k);
                while terms.len() < k {
                    let v = next_u64() as usize % n;
                    if !terms.contains(&v) {
                        terms.push(v);
                    }
                }
                let sol_e = s_e.solve(&g, &mut d_e, &terms).unwrap();
                let sol_f = s_f.solve_full_reference(&g, &mut d_f, &terms).unwrap();
                assert_valid_leaf_minimal_steiner_tree(&g, &terms, &sol_e);

                if regime < 2 {
                    // Positive-weight (unweighted and tied integer) graphs preserve exact
                    // full-Mehlhorn selection and objective.
                    assert_eq!(
                        sol_e.node_indices(),
                        sol_f.node_indices(),
                        "regime {regime} case {case} q {q}: node mismatch"
                    );
                    assert_eq!(
                        sol_e.edge_indices(),
                        sol_f.edge_indices(),
                        "regime {regime} case {case} q {q}: edge mismatch"
                    );
                    assert_eq!(
                        sol_e.objective().to_bits(),
                        sol_f.objective().to_bits(),
                        "regime {regime} case {case} q {q}: objective mismatch"
                    );
                } else {
                    // Mixed zero-cost graphs may stop early on zero-cost bridges, which
                    // never adds edge cost; verify determinism and objective parity.
                    let mut rev = terms.clone();
                    rev.reverse();
                    let sol_rev = s_e.solve(&g, &mut d_e, &rev).unwrap();
                    assert_eq!(sol_e.node_indices(), sol_rev.node_indices());
                    assert_eq!(sol_e.edge_indices(), sol_rev.edge_indices());
                    assert!(
                        (sol_e.objective() - sol_f.objective()).abs() <= 1e-12,
                        "regime 2 case {case} q {q}: objective {} vs ref {}",
                        sol_e.objective(),
                        sol_f.objective()
                    );
                }
            }
        }
    }

    #[test]
    fn near_f64_max_path_matches_multi_source_distances_across_permutations() {
        use crate::{multi_source_distances, shortest_path::ShortestPathError};

        let w = [
            5.26997861866169e307,
            5.014558995967927e307,
            7.69239373399354e307,
        ];
        for perm in [
            [w[0], w[1], w[2]],
            [w[0], w[2], w[1]],
            [w[1], w[0], w[2]],
            [w[1], w[2], w[0]],
            [w[2], w[0], w[1]],
            [w[2], w[1], w[0]],
        ] {
            let graph =
                Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], perm.to_vec()).unwrap());
            let sol = steiner_tree(Arc::clone(&graph), &[0, 3]).unwrap();
            assert_valid_leaf_minimal_steiner_tree(&graph, &[0, 3], &sol);
            assert_eq!(sol.objective(), f64::MAX);

            let dist = multi_source_distances(&graph, &[0], Some(&[3]), None).unwrap();
            assert_eq!(dist.distances(), &[f64::MAX]);
        }

        // Genuinely overflowing path fails consistently in both APIs.
        let overflow_graph = Arc::new(
            Graph::new(
                4,
                vec![[0, 1], [1, 2], [2, 3]],
                vec![w[1], w[2], w[0] + 2.0_f64.powi(971)],
            )
            .unwrap(),
        );
        assert_eq!(
            steiner_tree(Arc::clone(&overflow_graph), &[0, 3]).unwrap_err(),
            SteinerTreeError::CostOverflow
        );
        assert!(matches!(
            multi_source_distances(&overflow_graph, &[0], Some(&[3]), None),
            Err(ShortestPathError::DistanceOverflow { node: 3, .. })
        ));
    }

    #[test]
    fn mixed_scale_two_terminal_selects_direct_edge_and_reports_exact_chain_cost() {
        // 11-node graph: 10-edge chain [1e16, 1.0 * 8, 1e16] (exact 20_000_000_000_000_008)
        // vs direct edge (0, 10) = 20_000_000_000_000_004.
        let mut edges: Vec<[usize; 2]> = (0..10).map(|i| [i, i + 1]).collect();
        let mut costs = vec![1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e16];
        edges.push([0, 10]);
        costs.push(20_000_000_000_000_004.0);
        let graph = Arc::new(Graph::new(11, edges, costs).unwrap());

        for terminals in [[0, 10], [10, 0]] {
            let sol = steiner_tree(Arc::clone(&graph), &terminals).unwrap();
            assert_valid_leaf_minimal_steiner_tree(&graph, &terminals, &sol);
            assert_eq!(sol.node_indices(), &[0, 10]);
            assert_eq!(sol.edge_indices(), &[10]);
            assert_eq!(sol.objective(), 20_000_000_000_000_004.0);
        }

        // When direct edge is costlier (20_000_000_000_000_012), select the chain and
        // report its exact rounded sum 20_000_000_000_000_008.
        let mut edges2: Vec<[usize; 2]> = (0..10).map(|i| [i, i + 1]).collect();
        let mut costs2 = vec![1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e16];
        edges2.push([0, 10]);
        costs2.push(20_000_000_000_000_012.0);
        let graph2 = Arc::new(Graph::new(11, edges2, costs2).unwrap());

        let sol2 = steiner_tree(Arc::clone(&graph2), &[0, 10]).unwrap();
        assert_valid_leaf_minimal_steiner_tree(&graph2, &[0, 10], &sol2);
        assert_eq!(sol2.edge_indices().len(), 10);
        assert_eq!(sol2.objective(), 20_000_000_000_000_008.0);
    }

    fn next_permutation(slice: &mut [usize]) -> bool {
        let len = slice.len();
        if len < 2 {
            return false;
        }
        let mut i = len - 2;
        while slice[i] >= slice[i + 1] {
            if i == 0 {
                return false;
            }
            i -= 1;
        }
        let mut j = len - 1;
        while slice[j] <= slice[i] {
            j -= 1;
        }
        slice.swap(i, j);
        slice[i + 1..].reverse();
        true
    }

    #[test]
    fn wave1_midpoint_seven_node_graph_optimal_across_all_permutations_and_reversals() {
        use crate::{Solver, multi_source_distances};

        let a = 2.0_f64.powi(-53);
        let b = 2.0_f64.powi(-110);
        let base_edges = [
            [0, 1], // 0: 1.0
            [1, 2], // 1: a
            [2, 3], // 2: b
            [1, 4], // 3: a
            [4, 3], // 4: 0.0
            [3, 6], // 5: 3*a
            [6, 5], // 6: 4.0
        ];
        let base_costs = vec![1.0, a, b, a, 0.0, 3.0 * a, 4.0];

        // Canonical orientation check (both [0, 5] and [5, 0], one-shot and reused Solver).
        let canonical = Arc::new(Graph::new(7, base_edges.to_vec(), base_costs.clone()).unwrap());
        let mut solver = Solver::new(Arc::clone(&canonical));
        for terminals in [[0, 5], [5, 0]] {
            let sol = steiner_tree(Arc::clone(&canonical), &terminals).unwrap();
            assert_valid_leaf_minimal_steiner_tree(&canonical, &terminals, &sol);
            assert_eq!(sol.objective(), 5.0);
            let mut edges = sol.edge_indices().to_vec();
            edges.sort_unstable();
            assert_eq!(edges, vec![0, 3, 4, 5, 6]);

            let reused = solver.steiner_tree(&terminals).unwrap();
            assert_eq!(reused.objective(), 5.0);
            let mut reused_edges = reused.edge_indices().to_vec();
            reused_edges.sort_unstable();
            assert_eq!(reused_edges, vec![0, 3, 4, 5, 6]);
        }

        // Exhaustively verify all 7! = 5,040 vertex relabelings for both terminal
        // directions and multi_source_distances.
        let mut perm = [0, 1, 2, 3, 4, 5, 6];
        let mut count = 0usize;
        loop {
            let relabeled_edges: Vec<[usize; 2]> = base_edges
                .iter()
                .map(|&[u, v]| [perm[u], perm[v]])
                .collect();
            let graph = Arc::new(Graph::new(7, relabeled_edges, base_costs.clone()).unwrap());
            let s = perm[0];
            let t = perm[5];

            for terminals in [[s, t], [t, s]] {
                let sol = steiner_tree(Arc::clone(&graph), &terminals).unwrap();
                assert_eq!(
                    sol.objective(),
                    5.0,
                    "failed for perm {perm:?} terminals {terminals:?}"
                );
                let mut edges = sol.edge_indices().to_vec();
                edges.sort_unstable();
                assert_eq!(
                    edges,
                    vec![0, 3, 4, 5, 6],
                    "wrong route for perm {perm:?} terminals {terminals:?}"
                );
            }

            let dist = multi_source_distances(&graph, &[s], Some(&[t]), None).unwrap();
            assert_eq!(dist.distances(), &[5.0], "wrong distance for perm {perm:?}");

            count += 1;
            if !next_permutation(&mut perm) {
                break;
            }
        }
        assert_eq!(count, 5040);
    }

    #[test]
    fn maps_dijkstra_capacity_error_to_steiner_tree_error() {
        use super::map_capacity_err;
        use crate::shortest_path::ShortestPathError;

        let over = (u32::MAX as usize).saturating_add(1);
        let err = ShortestPathError::CapacityExceeded {
            requested: over,
            limit: u32::MAX as usize,
        };
        let mapped = map_capacity_err(err);
        assert_eq!(
            mapped,
            SteinerTreeError::CapacityExceeded {
                requested: over,
                limit: u32::MAX as usize,
            }
        );
        assert!(mapped.to_string().contains("exceeds supported limit"));
    }
}
