//! Generation-stamped multi-source Dijkstra workspace over [`Graph`].

use std::fmt;

use crate::{
    Graph,
    collections::{IndexedMinHeap, NONE},
    forest::sum_nonneg_f64_exact,
    storage::{EpochArray, EpochSet},
};

/// Error returned by shortest-path queries.
#[derive(Debug, PartialEq)]
pub enum ShortestPathError {
    EmptyGraph,
    EmptySources,
    SourceOutOfRange { node: usize, num_nodes: usize },
    TargetOutOfRange { node: usize, num_nodes: usize },
    InvalidCutoff { cutoff: f64 },
    DistanceOverflow { node: usize, edge_index: usize },
}

impl fmt::Display for ShortestPathError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(formatter, "graph must contain at least one vertex"),
            Self::EmptySources => write!(formatter, "sources must contain at least one vertex"),
            Self::SourceOutOfRange { node, num_nodes } => {
                write!(
                    formatter,
                    "source vertex {node} is outside the range 0..{num_nodes}"
                )
            }
            Self::TargetOutOfRange { node, num_nodes } => {
                write!(
                    formatter,
                    "target vertex {node} is outside the range 0..{num_nodes}"
                )
            }
            Self::InvalidCutoff { cutoff } => write!(
                formatter,
                "distance cutoff {cutoff} must be finite and nonnegative"
            ),
            Self::DistanceOverflow { node, edge_index } => write!(
                formatter,
                "shortest-path distance to vertex {node} via edge {edge_index} exceeded finite f64 range"
            ),
        }
    }
}

impl std::error::Error for ShortestPathError {}

/// Result of a multi-source shortest-path traversal over a [`Graph`].
///
/// When queried without `targets`, entries correspond to vertices `0..num_nodes`.
/// When queried with `targets`, entries correspond positionally to `targets`.
/// Unreachable vertices (or vertices beyond `cutoff`) have distance
/// `f64::INFINITY` and `nearest_source(i) == None`.
#[derive(Debug, PartialEq)]
pub struct MultiSourceDistances {
    distances: Vec<f64>,
    nearest_sources: Vec<usize>,
}

impl MultiSourceDistances {
    pub fn len(&self) -> usize {
        self.distances.len()
    }

    pub fn is_empty(&self) -> bool {
        self.distances.is_empty()
    }

    /// Shortest distances from the nearest source.
    pub fn distances(&self) -> &[f64] {
        &self.distances
    }

    /// Nearest source vertex ID (Voronoi center) for entry `index`, or `None` if unreachable.
    #[inline]
    pub fn nearest_source(&self, index: usize) -> Option<usize> {
        let src = self.nearest_sources[index];
        if src == NONE { None } else { Some(src) }
    }

    /// Raw slice of nearest-source vertex IDs, using `usize::MAX` for unreachable entries.
    pub fn nearest_sources_raw(&self) -> &[usize] {
        &self.nearest_sources
    }
}

/// Computes shortest distances and nearest-source (Voronoi) labels from `sources`
/// across `graph`.
///
/// - When `targets` is `Some(targets)`, terminates early as soon as every distinct
///   target is settled and returns entries aligned with `targets` without
///   allocating an `O(num_nodes)` result array.
/// - When `cutoff` is `Some(limit)`, ignores paths longer than `limit`.
pub fn multi_source_distances(
    graph: &Graph,
    sources: &[usize],
    targets: Option<&[usize]>,
    cutoff: Option<f64>,
) -> Result<MultiSourceDistances, ShortestPathError> {
    let mut workspace = DijkstraWorkspace::new(graph.num_nodes());
    workspace.search(graph, sources, targets, cutoff, false, true)?;
    Ok(match targets {
        Some(tgts) => workspace.export_for_targets(tgts),
        None => workspace.export_dense(),
    })
}

/// Static-dispatch observer for incremental settled-to-settled Voronoi boundary
/// discovery and early termination in [`DijkstraWorkspace::search_voronoi_early`].
pub(crate) trait VoronoiEarlyObserver {
    /// Invoked with `threshold = 2.0 * dist_u` before settling the next heap
    /// vertex (and with `0.0` after expanding all sources). Return `true` to
    /// stop exploration immediately.
    fn on_threshold(&mut self, threshold: f64) -> bool;

    /// Invoked once for each finite settled-to-settled edge crossing two
    /// distinct Voronoi regions `(src_u, src_v)`.
    fn on_settled_bridge(&mut self, weight: f64, edge_index: usize, src_u: usize, src_v: usize);
}

/// Result of a targeted bidirectional Voronoi search between two distinct terminals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TwoTerminalSearch {
    /// Optimal bridge edge connecting the two settled Voronoi trees.
    Connected { edge_index: usize },
    /// No finite path connects the two terminals. If `saw_overflow` is `true`,
    /// an overflowing edge was encountered and the caller should check unweighted
    /// connectivity to distinguish overflow from true disconnection.
    NoFinitePath { saw_overflow: bool },
}

struct TwoTerminalState {
    b: usize,
    /// Number of vertices currently in the heap owned by `a` (`[0]`) and `b` (`[1]`).
    in_queue: [usize; 2],
    best: Option<(f64, usize)>,
    saw_cross_frontier: bool,
    saw_overflow: bool,
}

impl TwoTerminalState {
    /// Returns `true` when either side has exhausted its entire finite-reachable
    /// component without encountering an overflow or meeting the opposite frontier.
    #[inline]
    fn can_stop_disconnected(&self) -> bool {
        self.best.is_none()
            && !self.saw_cross_frontier
            && !self.saw_overflow
            && (self.in_queue[0] == 0 || self.in_queue[1] == 0)
    }
}

/// Reusable generation-stamped workspace for repeated multi-source Dijkstra queries.
///
/// Preserves OS `calloc` zero-pages for untouched vertices so bounded or
/// early-stopped queries scale with the explored neighborhood rather than `O(n)`.
#[derive(Debug)]
pub(crate) struct DijkstraWorkspace {
    num_nodes: usize,
    distances: EpochArray<f64>,
    nearest_source: EpochArray<usize>,
    predecessor: EpochArray<(usize, usize)>,
    settled: EpochSet,
    targets_remaining: EpochSet,
    overflow_reached: EpochSet,
    overflow_nodes: Vec<(usize, usize)>,
    overflow_visited: EpochSet,
    overflow_queue: Vec<(usize, usize)>,
    queue: IndexedMinHeap,
    settled_nodes: Vec<usize>,
}

impl DijkstraWorkspace {
    pub(crate) fn new(num_nodes: usize) -> Self {
        Self {
            num_nodes,
            distances: EpochArray::new(num_nodes),
            nearest_source: EpochArray::new(num_nodes),
            predecessor: EpochArray::new(num_nodes),
            settled: EpochSet::new(num_nodes),
            targets_remaining: EpochSet::new(num_nodes),
            overflow_reached: EpochSet::new(num_nodes),
            overflow_nodes: Vec::new(),
            overflow_visited: EpochSet::new(num_nodes),
            overflow_queue: Vec::new(),
            queue: IndexedMinHeap::with_capacities(0, num_nodes),
            settled_nodes: Vec::new(),
        }
    }

    /// Runs multi-source Dijkstra from `sources`.
    ///
    /// - When `targets` is `Some`, terminates as soon as every distinct target is settled.
    /// - When `cutoff` is `Some(limit)`, ignores paths longer than `limit` (including
    ///   overflowing paths, which strictly exceed any finite cutoff).
    /// - When `record_predecessors` is `true`, records `(parent_node, edge_index)` for
    ///   every non-source settled vertex so shortest paths can be reconstructed.
    /// - When `fail_on_unsettled_overflow` is `true` and `cutoff` is `None`, returns
    ///   [`ShortestPathError::DistanceOverflow`] if any requested vertex (any reachable
    ///   vertex when `targets` is `None`, or any target when `targets` is `Some`) is
    ///   reachable exclusively via overflowing paths. Overflowing alternative paths to
    ///   vertices that have a finite shortest path are ignored.
    pub(crate) fn search(
        &mut self,
        graph: &Graph,
        sources: &[usize],
        targets: Option<&[usize]>,
        cutoff: Option<f64>,
        record_predecessors: bool,
        fail_on_unsettled_overflow: bool,
    ) -> Result<(), ShortestPathError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        let num_nodes = self.num_nodes;
        if num_nodes == 0 {
            return Err(ShortestPathError::EmptyGraph);
        }
        if sources.is_empty() {
            return Err(ShortestPathError::EmptySources);
        }
        if let Some(limit) = cutoff
            && (!limit.is_finite() || limit < 0.0)
        {
            return Err(ShortestPathError::InvalidCutoff { cutoff: limit });
        }
        for &s in sources {
            if s >= num_nodes {
                return Err(ShortestPathError::SourceOutOfRange { node: s, num_nodes });
            }
        }
        if let Some(tgts) = targets {
            for &t in tgts {
                if t >= num_nodes {
                    return Err(ShortestPathError::TargetOutOfRange { node: t, num_nodes });
                }
            }
        }

        self.distances.reset();
        self.nearest_source.reset();
        if record_predecessors {
            self.predecessor.reset();
        }
        self.settled.reset();
        self.overflow_reached.reset();
        self.overflow_nodes.clear();
        self.queue.clear();
        self.settled_nodes.clear();

        let mut remaining_targets = 0usize;
        if let Some(tgts) = targets {
            self.targets_remaining.reset();
            for &t in tgts {
                if self.targets_remaining.insert(t) {
                    remaining_targets += 1;
                }
            }
            if remaining_targets == 0 {
                return Ok(());
            }
        }

        for &s in sources {
            if self.distances.try_insert(s, 0.0) {
                self.nearest_source.set(s, s);
                self.queue.insert(0.0, s);
            }
        }

        let costs = graph.edge_costs();

        while let Some((dist_u, u)) = self.queue.pop_min() {
            if let Some(limit) = cutoff
                && dist_u > limit
            {
                break;
            }
            self.settled.mark(u);
            self.settled_nodes.push(u);

            if targets.is_some() && self.targets_remaining.contains(u) {
                remaining_targets -= 1;
                if remaining_targets == 0 {
                    break;
                }
            }

            let src_u = self.nearest_source.get_or_default(u);
            graph.for_each_incident(u, |edge_index, v| {
                if self.settled.contains(v) {
                    return;
                }
                let cand = dist_u + costs[edge_index];
                if !cand.is_finite() {
                    // An overflowing path always exceeds any finite cutoff; when unbounded,
                    // defer reporting unless `v` (or a downstream target) has no finite path.
                    if cutoff.is_none() && self.overflow_reached.insert(v) {
                        self.overflow_nodes.push((v, edge_index));
                    }
                    return;
                }
                if let Some(limit) = cutoff
                    && cand > limit
                {
                    return;
                }

                if let Some(&cur_dist) = self.distances.get(v) {
                    if cand < cur_dist {
                        self.distances.set(v, cand);
                        self.nearest_source.set(v, src_u);
                        if record_predecessors {
                            self.predecessor.set(v, (u, edge_index));
                        }
                        self.queue.decrease_key(cand, v);
                    } else if cand == cur_dist {
                        // Never overwrite an original source's Voronoi ownership on a 0-cost tie.
                        let cur_src = self.nearest_source.get_or_default(v);
                        if cur_src == v {
                            return;
                        }
                        let better_tie = if src_u != cur_src {
                            src_u < cur_src
                        } else if record_predecessors {
                            edge_index < self.predecessor.get_or_default(v).1
                        } else {
                            false
                        };
                        if better_tie {
                            self.nearest_source.set(v, src_u);
                            if record_predecessors {
                                self.predecessor.set(v, (u, edge_index));
                            }
                        }
                    }
                } else {
                    self.distances.set(v, cand);
                    self.nearest_source.set(v, src_u);
                    if record_predecessors {
                        self.predecessor.set(v, (u, edge_index));
                    }
                    self.queue.insert(cand, v);
                }
            });
        }

        if fail_on_unsettled_overflow && cutoff.is_none() && !self.overflow_nodes.is_empty() {
            if targets.is_none() {
                for &(node, edge_index) in &self.overflow_nodes {
                    if !self.settled.contains(node) {
                        return Err(ShortestPathError::DistanceOverflow { node, edge_index });
                    }
                }
            } else if remaining_targets > 0 {
                self.check_overflow_reaches_target(graph)?;
            }
        }

        Ok(())
    }

    /// Runs balanced bidirectional Voronoi Dijkstra between two distinct vertices
    /// `s` and `t`, terminating early once `2 * dist_u >= best_weight` or once
    /// either side exhausts its finite-reachable component without meeting the
    /// other frontier.
    ///
    /// Canonicalizes `(min(s, t), max(s, t))` so results are deterministic and
    /// independent of terminal ordering. Only boundary edges whose endpoints are
    /// both settled are accepted, guaranteeing finalized, vertex-disjoint
    /// predecessor trees for path reconstruction.
    pub(crate) fn search_two_terminal(
        &mut self,
        graph: &Graph,
        s: usize,
        t: usize,
    ) -> TwoTerminalSearch {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        debug_assert!(s < self.num_nodes && t < self.num_nodes && s != t);

        let (a, b) = if s < t { (s, t) } else { (t, s) };

        self.distances.reset();
        self.nearest_source.reset();
        self.predecessor.reset();
        self.settled.reset();
        self.queue.clear();
        self.settled_nodes.clear();

        self.distances.set(a, 0.0);
        self.nearest_source.set(a, a);
        self.settled.mark(a);
        self.settled_nodes.push(a);

        self.distances.set(b, 0.0);
        self.nearest_source.set(b, b);
        self.settled.mark(b);
        self.settled_nodes.push(b);

        let mut state = TwoTerminalState {
            b,
            in_queue: [0, 0],
            best: None,
            saw_cross_frontier: false,
            saw_overflow: false,
        };

        // Expand both sources at distance 0 before entering the heap loop so
        // zero-cost neighbors of `a` with smaller IDs cannot starve `b`, and
        // direct (a, b) bridges are discovered immediately.
        self.relax_two_terminal_settled(graph, a, 0.0, a, &mut state);
        self.relax_two_terminal_settled(graph, b, 0.0, b, &mut state);

        if !state.can_stop_disconnected() {
            while let Some((dist_u, u)) = self.queue.pop_min() {
                // Proof of soundness: any simple a-to-b path not already containing a
                // settled-to-settled cross-Voronoi edge has two edge-disjoint subpaths
                // from `a` and `b` reaching unsettled frontier vertices whose tentative
                // distances are at least `dist_u`, so its total length is >= 2 * dist_u.
                if let Some((best_w, _)) = state.best
                    && 2.0 * dist_u >= best_w
                {
                    break;
                }

                self.settled.mark(u);
                self.settled_nodes.push(u);

                let src_u = self.nearest_source.get_or_default(u);
                let side_u = usize::from(src_u == b);
                state.in_queue[side_u] -= 1;

                self.relax_two_terminal_settled(graph, u, dist_u, src_u, &mut state);

                if state.can_stop_disconnected() {
                    break;
                }
            }
        }

        match state.best {
            Some((_, edge_index)) => TwoTerminalSearch::Connected { edge_index },
            None => TwoTerminalSearch::NoFinitePath {
                saw_overflow: state.saw_overflow,
            },
        }
    }

    /// Runs multi-source Voronoi Dijkstra from `unique_sources` (non-empty,
    /// distinct, sorted ascending, in range) with incremental settled-to-settled
    /// cross-Voronoi boundary discovery and observer-controlled early termination.
    ///
    /// - Expands all sources at distance `0.0` before entering the heap loop,
    ///   then invokes `observer.on_threshold(0.0)`.
    /// - Before settling each subsequent `(dist_u, u)`, invokes
    ///   `observer.on_threshold(2.0 * dist_u)`. Because every undiscovered
    ///   cross-Voronoi boundary edge has contracted weight `>= 2.0 * dist_u`,
    ///   returning `true` stops exploration immediately once the caller's MST is
    ///   provably complete.
    /// - Returns `true` if any relaxation or boundary weight overflowed `f64`.
    pub(crate) fn search_voronoi_early<O: VoronoiEarlyObserver>(
        &mut self,
        graph: &Graph,
        unique_sources: &[usize],
        observer: &mut O,
    ) -> bool {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
        debug_assert!(!unique_sources.is_empty());
        debug_assert!(unique_sources.windows(2).all(|w| w[0] < w[1]));

        self.distances.reset();
        self.nearest_source.reset();
        self.predecessor.reset();
        self.settled.reset();
        self.queue.clear();
        self.settled_nodes.clear();

        for &s in unique_sources {
            self.distances.set(s, 0.0);
            self.nearest_source.set(s, s);
            self.settled.mark(s);
            self.settled_nodes.push(s);
        }

        let mut saw_overflow = false;
        for &s in unique_sources {
            self.relax_voronoi_early_settled(graph, s, 0.0, s, true, &mut saw_overflow, observer);
        }

        if observer.on_threshold(0.0) {
            return saw_overflow;
        }

        while let Some((dist_u, u)) = self.queue.pop_min() {
            if observer.on_threshold(2.0 * dist_u) {
                break;
            }

            self.settled.mark(u);
            self.settled_nodes.push(u);

            let src_u = self.nearest_source.get_or_default(u);
            self.relax_voronoi_early_settled(
                graph,
                u,
                dist_u,
                src_u,
                false,
                &mut saw_overflow,
                observer,
            );
        }

        saw_overflow
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn relax_voronoi_early_settled<O: VoronoiEarlyObserver>(
        &mut self,
        graph: &Graph,
        u: usize,
        dist_u: f64,
        src_u: usize,
        is_initial_source: bool,
        saw_overflow: &mut bool,
        observer: &mut O,
    ) {
        let costs = graph.edge_costs();

        graph.for_each_incident(u, |edge_index, v| {
            if self.settled.contains(v) {
                let src_v = self.nearest_source.get_or_default(v);
                if src_v != src_u {
                    // During the initial distance-0 batch all sources are pre-marked
                    // settled; emit each direct terminal-terminal edge only once.
                    if is_initial_source && u >= v {
                        return;
                    }
                    let dist_v = self.distances.get_or_default(v);
                    let (d_lo, d_hi) = if u < v {
                        (dist_u, dist_v)
                    } else {
                        (dist_v, dist_u)
                    };
                    let mut weight = d_lo + costs[edge_index] + d_hi;
                    if !weight.is_finite() {
                        match sum_nonneg_f64_exact([d_lo, costs[edge_index], d_hi]) {
                            Some(exact_w) => weight = exact_w,
                            None => {
                                *saw_overflow = true;
                                return;
                            }
                        }
                    }
                    observer.on_settled_bridge(weight, edge_index, src_u, src_v);
                }
                return;
            }

            let cand = dist_u + costs[edge_index];
            if !cand.is_finite() {
                *saw_overflow = true;
                return;
            }

            if let Some(&cur_dist) = self.distances.get(v) {
                if cand < cur_dist {
                    self.distances.set(v, cand);
                    self.nearest_source.set(v, src_u);
                    self.predecessor.set(v, (u, edge_index));
                    self.queue.decrease_key(cand, v);
                } else if cand == cur_dist {
                    let cur_src = self.nearest_source.get_or_default(v);
                    let better_tie = if src_u != cur_src {
                        src_u < cur_src
                    } else {
                        edge_index < self.predecessor.get_or_default(v).1
                    };
                    if better_tie {
                        self.nearest_source.set(v, src_u);
                        self.predecessor.set(v, (u, edge_index));
                    }
                }
            } else {
                self.distances.set(v, cand);
                self.nearest_source.set(v, src_u);
                self.predecessor.set(v, (u, edge_index));
                self.queue.insert(cand, v);
            }
        });
    }

    #[inline]
    fn relax_two_terminal_settled(
        &mut self,
        graph: &Graph,
        u: usize,
        dist_u: f64,
        src_u: usize,
        state: &mut TwoTerminalState,
    ) {
        let costs = graph.edge_costs();
        let side_u = usize::from(src_u == state.b);

        graph.for_each_incident(u, |edge_index, v| {
            if self.settled.contains(v) {
                let src_v = self.nearest_source.get_or_default(v);
                if src_v != src_u {
                    let dist_v = self.distances.get_or_default(v);
                    let (d_lo, d_hi) = if u < v {
                        (dist_u, dist_v)
                    } else {
                        (dist_v, dist_u)
                    };
                    let mut weight = d_lo + costs[edge_index] + d_hi;
                    if !weight.is_finite() {
                        match sum_nonneg_f64_exact([d_lo, costs[edge_index], d_hi]) {
                            Some(exact_w) => weight = exact_w,
                            None => {
                                state.saw_overflow = true;
                                return;
                            }
                        }
                    }
                    let replace = match state.best {
                        None => true,
                        Some((best_w, best_e)) => weight
                            .total_cmp(&best_w)
                            .then_with(|| edge_index.cmp(&best_e))
                            .is_lt(),
                    };
                    if replace {
                        state.best = Some((weight, edge_index));
                    }
                }
                return;
            }

            let cand = dist_u + costs[edge_index];
            if !cand.is_finite() {
                state.saw_overflow = true;
                return;
            }

            if let Some(&cur_dist) = self.distances.get(v) {
                let cur_src = self.nearest_source.get_or_default(v);
                if cur_src != src_u {
                    state.saw_cross_frontier = true;
                }
                if cand < cur_dist {
                    self.distances.set(v, cand);
                    if cur_src != src_u {
                        let old_side = usize::from(cur_src == state.b);
                        state.in_queue[old_side] -= 1;
                        state.in_queue[side_u] += 1;
                        self.nearest_source.set(v, src_u);
                    }
                    self.predecessor.set(v, (u, edge_index));
                    self.queue.decrease_key(cand, v);
                } else if cand == cur_dist {
                    let better_tie = if src_u != cur_src {
                        src_u < cur_src
                    } else {
                        edge_index < self.predecessor.get_or_default(v).1
                    };
                    if better_tie {
                        if cur_src != src_u {
                            let old_side = usize::from(cur_src == state.b);
                            state.in_queue[old_side] -= 1;
                            state.in_queue[side_u] += 1;
                            self.nearest_source.set(v, src_u);
                        }
                        self.predecessor.set(v, (u, edge_index));
                    }
                }
            } else {
                self.distances.set(v, cand);
                self.nearest_source.set(v, src_u);
                self.predecessor.set(v, (u, edge_index));
                self.queue.insert(cand, v);
                state.in_queue[side_u] += 1;
            }
        });
    }

    #[cold]
    #[inline(never)]
    fn check_overflow_reaches_target(&mut self, graph: &Graph) -> Result<(), ShortestPathError> {
        self.overflow_visited.reset();
        self.overflow_queue.clear();
        for &(node, edge_index) in &self.overflow_nodes {
            if !self.settled.contains(node) && self.overflow_visited.insert(node) {
                if self.targets_remaining.contains(node) {
                    return Err(ShortestPathError::DistanceOverflow { node, edge_index });
                }
                self.overflow_queue.push((node, edge_index));
            }
        }
        let mut cursor = 0;
        while cursor < self.overflow_queue.len() {
            let (u, _) = self.overflow_queue[cursor];
            cursor += 1;
            let mut hit: Option<(usize, usize)> = None;
            graph.for_each_incident(u, |edge_index, v| {
                if hit.is_some() || self.settled.contains(v) || !self.overflow_visited.insert(v) {
                    return;
                }
                if self.targets_remaining.contains(v) {
                    hit = Some((v, edge_index));
                } else {
                    self.overflow_queue.push((v, edge_index));
                }
            });
            if let Some((node, edge_index)) = hit {
                return Err(ShortestPathError::DistanceOverflow { node, edge_index });
            }
        }
        Ok(())
    }

    /// Vertices settled during the last search in nondecreasing distance order.
    #[inline]
    pub(crate) fn settled_nodes(&self) -> &[usize] {
        &self.settled_nodes
    }

    /// Returns whether any unsettled vertex was reached via an overflowing edge.
    #[cfg(test)]
    #[inline]
    pub(crate) fn has_unsettled_overflow(&self) -> bool {
        self.overflow_nodes
            .iter()
            .any(|&(node, _)| !self.settled.contains(node))
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn is_settled(&self, node: usize) -> bool {
        self.settled.contains(node)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn distance(&self, node: usize) -> Option<f64> {
        if self.settled.contains(node) {
            Some(self.distances.get_or_default(node))
        } else {
            None
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn nearest_source(&self, node: usize) -> Option<usize> {
        if self.settled.contains(node) {
            Some(self.nearest_source.get_or_default(node))
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn predecessor(&self, node: usize) -> Option<(usize, usize)> {
        self.predecessor.get(node).copied()
    }

    /// Materializes dense `distances` and `nearest_sources` arrays for all `0..num_nodes`.
    pub(crate) fn export_dense(&self) -> MultiSourceDistances {
        let mut distances = vec![f64::INFINITY; self.num_nodes];
        let mut nearest_sources = vec![NONE; self.num_nodes];
        for &node in &self.settled_nodes {
            distances[node] = self.distances.get_or_default(node);
            nearest_sources[node] = self.nearest_source.get_or_default(node);
        }
        MultiSourceDistances {
            distances,
            nearest_sources,
        }
    }

    /// Materializes sparse `distances` and `nearest_sources` aligned with `targets`.
    pub(crate) fn export_for_targets(&self, targets: &[usize]) -> MultiSourceDistances {
        let mut distances = Vec::with_capacity(targets.len());
        let mut nearest_sources = Vec::with_capacity(targets.len());
        for &node in targets {
            if self.settled.contains(node) {
                distances.push(self.distances.get_or_default(node));
                nearest_sources.push(self.nearest_source.get_or_default(node));
            } else {
                distances.push(f64::INFINITY);
                nearest_sources.push(NONE);
            }
        }
        MultiSourceDistances {
            distances,
            nearest_sources,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DijkstraWorkspace, ShortestPathError, multi_source_distances};
    use crate::Graph;

    #[test]
    fn computes_voronoi_distances_cutoff_early_stop_and_predecessors() {
        // 0 --1-- 1 --2-- 2 --1-- 3    4 (isolated)
        //          \--0-- 5 (zero-cost edge between source 5 and node 1)
        let graph = Graph::new(
            6,
            vec![[0, 1], [1, 2], [2, 3], [1, 5], [0, 1]],
            vec![1.0, 2.0, 1.0, 0.0, 5.0],
        )
        .unwrap();

        let res = multi_source_distances(&graph, &[0, 3], None, None).unwrap();
        assert_eq!(res.distances(), &[0.0, 1.0, 1.0, 0.0, f64::INFINITY, 1.0]);
        assert_eq!(res.nearest_source(0), Some(0));
        assert_eq!(res.nearest_source(1), Some(0));
        assert_eq!(res.nearest_source(2), Some(3));
        assert_eq!(res.nearest_source(3), Some(3));
        assert_eq!(res.nearest_source(4), None);
        assert_eq!(res.nearest_source(5), Some(0));

        // Target-limited query returns compact aligned output.
        let targeted = multi_source_distances(&graph, &[0, 3], Some(&[4, 2, 1, 2]), None).unwrap();
        assert_eq!(targeted.distances(), &[f64::INFINITY, 1.0, 1.0, 1.0]);
        assert_eq!(targeted.nearest_source(0), None);
        assert_eq!(targeted.nearest_source(1), Some(3));
        assert_eq!(targeted.nearest_source(2), Some(0));
        assert_eq!(targeted.nearest_source(3), Some(3));

        // Empty targets returns empty output cleanly.
        let empty_t = multi_source_distances(&graph, &[0], Some(&[]), None).unwrap();
        assert!(empty_t.is_empty());

        // Cutoff stops beyond distance 1.0.
        let mut ws = DijkstraWorkspace::new(graph.num_nodes());
        ws.search(&graph, &[0], None, Some(1.0), true, true)
            .unwrap();
        assert_eq!(ws.distance(0), Some(0.0));
        assert_eq!(ws.distance(1), Some(1.0));
        assert_eq!(ws.distance(5), Some(1.0));
        assert_eq!(ws.distance(2), None);
        assert_eq!(ws.predecessor(0), None);
        assert_eq!(ws.predecessor(1), Some((0, 0)));
        assert_eq!(ws.predecessor(5), Some((1, 3)));

        // Early target termination stops without settling farther nodes.
        ws.search(&graph, &[0], Some(&[1]), None, false, true)
            .unwrap();
        assert_eq!(ws.distance(1), Some(1.0));
        assert!(!ws.is_settled(3));

        // Zero-cost tie between two sources preserves each source's own Voronoi ownership.
        let zero_graph = Graph::new(3, vec![[0, 1], [1, 2]], vec![0.0, 1.0]).unwrap();
        let mut ws2 = DijkstraWorkspace::new(3);
        ws2.search(&zero_graph, &[0, 1], None, None, true, true)
            .unwrap();
        assert_eq!(ws2.nearest_source(0), Some(0));
        assert_eq!(ws2.nearest_source(1), Some(1));
        assert_eq!(ws2.predecessor(1), None);
    }

    #[test]
    fn ignores_overflowing_irrelevant_paths_and_reports_true_overflows() {
        // Audit regression: 0-1 (1e308), 0-2 (1.1e308), 1-2 (1e308).
        // Alternative path 0->1->2 overflows, but direct edge 0->2 is finite.
        let triangle = Graph::new(
            3,
            vec![[0, 1], [0, 2], [1, 2]],
            vec![1.0e308, 1.1e308, 1.0e308],
        )
        .unwrap();
        let res = multi_source_distances(&triangle, &[0], None, None).unwrap();
        assert_eq!(res.distances(), &[0.0, 1.0e308, 1.1e308]);
        assert_eq!(res.nearest_source(2), Some(0));

        let cut = multi_source_distances(&triangle, &[0], None, Some(1.0e308)).unwrap();
        assert_eq!(cut.distances(), &[0.0, 1.0e308, f64::INFINITY]);

        // Chain where node 3 is only reachable through an overflowing intermediate path.
        // Node 4 is isolated.
        let chain =
            Graph::new(5, vec![[0, 1], [1, 2], [2, 3]], vec![1.0e308, 1.0e308, 1.0]).unwrap();
        // Querying target=1 (finite) or target=4 (truly unreachable) succeeds.
        let ok_t1 = multi_source_distances(&chain, &[0], Some(&[1, 4]), None).unwrap();
        assert_eq!(ok_t1.distances(), &[1.0e308, f64::INFINITY]);
        // Querying with finite cutoff succeeds cleanly.
        let ok_cut = multi_source_distances(&chain, &[0], None, Some(1.5e308)).unwrap();
        assert_eq!(
            ok_cut.distances(),
            &[0.0, 1.0e308, f64::INFINITY, f64::INFINITY, f64::INFINITY]
        );
        // Querying target=3 (reachable only via overflow) or unbounded full graph fails.
        assert!(matches!(
            multi_source_distances(&chain, &[0], Some(&[3]), None),
            Err(ShortestPathError::DistanceOverflow { node: 3, .. })
        ));
        assert!(matches!(
            multi_source_distances(&chain, &[0], None, None),
            Err(ShortestPathError::DistanceOverflow { node: 2, .. })
        ));
    }

    #[test]
    fn rejects_invalid_inputs_and_overflow() {
        let empty = Graph::new(0, vec![], vec![]).unwrap();
        assert_eq!(
            multi_source_distances(&empty, &[0], None, None),
            Err(ShortestPathError::EmptyGraph)
        );

        let graph = Graph::new(3, vec![[0, 1], [1, 2]], vec![f64::MAX, f64::MAX]).unwrap();
        assert_eq!(
            multi_source_distances(&graph, &[], None, None),
            Err(ShortestPathError::EmptySources)
        );
        assert_eq!(
            multi_source_distances(&graph, &[3], None, None),
            Err(ShortestPathError::SourceOutOfRange {
                node: 3,
                num_nodes: 3
            })
        );
        assert_eq!(
            multi_source_distances(&graph, &[0], Some(&[3]), None),
            Err(ShortestPathError::TargetOutOfRange {
                node: 3,
                num_nodes: 3
            })
        );
        assert_eq!(
            multi_source_distances(&graph, &[0], None, Some(-1.0)),
            Err(ShortestPathError::InvalidCutoff { cutoff: -1.0 })
        );
        assert_eq!(
            multi_source_distances(&graph, &[0], None, None),
            Err(ShortestPathError::DistanceOverflow {
                node: 2,
                edge_index: 1
            })
        );
    }
}
