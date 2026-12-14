//! Mandatory-terminal Steiner tree approximation via Mehlhorn's Voronoi algorithm.
//!
//! Reference: Kurt Mehlhorn (1988), *"A faster approximation algorithm for the
//! Steiner problem in graphs"*, Information Processing Letters 27(3):125–128.
//!
//! Achieves a $2(1 - 1/|T|)$-approximation for undirected graphs with
//! nonnegative edge weights:
//! 1. Multi-source Voronoi Dijkstra from the $k = |T|$ terminals using
//!    [`crate::collections::IndexedMinHeap`] in $O((n + m) \log n)$ time.
//! 2. Contracted Voronoi boundary graph and Kruskal MST over the $k$ terminals:
//!    for $k \le 256$, parallel inter-region boundary edges are deduplicated to
//!    the cheapest edge per terminal pair in a reusable triangular table,
//!    reducing sorting to $O(b' \log b')$ with $b' \le \min(m, \binom{k}{2})$;
//!    for $k > 256$, all $b \le m$ boundary edges are sorted in $O(b \log b)$.
//! 3. Predecessor-path expansion of the $k - 1$ selected bridges. Because
//!    Voronoi regions are pairwise vertex-disjoint predecessor trees joined by
//!    a tree of $k - 1$ bridges, the expanded subgraph is already connected,
//!    acyclic, and leaf-minimal—no secondary MST or leaf-pruning pass is needed.
//!
//! Overall implementation complexity is $O((n + m) \log n + b' \log b')$
//! (compared to the theoretical $O(m + n \log n)$ bound using Fibonacci heaps
//! and radix-sort boundary deduplication).

use std::{fmt, sync::Arc};

use crate::{
    Forest, Graph, Solution,
    shortest_path::{DijkstraWorkspace, ShortestPathError},
    storage::{EpochArray, EpochSet},
};

/// Upper bound on terminal count `k` for using the $O(k^2)$ triangular
/// inter-region boundary deduplication table ($\binom{256}{2} = 32{,}640$ pairs).
const SMALL_K_DEDUP_LIMIT: usize = 256;

/// Failure during mandatory-terminal Steiner tree construction.
#[derive(Debug, PartialEq)]
pub enum SteinerTreeError {
    EmptyGraph,
    EmptyTerminals,
    TerminalOutOfRange { node: usize, num_nodes: usize },
    DisconnectedTerminals,
    CostOverflow,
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
        }
    }
}

impl std::error::Error for SteinerTreeError {}

/// Computes an approximate minimum-cost Steiner tree spanning `terminals` using
/// Mehlhorn's Voronoi algorithm.
///
/// Duplicate terminals are deduplicated. The returned [`Solution`] holds a
/// single-component leaf-minimal [`Forest`] whose [`Solution::objective`] is
/// the sum of selected edge costs.
pub fn steiner_tree(graph: Arc<Graph>, terminals: &[usize]) -> Result<Solution, SteinerTreeError> {
    let mut dijkstra = DijkstraWorkspace::new(graph.num_nodes());
    let mut scratch = MehlhornScratch::new(&graph);
    scratch.solve(&graph, &mut dijkstra, terminals)
}

/// Reusable Mehlhorn scratch buffers paired with a shared [`DijkstraWorkspace`].
#[derive(Debug)]
pub(crate) struct MehlhornScratch {
    num_nodes: usize,
    terminal_local: EpochArray<usize>,
    unique_terminals: Vec<usize>,
    pair_gen: Vec<u32>,
    pair_best: Vec<(f64, usize)>,
    pair_gen_counter: u32,
    touched_pairs: Vec<(usize, usize, usize)>,
    boundary_edges: Vec<(f64, usize, usize, usize)>,
    mst_bridges: Vec<usize>,
    uf_parent: Vec<usize>,
    uf_size: Vec<usize>,
    sub_node_seen: EpochSet,
    sub_edge_seen: EpochSet,
    sub_nodes: Vec<usize>,
    sub_edges: Vec<usize>,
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
            touched_pairs: Vec::new(),
            boundary_edges: Vec::new(),
            mst_bridges: Vec::new(),
            uf_parent: Vec::new(),
            uf_size: Vec::new(),
            sub_node_seen: EpochSet::new(num_nodes),
            sub_edge_seen: EpochSet::new(num_edges),
            sub_nodes: Vec::new(),
            sub_edges: Vec::new(),
        }
    }

    pub(crate) fn solve(
        &mut self,
        graph: &Arc<Graph>,
        dijkstra: &mut DijkstraWorkspace,
        terminals: &[usize],
    ) -> Result<Solution, SteinerTreeError> {
        debug_assert_eq!(graph.num_nodes(), self.num_nodes);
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

        // Step 1: Multi-source Voronoi Dijkstra from all mandatory terminals.
        // Overflow on distant irrelevant non-terminal paths does not invalidate
        // a finite Steiner tree among the terminals.
        dijkstra
            .search(graph, &self.unique_terminals, None, None, true, false)
            .map_err(|err| match err {
                ShortestPathError::DistanceOverflow { .. } => SteinerTreeError::CostOverflow,
                ShortestPathError::EmptyGraph => SteinerTreeError::EmptyGraph,
                ShortestPathError::EmptySources => SteinerTreeError::EmptyTerminals,
                ShortestPathError::SourceOutOfRange { node, num_nodes } => {
                    SteinerTreeError::TerminalOutOfRange { node, num_nodes }
                }
                ShortestPathError::TargetOutOfRange { .. }
                | ShortestPathError::InvalidCutoff { .. } => unreachable!(),
            })?;

        // Step 2: Contract Voronoi boundary edges (deduplicating per terminal pair
        // for small/moderate k) and compute Kruskal MST over 0..k.
        self.boundary_edges.clear();
        let costs = graph.edge_costs();
        let mut saw_overflow_boundary = false;

        if k <= SMALL_K_DEDUP_LIMIT {
            let num_pairs = k * (k - 1) / 2;
            if self.pair_gen.len() < num_pairs {
                self.pair_gen.resize(num_pairs, 0);
                self.pair_best.resize(num_pairs, (0.0, 0));
            }
            if self.pair_gen_counter == u32::MAX {
                self.pair_gen.fill(0);
                self.pair_gen_counter = 1;
            } else {
                self.pair_gen_counter += 1;
            }
            let cur_gen = self.pair_gen_counter;
            self.touched_pairs.clear();

            for &u in dijkstra.settled_nodes() {
                let su = dijkstra
                    .nearest_source(u)
                    .expect("settled node must have Voronoi source");
                let du = dijkstra
                    .distance(u)
                    .expect("settled node must have distance");
                let lu = self.terminal_local.get_or_default(su);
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
                    let dv = dijkstra
                        .distance(v)
                        .expect("settled neighbor must have distance");
                    let weight = du + costs[edge_index] + dv;
                    if !weight.is_finite() {
                        saw_overflow_boundary = true;
                        return;
                    }
                    let lv = self.terminal_local.get_or_default(sv);
                    let (a, b) = if lu < lv { (lu, lv) } else { (lv, lu) };
                    let idx = b * (b - 1) / 2 + a;
                    if self.pair_gen[idx] != cur_gen {
                        self.pair_gen[idx] = cur_gen;
                        self.pair_best[idx] = (weight, edge_index);
                        self.touched_pairs.push((a, b, idx));
                    } else {
                        let (best_w, best_e) = self.pair_best[idx];
                        if weight
                            .total_cmp(&best_w)
                            .then_with(|| edge_index.cmp(&best_e))
                            .is_lt()
                        {
                            self.pair_best[idx] = (weight, edge_index);
                        }
                    }
                });
            }

            self.boundary_edges.reserve(self.touched_pairs.len());
            for &(a, b, idx) in &self.touched_pairs {
                let (w, e) = self.pair_best[idx];
                self.boundary_edges.push((w, e, a, b));
            }
        } else {
            for &u in dijkstra.settled_nodes() {
                let su = dijkstra
                    .nearest_source(u)
                    .expect("settled node must have Voronoi source");
                let du = dijkstra
                    .distance(u)
                    .expect("settled node must have distance");
                let lu = self.terminal_local.get_or_default(su);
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
                    let dv = dijkstra
                        .distance(v)
                        .expect("settled neighbor must have distance");
                    let weight = du + costs[edge_index] + dv;
                    if !weight.is_finite() {
                        saw_overflow_boundary = true;
                        return;
                    }
                    let lv = self.terminal_local.get_or_default(sv);
                    self.boundary_edges.push((weight, edge_index, lu, lv));
                });
            }
        }

        self.boundary_edges
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        self.init_union_find(k);
        self.mst_bridges.clear();
        for i in 0..self.boundary_edges.len() {
            let (_, edge_index, lu, lv) = self.boundary_edges[i];
            if self.union_find_merge(lu, lv) {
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

        // Step 3: Expand the k - 1 selected bridge edges along Voronoi predecessor trees.
        // Because Voronoi regions are vertex-disjoint predecessor trees joined by a tree
        // of k - 1 bridges, the expanded subgraph is already connected, acyclic, and
        // leaf-minimal.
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

        let mut kept_nodes = self.sub_nodes.clone();
        kept_nodes.sort_unstable();
        let kept_edges = self.sub_edges.clone();

        let total_cost: f64 = kept_edges.iter().map(|&e| costs[e]).sum();
        if !total_cost.is_finite() {
            return Err(SteinerTreeError::CostOverflow);
        }

        let forest = Forest::new_unchecked(Arc::clone(graph), kept_nodes, kept_edges);
        Ok(Solution::from_parts(forest, total_cost))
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

    #[inline]
    fn union_find_root(&mut self, mut x: usize) -> usize {
        while self.uf_parent[x] != x {
            let gp = self.uf_parent[self.uf_parent[x]];
            self.uf_parent[x] = gp;
            x = gp;
        }
        x
    }

    #[inline]
    fn union_find_merge(&mut self, a: usize, b: usize) -> bool {
        let ra = self.union_find_root(a);
        let rb = self.union_find_root(b);
        if ra == rb {
            return false;
        }
        let (larger, smaller) = if self.uf_size[ra] >= self.uf_size[rb] {
            (ra, rb)
        } else {
            (rb, ra)
        };
        self.uf_parent[smaller] = larger;
        self.uf_size[larger] += self.uf_size[smaller];
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{MehlhornScratch, SteinerTreeError, steiner_tree};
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
        let expected_cost: f64 = sol
            .edge_indices()
            .iter()
            .map(|&e| graph.edge_costs()[e])
            .sum();
        assert!((sol.objective() - expected_cost).abs() <= 1e-12);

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
}
