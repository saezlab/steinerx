use std::{cmp::Ordering, fmt, sync::Arc};

use super::{Forest, exact_payoff::ExactPayoff};
use crate::{Graph, GrowthResult, Problem, growth::InactiveMergeEvent};

const NONE: usize = usize::MAX;

/// Reusable scratch buffers for allocation-free strong and GW pruning inside
/// [`crate::growth::GrowthWorkspace`].
#[derive(Debug, Default)]
pub(crate) struct PruneScratch {
    dense_to_local: Vec<usize>,
    offsets: Vec<usize>,
    next: Vec<usize>,
    local_edges: Vec<(usize, usize)>,
    adj_strong: Vec<(usize, usize)>,
    adj_gw: Vec<usize>,
    payoffs: Vec<ExactPayoff>,
    visited: Vec<bool>,
    parent_edge: Vec<Option<(usize, usize)>>,
    branch_profitable: Vec<bool>,
    kept_nodes_mask: Vec<bool>,
    kept_edges_mask: Vec<bool>,
    order: Vec<usize>,
    node_deleted: Vec<bool>,
}

/// Finds the best nonempty subtree of each component in the candidate forest.
///
/// The candidate must belong to the same graph instance as `problem`, have the
/// requested number of components, and include the required vertex if present.
/// The returned forest uses the candidate's graph and original edge IDs.
pub fn strong_prune(candidate: &Forest, problem: &Problem) -> Result<Forest, PruneError> {
    if !Arc::ptr_eq(candidate.graph_arc(), problem.graph_arc()) {
        return Err(PruneError::GraphMismatch);
    }
    let expected_components = problem.num_trees();
    let actual_components = candidate.num_components();
    if actual_components != expected_components {
        return Err(PruneError::ComponentCountMismatch {
            expected: expected_components,
            actual: actual_components,
        });
    }
    let required = match problem.required_node() {
        Some(node) => Some(
            candidate
                .node_indices
                .binary_search(&node)
                .map_err(|_| PruneError::MissingRequiredNode(node))?,
        ),
        None => None,
    };

    let prizes = problem.prizes();
    let mut scratch = PruneScratch::default();
    let mut out_nodes = Vec::new();
    let mut out_edges = Vec::new();
    strong_prune_into(
        candidate.graph(),
        candidate.graph().edge_costs(),
        candidate.node_indices(),
        candidate.edge_indices(),
        required,
        |node| prizes[node],
        &mut scratch,
        &mut out_nodes,
        &mut out_edges,
    )?;
    Ok(Forest::new_unchecked(
        Arc::clone(candidate.graph_arc()),
        out_nodes,
        out_edges,
    ))
}

/// Shared exact optimal subtree DP for both stateless `strong_prune` and the
/// reusable sparse `Solver` workspace, writing directly into reusable buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn strong_prune_into<F>(
    graph: &Graph,
    costs: &[f64],
    candidate_nodes: &[usize],
    candidate_edges: &[usize],
    required: Option<usize>,
    mut prize_of: F,
    scratch: &mut PruneScratch,
    out_nodes: &mut Vec<usize>,
    out_edges: &mut Vec<usize>,
) -> Result<(), PruneError>
where
    F: FnMut(usize) -> f64,
{
    let num_nodes = candidate_nodes.len();
    let num_edges = candidate_edges.len();

    let node_to_local = NodeToLocal::prepare(
        graph.num_nodes(),
        candidate_nodes,
        &mut scratch.dense_to_local,
    );
    build_candidate_csr_into(
        graph.endpoints(),
        candidate_nodes.len(),
        candidate_edges,
        &node_to_local,
        (0, 0),
        |neighbor, edge| (neighbor, edge),
        &mut scratch.offsets,
        &mut scratch.next,
        &mut scratch.local_edges,
        &mut scratch.adj_strong,
    );

    scratch.payoffs.clear();
    scratch.payoffs.reserve(num_nodes);
    for &node in candidate_nodes {
        scratch
            .payoffs
            .push(ExactPayoff::from_nonneg_f64(prize_of(node)));
    }
    scratch.visited.clear();
    scratch.visited.resize(num_nodes, false);
    scratch.parent_edge.clear();
    scratch.parent_edge.resize(num_nodes, None);
    scratch.branch_profitable.clear();
    scratch.branch_profitable.resize(num_nodes, false);
    scratch.kept_nodes_mask.clear();
    scratch.kept_nodes_mask.resize(num_nodes, false);
    scratch.kept_edges_mask.clear();
    scratch.kept_edges_mask.resize(num_edges, false);

    let offsets = &scratch.offsets;
    let adjacency = &scratch.adj_strong;
    let payoffs = &mut scratch.payoffs;
    let visited = &mut scratch.visited;
    let parent_edge = &mut scratch.parent_edge;
    let branch_profitable = &mut scratch.branch_profitable;
    let kept_nodes = &mut scratch.kept_nodes_mask;
    let kept_edges = &mut scratch.kept_edges_mask;
    let order = &mut scratch.order;

    // Visit the required vertex's component first so its traversal starts there.
    for root in required.into_iter().chain(0..num_nodes) {
        if visited[root] {
            continue;
        }
        order.clear();
        order.push(root);
        visited[root] = true;
        let mut cursor = 0;
        while cursor < order.len() {
            let node = order[cursor];
            cursor += 1;
            for &(neighbor, edge) in &adjacency[offsets[node]..offsets[node + 1]] {
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    parent_edge[neighbor] = Some((node, edge));
                    order.push(neighbor);
                }
            }
        }

        // A connected subtree has one vertex closest to the traversal root.
        // Its best payoff is its prize plus the profitable branches below it.
        let is_rooted = required == Some(root);
        let mut best = root;
        let mut best_payoff = ExactPayoff::from_nonneg_f64(0.0);
        let mut has_best = false;
        for &node in order.iter().rev() {
            if !is_rooted
                && (!has_best
                    || match payoffs[node].cmp_exact(&best_payoff) {
                        Ordering::Greater => true,
                        Ordering::Equal => node < best,
                        Ordering::Less => false,
                    })
            {
                best = node;
                best_payoff = payoffs[node].clone();
                has_best = true;
            }
            if let Some((parent, edge)) = parent_edge[node] {
                let payoff =
                    std::mem::replace(&mut payoffs[node], ExactPayoff::from_nonneg_f64(0.0));
                if let Some(gain) = payoff.into_positive_gain(costs[candidate_edges[edge]]) {
                    branch_profitable[node] = true;
                    if is_rooted && parent == root {
                        continue;
                    }
                    payoffs[parent]
                        .add_assign(gain)
                        .map_err(|()| PruneError::PayoffOverflow(candidate_nodes[parent]))?;
                }
            }
        }

        let start = if is_rooted { root } else { best };
        kept_nodes[start] = true;
        for &node in order.iter() {
            let Some((parent, edge)) = parent_edge[node] else {
                continue;
            };
            if kept_nodes[parent] && branch_profitable[node] {
                kept_nodes[node] = true;
                kept_edges[edge] = true;
            }
        }
    }

    out_nodes.clear();
    for (&node, &keep) in candidate_nodes.iter().zip(kept_nodes.iter()) {
        if keep {
            out_nodes.push(node);
        }
    }
    out_edges.clear();
    for (&edge, &keep) in candidate_edges.iter().zip(kept_edges.iter()) {
        if keep {
            out_edges.push(edge);
        }
    }
    Ok(())
}

/// Abstraction over cluster necessity tracking for Goemans-Williamson reverse-delete pruning.
pub(crate) trait NecessaryClusters {
    fn is_necessary(&self, cluster_index: usize) -> bool;
    fn mark_path_necessary(&mut self, start_node: usize);
}

struct DenseNecessaryClusters<'a> {
    merged_into: &'a [usize],
    necessary: Vec<bool>,
}

impl NecessaryClusters for DenseNecessaryClusters<'_> {
    #[inline]
    fn is_necessary(&self, cluster_index: usize) -> bool {
        self.necessary[cluster_index]
    }

    fn mark_path_necessary(&mut self, start_node: usize) {
        let mut cur = start_node;
        while !self.necessary[cur] {
            self.necessary[cur] = true;
            let next = self.merged_into[cur];
            if next == NONE {
                return;
            }
            cur = next;
        }
    }
}

/// Applies Goemans-Williamson reverse-delete pruning using the growth history.
///
/// Allocates fresh local state on each call so `growth` can be borrowed
/// repeatedly and combined with [`strong_prune`].
pub fn gw_prune(growth: &GrowthResult) -> Result<Forest, PruneError> {
    let mut necessary = DenseNecessaryClusters {
        merged_into: &growth.merged_into,
        necessary: vec![false; growth.merged_into.len()],
    };
    let mut queue = Vec::new();
    let mut scratch = PruneScratch::default();
    let mut out_nodes = Vec::new();
    let mut out_edges = Vec::new();
    let candidate = growth.candidate();
    gw_prune_into(
        candidate.graph(),
        candidate.node_indices(),
        candidate.edge_indices(),
        &growth.candidate_edge_inactive_merge,
        &growth.inactive_merge_events,
        &mut queue,
        &mut necessary,
        &mut scratch,
        &mut out_nodes,
        &mut out_edges,
    );
    Ok(Forest::new_unchecked(
        Arc::clone(candidate.graph_arc()),
        out_nodes,
        out_edges,
    ))
}

/// Shared Goemans-Williamson reverse-delete pruning loop used by both stateless
/// [`gw_prune`] and the reusable sparse [`crate::Solver`] workspace, writing
/// directly into reusable buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gw_prune_into<N: NecessaryClusters>(
    graph: &Graph,
    candidate_nodes: &[usize],
    candidate_edges: &[usize],
    candidate_edge_inactive_merge: &[usize],
    inactive_merge_events: &[InactiveMergeEvent],
    queue: &mut Vec<usize>,
    necessary: &mut N,
    scratch: &mut PruneScratch,
    out_nodes: &mut Vec<usize>,
    out_edges: &mut Vec<usize>,
) {
    let endpoints = graph.endpoints();
    let cand_nodes = candidate_nodes.len();

    let node_to_local = NodeToLocal::prepare(
        graph.num_nodes(),
        candidate_nodes,
        &mut scratch.dense_to_local,
    );
    build_candidate_csr_into(
        endpoints,
        cand_nodes,
        candidate_edges,
        &node_to_local,
        0,
        |neighbor, _| neighbor,
        &mut scratch.offsets,
        &mut scratch.next,
        &mut scratch.local_edges,
        &mut scratch.adj_gw,
    );

    scratch.node_deleted.clear();
    scratch.node_deleted.resize(cand_nodes, false);
    out_edges.clear();

    let offsets = &scratch.offsets;
    let neighbors = &scratch.adj_gw;
    let node_deleted = &mut scratch.node_deleted;

    for (&edge_index, &merge_event_idx) in candidate_edges
        .iter()
        .zip(candidate_edge_inactive_merge)
        .rev()
    {
        let [u, v] = endpoints[edge_index];
        let local_u = node_to_local.map(u);
        let local_v = node_to_local.map(v);
        if node_deleted[local_u] && node_deleted[local_v] {
            continue;
        }

        if merge_event_idx == NONE {
            necessary.mark_path_necessary(u);
            necessary.mark_path_necessary(v);
            out_edges.push(edge_index);
        } else {
            let merge_event = &inactive_merge_events[merge_event_idx];
            if necessary.is_necessary(merge_event.inactive_cluster_index) {
                out_edges.push(edge_index);
                necessary.mark_path_necessary(merge_event.inactive_cluster_node);
                necessary.mark_path_necessary(merge_event.active_cluster_node);
            } else {
                mark_nodes_as_deleted(
                    offsets,
                    neighbors,
                    node_deleted,
                    queue,
                    node_to_local.map(merge_event.inactive_cluster_node),
                    node_to_local.map(merge_event.active_cluster_node),
                );
            }
        }
    }

    out_edges.reverse();
    out_nodes.clear();
    for (&node, &deleted) in candidate_nodes.iter().zip(node_deleted.iter()) {
        if !deleted {
            out_nodes.push(node);
        }
    }
}

fn mark_nodes_as_deleted(
    offsets: &[usize],
    neighbors: &[usize],
    node_deleted: &mut [bool],
    queue: &mut Vec<usize>,
    start_node: usize,
    parent_node: usize,
) {
    node_deleted[start_node] = true;
    queue.clear();
    queue.push(start_node);
    let mut cursor = 0;
    while cursor < queue.len() {
        let cur = queue[cursor];
        cursor += 1;
        for &next in &neighbors[offsets[cur]..offsets[cur + 1]] {
            if next == parent_node || node_deleted[next] {
                continue;
            }
            node_deleted[next] = true;
            queue.push(next);
        }
    }
}

/// Adaptive zero-hash mapping from graph vertex IDs to local candidate indices `0..cand_nodes`.
enum NodeToLocal<'a> {
    Identity,
    BinarySearch(&'a [usize]),
    Dense(&'a [usize]),
}

impl<'a> NodeToLocal<'a> {
    fn prepare(
        num_nodes: usize,
        candidate_nodes: &'a [usize],
        dense_scratch: &'a mut Vec<usize>,
    ) -> Self {
        let cand_nodes = candidate_nodes.len();
        if cand_nodes == num_nodes {
            Self::Identity
        } else if cand_nodes <= 512 || cand_nodes.saturating_mul(16) < num_nodes {
            Self::BinarySearch(candidate_nodes)
        } else {
            if dense_scratch.len() < num_nodes {
                dense_scratch.resize(num_nodes, 0);
            }
            for (local, &node) in candidate_nodes.iter().enumerate() {
                dense_scratch[node] = local;
            }
            Self::Dense(dense_scratch.as_slice())
        }
    }

    #[inline]
    fn map(&self, node: usize) -> usize {
        match self {
            Self::Identity => node,
            Self::BinarySearch(nodes) => nodes
                .binary_search(&node)
                .expect("validated forest endpoint"),
            Self::Dense(to_local) => to_local[node],
        }
    }
}

/// Shared flat CSR adjacency builder over local candidate indices `0..cand_nodes`
/// writing into reusable scratch vectors.
#[allow(clippy::too_many_arguments)]
fn build_candidate_csr_into<T: Copy>(
    endpoints: &[[usize; 2]],
    cand_nodes: usize,
    candidate_edges: &[usize],
    node_to_local: &NodeToLocal<'_>,
    default_entry: T,
    mut make_entry: impl FnMut(usize, usize) -> T,
    offsets: &mut Vec<usize>,
    next: &mut Vec<usize>,
    local_edges: &mut Vec<(usize, usize)>,
    neighbors: &mut Vec<T>,
) {
    offsets.clear();
    offsets.resize(cand_nodes + 1, 0);
    local_edges.clear();
    local_edges.reserve(candidate_edges.len());
    for &edge in candidate_edges {
        let [u, v] = endpoints[edge];
        let (u, v) = (node_to_local.map(u), node_to_local.map(v));
        offsets[u + 1] += 1;
        offsets[v + 1] += 1;
        local_edges.push((u, v));
    }
    for node in 1..offsets.len() {
        offsets[node] += offsets[node - 1];
    }
    neighbors.clear();
    neighbors.resize(2 * local_edges.len(), default_entry);
    next.clear();
    next.extend_from_slice(&offsets[..cand_nodes]);
    for (edge_pos, &(u, v)) in local_edges.iter().enumerate() {
        neighbors[next[u]] = make_entry(v, edge_pos);
        neighbors[next[v]] = make_entry(u, edge_pos);
        next[u] += 1;
        next[v] += 1;
    }
}

/// Invalid input or a payoff outside the finite floating-point range during pruning.
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum PruneError {
    /// The candidate forest and problem reference different [`crate::Graph`] instances.
    GraphMismatch,
    /// The candidate forest's component count did not match the problem's target tree count.
    ComponentCountMismatch {
        /// Component count requested by the problem.
        expected: usize,
        /// Component count present in the candidate forest.
        actual: usize,
    },
    /// The problem's required root vertex was not present in the candidate forest.
    MissingRequiredNode(usize),
    /// Accumulated subtree payoff at the given vertex exceeded the finite `f64` range.
    PayoffOverflow(usize),
}

impl fmt::Display for PruneError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GraphMismatch => {
                write!(
                    formatter,
                    "candidate forest does not belong to the problem's graph"
                )
            }
            Self::ComponentCountMismatch { expected, actual } => write!(
                formatter,
                "candidate forest has {actual} components, expected {expected}"
            ),
            Self::MissingRequiredNode(node) => {
                write!(
                    formatter,
                    "required vertex {node} is outside the candidate forest"
                )
            }
            Self::PayoffOverflow(node) => {
                write!(
                    formatter,
                    "pruning payoff for vertex {node} exceeds the finite f64 range"
                )
            }
        }
    }
}

impl std::error::Error for PruneError {}

#[cfg(test)]
mod tests {
    use super::{NodeToLocal, PruneError, strong_prune};
    use crate::{
        Forest, Graph, Problem, Pruning, Solver, forest::exact_payoff::tests::ExactDyadic,
        grow_moats, gw_prune, score, solve,
    };
    use std::{cmp::Ordering, sync::Arc};

    #[test]
    fn prunes_branches_and_preserves_a_required_vertex_and_singletons() {
        let graph =
            Arc::new(Graph::new(5, vec![[0, 1], [1, 2], [0, 2]], vec![2.0, 4.0, 0.0]).unwrap());
        let candidate = Forest::new(Arc::clone(&graph), vec![0, 1, 2, 3], vec![0, 1]).unwrap();
        let prizes = vec![6.0, 5.0, 1.0, 0.0, 0.0];

        let forest_problem = Problem::forest(Arc::clone(&graph), prizes.clone(), 2).unwrap();
        let pruned = strong_prune(&candidate, &forest_problem).unwrap();
        assert_eq!(pruned.node_indices(), &[0, 1, 3]);
        assert_eq!(pruned.edge_indices(), &[0]);
        assert_eq!(pruned.num_components(), 2);
        assert_eq!(score(&pruned, &forest_problem).unwrap(), 3.0);

        let tree_problem = Problem::tree(Arc::clone(&graph), prizes.clone(), Some(2)).unwrap();
        let single_comp = Forest::new(Arc::clone(&graph), vec![0, 1, 2], vec![0, 1]).unwrap();
        let rooted = strong_prune(&single_comp, &tree_problem).unwrap();
        assert_eq!(rooted.node_indices(), &[0, 1, 2]);
        assert_eq!(rooted.edge_indices(), &[0, 1]);
        assert_eq!(score(&rooted, &tree_problem).unwrap(), 6.0);

        assert_eq!(
            strong_prune(&candidate, &tree_problem).unwrap_err(),
            PruneError::ComponentCountMismatch {
                expected: 1,
                actual: 2
            }
        );

        let missing_req_problem =
            Problem::tree(Arc::clone(&graph), prizes.clone(), Some(4)).unwrap();
        assert_eq!(
            strong_prune(&single_comp, &missing_req_problem).unwrap_err(),
            PruneError::MissingRequiredNode(4)
        );

        let other_graph =
            Arc::new(Graph::new(5, vec![[0, 1], [1, 2], [0, 2]], vec![2.0, 4.0, 0.0]).unwrap());
        let other_problem = Problem::forest(other_graph, prizes, 2).unwrap();
        assert_eq!(
            strong_prune(&candidate, &other_problem).unwrap_err(),
            PruneError::GraphMismatch
        );
    }

    #[test]
    fn matches_exhaustive_search_on_small_candidate_trees() {
        let graph = Arc::new(
            Graph::new(
                6,
                vec![[0, 1], [1, 2], [2, 3], [2, 4], [4, 5]],
                vec![5.0, 2.0, 1.0, 0.0, 3.0],
            )
            .unwrap(),
        );
        let candidate =
            Forest::new(Arc::clone(&graph), (0..6).collect(), (0..5).collect()).unwrap();

        for prizes in [
            vec![0.0; 6],
            vec![1.0, 0.0, 1.0, 12.0, 6.0, 0.0],
            vec![8.0, 2.0, 0.0, 1.0, 1.0, 5.0],
        ] {
            for required in std::iter::once(None).chain((0..6).map(Some)) {
                let problem = Problem::tree(Arc::clone(&graph), prizes.clone(), required).unwrap();
                let mut expected = f64::INFINITY;
                for set in 1u32..(1 << 6) {
                    let includes = |node| set & (1u32 << node) != 0;
                    if required.is_some_and(|node| !includes(node)) {
                        continue;
                    }
                    let nodes: Vec<_> = (0..6).filter(|&node| includes(node)).collect();
                    let edges: Vec<_> = graph
                        .endpoints()
                        .iter()
                        .enumerate()
                        .filter_map(|(edge, &[u, v])| (includes(u) && includes(v)).then_some(edge))
                        .collect();
                    // A nonempty induced subset of a tree is connected iff m + 1 == n.
                    if edges.len() + 1 == nodes.len() {
                        let tree = Forest::new(Arc::clone(&graph), nodes, edges).unwrap();
                        expected = expected.min(score(&tree, &problem).unwrap());
                    }
                }

                let result = strong_prune(&candidate, &problem).unwrap();
                assert_eq!(result.num_components(), 1);
                if let Some(node) = required {
                    assert!(result.node_indices().contains(&node));
                }
                assert_eq!(score(&result, &problem).unwrap(), expected);
            }
        }
    }

    #[test]
    fn rejects_overflowing_payoffs() {
        let graph = Arc::new(Graph::new(2, vec![[0, 1]], vec![0.0]).unwrap());
        let candidate = Forest::new(Arc::clone(&graph), vec![0, 1], vec![0]).unwrap();
        let problem = Problem::tree(graph, vec![f64::MAX; 2], None).unwrap();

        assert_eq!(
            strong_prune(&candidate, &problem).unwrap_err(),
            PruneError::PayoffOverflow(0)
        );
    }

    #[test]
    fn strong_prune_exercises_all_adaptive_node_mapper_branches() {
        // 1. Identity branch: candidate covers the full graph.
        let full_graph =
            Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], vec![2.0, 2.0, 5.0]).unwrap());
        let full_cand =
            Forest::new(Arc::clone(&full_graph), vec![0, 1, 2, 3], vec![0, 1, 2]).unwrap();
        let mut dense_scratch = Vec::new();
        assert!(matches!(
            NodeToLocal::prepare(
                full_graph.num_nodes(),
                full_cand.node_indices(),
                &mut dense_scratch,
            ),
            NodeToLocal::Identity
        ));
        let full_problem = Problem::tree(full_graph, vec![4.0, 4.0, 4.0, 1.0], None).unwrap();
        let full_pruned = strong_prune(&full_cand, &full_problem).unwrap();
        assert_eq!(full_pruned.node_indices(), &[0, 1, 2]);
        assert_eq!(full_pruned.edge_indices(), &[0, 1]);
        assert_eq!(score(&full_pruned, &full_problem).unwrap(), 5.0);

        // 2. BinarySearch branch: tiny sparse candidate in a large graph.
        let sparse_nodes = vec![10, 250, 1000, 5000, 9999];
        let sparse_graph = Arc::new(
            Graph::new(
                10_000,
                vec![[10, 250], [250, 1000], [1000, 5000], [5000, 9999]],
                vec![5.0, 1.0, 1.0, 5.0],
            )
            .unwrap(),
        );
        let sparse_cand =
            Forest::new(Arc::clone(&sparse_graph), sparse_nodes, vec![0, 1, 2, 3]).unwrap();
        assert!(matches!(
            NodeToLocal::prepare(
                sparse_graph.num_nodes(),
                sparse_cand.node_indices(),
                &mut dense_scratch,
            ),
            NodeToLocal::BinarySearch(_)
        ));
        let mut sparse_prizes = vec![0.0; 10_000];
        sparse_prizes[10] = 1.0;
        sparse_prizes[250] = 4.0;
        sparse_prizes[1000] = 4.0;
        sparse_prizes[5000] = 4.0;
        sparse_prizes[9999] = 1.0;
        let sparse_problem = Problem::tree(sparse_graph, sparse_prizes, None).unwrap();
        let sparse_pruned = strong_prune(&sparse_cand, &sparse_problem).unwrap();
        assert_eq!(sparse_pruned.node_indices(), &[250, 1000, 5000]);
        assert_eq!(sparse_pruned.edge_indices(), &[1, 2]);
        assert_eq!(score(&sparse_pruned, &sparse_problem).unwrap(), 4.0);

        // 3. Dense branch: medium-density candidate (> 512 nodes, >= num_nodes / 16, < num_nodes).
        let num_nodes = 1000;
        let cand_nodes: Vec<usize> = (200..800).collect(); // 600 nodes
        let mut edges = Vec::with_capacity(cand_nodes.len() - 1);
        let mut costs = Vec::with_capacity(cand_nodes.len() - 1);
        for pair in cand_nodes.windows(2) {
            edges.push([pair[0], pair[1]]);
            // Make only the middle segment [400..=402] profitable; outer edges are expensive.
            let cost = if pair[0] >= 400 && pair[1] <= 402 {
                1.0
            } else {
                10.0
            };
            costs.push(cost);
        }
        let dense_graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());
        let dense_cand =
            Forest::new(Arc::clone(&dense_graph), cand_nodes, (0..599).collect()).unwrap();
        assert!(matches!(
            NodeToLocal::prepare(
                dense_graph.num_nodes(),
                dense_cand.node_indices(),
                &mut dense_scratch,
            ),
            NodeToLocal::Dense(_)
        ));
        let mut dense_prizes = vec![0.0; num_nodes];
        dense_prizes[400] = 5.0;
        dense_prizes[401] = 5.0;
        dense_prizes[402] = 5.0;
        let dense_problem = Problem::tree(dense_graph, dense_prizes, None).unwrap();
        let dense_pruned = strong_prune(&dense_cand, &dense_problem).unwrap();
        assert_eq!(dense_pruned.node_indices(), &[400, 401, 402]);
        assert_eq!(dense_pruned.edge_indices(), &[200, 201]);
        assert_eq!(score(&dense_pruned, &dense_problem).unwrap(), 2.0);
    }

    fn exact_objective(forest: &Forest, prizes: &[f64]) -> ExactDyadic {
        let mut selected = vec![false; prizes.len()];
        for &node in forest.node_indices() {
            selected[node] = true;
        }
        let mut total = ExactDyadic::zero();
        for (node, &prize) in prizes.iter().enumerate() {
            if !selected[node] {
                total = total.add(&ExactDyadic::from_f64(prize));
            }
        }
        let costs = forest.graph().edge_costs();
        for &edge in forest.edge_indices() {
            total = total.add(&ExactDyadic::from_f64(costs[edge]));
        }
        total
    }

    #[test]
    fn strong_prune_preserves_small_edge_cost_against_huge_prizes_and_permutations() {
        // Reproducer: edge (0, 1) has cost 0.75 with prizes [0, P, 1].
        // Selecting {1} achieves objective 1.0, strictly better than {0, 1} (1.75).
        let perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let scales = [1e16, 1e20, 1e40, 1e100, 1e200, 1e300, f64::MAX];

        for &huge in &scales {
            for perm in perms {
                let mut inv = [0usize; 3];
                for (old, &new_id) in perm.iter().enumerate() {
                    inv[new_id] = old;
                }
                let u = perm[0];
                let v = perm[1];
                let graph = Arc::new(Graph::new(3, vec![[u, v]], vec![0.75]).unwrap());
                let base_prizes = [0.0, huge, 1.0];
                let prizes: Vec<f64> = (0..3).map(|new_id| base_prizes[inv[new_id]]).collect();
                let problem = Problem::tree(Arc::clone(&graph), prizes.clone(), None).unwrap();

                let strong = solve(&problem, Pruning::Strong).unwrap();
                let gw = solve(&problem, Pruning::Gw).unwrap();
                assert_eq!(strong.node_indices(), &[v]);
                assert!(strong.edge_indices().is_empty());
                assert_eq!(strong.objective(), 1.0);
                assert_eq!(gw.objective(), 1.0);
                assert!(
                    exact_objective(strong.forest(), &prizes)
                        .cmp_exact(&exact_objective(gw.forest(), &prizes))
                        != Ordering::Greater
                );

                // Also verify reusable Solver dense and sparse paths.
                let mut solver = Solver::new(Arc::clone(&graph));
                let dense_sol = solver
                    .prize_collecting_tree(&prizes, None, Pruning::Strong)
                    .unwrap();
                assert_eq!(dense_sol.node_indices(), &[v]);
                assert_eq!(dense_sol.objective(), 1.0);

                let sparse_prizes: Vec<(usize, f64)> = prizes
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, p)| p > 0.0)
                    .collect();
                let sparse_sol = solver
                    .prize_collecting_tree_sparse(&sparse_prizes, None, Pruning::Strong)
                    .unwrap();
                assert_eq!(sparse_sol.node_indices(), &[v]);
                assert_eq!(sparse_sol.objective(), 1.0);
            }
        }

        // Boundary behavior around edge cost 0.75 with huge prize 1e40:
        // p0 < 0.75 drops node 0; p0 > 0.75 keeps {0, 1}; p0 == 0.75 ties at objective 1.75.
        let graph = Arc::new(Graph::new(3, vec![[0, 1]], vec![0.75]).unwrap());
        let cand = Forest::new(Arc::clone(&graph), vec![0, 1], vec![0]).unwrap();

        let p_below = Problem::tree(Arc::clone(&graph), vec![0.74, 1e40, 1.0], None).unwrap();
        let r_below = strong_prune(&cand, &p_below).unwrap();
        assert_eq!(r_below.node_indices(), &[1]);
        assert_eq!(score(&r_below, &p_below).unwrap(), 1.74);

        let p_above = Problem::tree(Arc::clone(&graph), vec![0.76, 1e40, 1.0], None).unwrap();
        let r_above = strong_prune(&cand, &p_above).unwrap();
        assert_eq!(r_above.node_indices(), &[0, 1]);
        assert_eq!(score(&r_above, &p_above).unwrap(), 1.75);

        let p_tie = Problem::tree(Arc::clone(&graph), vec![0.75, 1e40, 1.0], None).unwrap();
        let r_tie = strong_prune(&cand, &p_tie).unwrap();
        assert_eq!(score(&r_tie, &p_tie).unwrap(), 1.75);
    }

    #[test]
    fn strong_prune_rooted_handles_multi_scale_cancellation() {
        // Path 0 --(1.5)-- 1 --(1e40)-- 2 --(0.0)-- 3 rooted at 0.
        // Keeping {1, 2, 3} gains (1.0 + 1e40 + p3) - (1.5 + 1e40) = p3 - 0.5.
        let graph =
            Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3]], vec![1.5, 1e40, 0.0]).unwrap());
        let cand = Forest::new(Arc::clone(&graph), vec![0, 1, 2, 3], vec![0, 1, 2]).unwrap();

        let keep_prob =
            Problem::tree(Arc::clone(&graph), vec![0.0, 1.0, 1e40, 0.75], Some(0)).unwrap();
        let kept = strong_prune(&cand, &keep_prob).unwrap();
        assert_eq!(kept.node_indices(), &[0, 1, 2, 3]);
        assert_eq!(kept.edge_indices(), &[0, 1, 2]);

        let drop_prob = Problem::tree(graph, vec![0.0, 1.0, 1e40, 0.25], Some(0)).unwrap();
        let dropped = strong_prune(&cand, &drop_prob).unwrap();
        assert_eq!(dropped.node_indices(), &[0]);
        assert!(dropped.edge_indices().is_empty());
    }

    #[test]
    fn strong_prune_matches_exact_exhaustive_oracle_across_magnitudes_and_permutations() {
        // Forked 5-node tree: 0-1, 1-2, 1-3, 3-4 with mixed magnitudes spanning 1e-20..1e100.
        let base_edges = [[0usize, 1], [1, 2], [1, 3], [3, 4]];
        let base_costs = [0.75, 1e-20, 1e40, 0.5];
        let prize_sets = [
            [0.0, 1e40, 0.0, 1e40, 0.75],
            [0.25, 1e100, 1e-19, 1e40, 0.25],
            [0.0, 0.0, 1e20, 1e100, 1.0],
            [1.0, 1e-20, 0.0, 1e40, 0.5],
        ];
        let perms = [
            [0, 1, 2, 3, 4],
            [4, 3, 2, 1, 0],
            [2, 0, 4, 1, 3],
            [3, 4, 0, 2, 1],
        ];

        for base_prizes in prize_sets {
            for perm in perms {
                let mut inv = [0usize; 5];
                for (old, &new_id) in perm.iter().enumerate() {
                    inv[new_id] = old;
                }
                let edges: Vec<[usize; 2]> = base_edges
                    .iter()
                    .map(|&[u, v]| [perm[u], perm[v]])
                    .collect();
                let costs = base_costs.to_vec();
                let prizes: Vec<f64> = (0..5).map(|new_id| base_prizes[inv[new_id]]).collect();
                let graph = Arc::new(Graph::new(5, edges, costs).unwrap());
                let candidate =
                    Forest::new(Arc::clone(&graph), (0..5).collect(), (0..4).collect()).unwrap();

                for required in std::iter::once(None).chain((0..5).map(Some)) {
                    let problem =
                        Problem::tree(Arc::clone(&graph), prizes.clone(), required).unwrap();

                    let mut best_exact: Option<ExactDyadic> = None;
                    for mask in 1u32..(1 << 5) {
                        let includes = |node: usize| (mask & (1u32 << node)) != 0;
                        if required.is_some_and(|r| !includes(r)) {
                            continue;
                        }
                        let nodes: Vec<_> = (0..5).filter(|&n| includes(n)).collect();
                        let sub_edges: Vec<_> = graph
                            .endpoints()
                            .iter()
                            .enumerate()
                            .filter_map(|(e, &[u, v])| (includes(u) && includes(v)).then_some(e))
                            .collect();
                        if sub_edges.len() + 1 == nodes.len() {
                            let tree = Forest::new(Arc::clone(&graph), nodes, sub_edges).unwrap();
                            let obj = exact_objective(&tree, &prizes);
                            if best_exact
                                .as_ref()
                                .is_none_or(|b| obj.cmp_exact(b) == Ordering::Less)
                            {
                                best_exact = Some(obj);
                            }
                        }
                    }

                    let pruned = strong_prune(&candidate, &problem).unwrap();
                    assert_eq!(pruned.num_components(), 1);
                    if let Some(req) = required {
                        assert!(pruned.node_indices().contains(&req));
                    }
                    assert_eq!(
                        exact_objective(&pruned, &prizes),
                        best_exact.unwrap(),
                        "suboptimal strong_prune for perm={perm:?}, required={required:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn strong_pruning_dominates_gw_across_randomized_mixed_magnitude_graphs() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let prize_pool = [0.0, 0.0, 1e-12, 0.25, 0.75, 1.5, 1e16, 1e20, 1e40, 1e100];
        let cost_pool = [0.0, 1e-12, 0.25, 0.75, 1.0, 2.5, 1e16, 1e20, 1e40];

        for trial in 0..80 {
            let n = 4 + (next_u64() % 9) as usize;
            let m = n + (next_u64() % (2 * n) as u64) as usize;
            let mut endpoints = Vec::with_capacity(m);
            let mut costs = Vec::with_capacity(m);
            for _ in 0..m {
                let u = (next_u64() as usize) % n;
                let v = (next_u64() as usize) % n;
                endpoints.push([u, v]);
                costs.push(cost_pool[(next_u64() as usize) % cost_pool.len()]);
            }
            let prizes: Vec<f64> = (0..n)
                .map(|_| prize_pool[(next_u64() as usize) % prize_pool.len()])
                .collect();

            let graph = Arc::new(Graph::new(n, endpoints, costs).unwrap());
            let problem = match trial % 3 {
                0 => Problem::tree(Arc::clone(&graph), prizes.clone(), None).unwrap(),
                1 => Problem::tree(
                    Arc::clone(&graph),
                    prizes.clone(),
                    Some((next_u64() as usize) % n),
                )
                .unwrap(),
                _ => {
                    let k = 1 + (next_u64() as usize) % n.min(3);
                    Problem::forest(Arc::clone(&graph), prizes.clone(), k).unwrap()
                }
            };

            let growth = grow_moats(&problem).unwrap();
            let strong = strong_prune(growth.candidate(), &problem).unwrap();
            let gw = gw_prune(&growth).unwrap();

            assert_eq!(strong.num_components(), problem.num_trees());
            assert_eq!(gw.num_components(), problem.num_trees());
            if let Some(req) = problem.required_node() {
                assert!(strong.node_indices().contains(&req));
                assert!(gw.node_indices().contains(&req));
            }

            let strong_exact = exact_objective(&strong, &prizes);
            let gw_exact = exact_objective(&gw, &prizes);
            assert!(
                strong_exact.cmp_exact(&gw_exact) != Ordering::Greater,
                "trial {trial}: strong pruning returned worse exact objective than GW"
            );

            let strong_score = score(&strong, &problem).unwrap();
            let gw_score = score(&gw, &problem).unwrap();
            let tol = 1e-12 * gw_score.abs().max(1.0);
            assert!(
                strong_score <= gw_score + tol,
                "trial {trial}: strong score {strong_score} > gw score {gw_score} (+ tol {tol})"
            );
        }
    }

    #[test]
    fn rooted_strong_pruning_skips_overflowing_root_payoff_accumulation() {
        let g = Arc::new(Graph::new(3, vec![[0, 1], [0, 2]], vec![0.0, 0.0]).unwrap());
        let mut solver = crate::Solver::new(g);
        for mode in [crate::Pruning::Gw, crate::Pruning::Strong] {
            let sol = solver
                .prize_collecting_tree(&[f64::MAX; 3], Some(0), mode)
                .unwrap();
            assert_eq!(sol.objective(), 0.0);
            assert_eq!(sol.node_indices(), &[0, 1, 2]);
        }
    }
}
