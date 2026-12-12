use std::{collections::HashMap, fmt, sync::Arc};

use super::Forest;
use crate::score::{ScoreError, check_prize, check_prize_count};

/// Finds the best nonempty subtree of each component in the candidate forest.
///
/// A required vertex must belong to the candidate. The subtree selected for
/// its component contains it. Prizes are in the original graph's vertex order.
/// The returned forest uses the candidate's graph and original edge IDs.
pub fn strong_prune(
    candidate: &Forest,
    prizes: &[f64],
    required_node: Option<usize>,
) -> Result<Forest, PruneError> {
    check_prize_count(candidate.graph.num_nodes(), prizes.len()).map_err(PruneError::Prizes)?;
    for (node, &prize) in prizes.iter().enumerate() {
        check_prize(node, prize).map_err(PruneError::Prizes)?;
    }
    let required = match required_node {
        Some(node) => Some(
            candidate
                .node_indices
                .binary_search(&node)
                .map_err(|_| PruneError::MissingRequiredNode(node))?,
        ),
        None => None,
    };

    let (offsets, adjacency) = candidate_adjacency(candidate);
    let num_nodes = candidate.node_indices.len();
    let mut payoffs: Vec<_> = candidate
        .node_indices
        .iter()
        .map(|&node| prizes[node])
        .collect();
    let mut visited = vec![false; num_nodes];
    let mut parent_edge = vec![None; num_nodes];
    let mut kept_nodes = vec![false; num_nodes];
    let mut kept_edges = vec![false; candidate.edge_indices.len()];
    let mut order = Vec::new();
    let costs = candidate.graph.edge_costs();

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
        let mut best = root;
        for &node in order.iter().rev() {
            if payoffs[node] > payoffs[best] || (payoffs[node] == payoffs[best] && node < best) {
                best = node;
            }
            if let Some((parent, edge)) = parent_edge[node] {
                let gain = payoffs[node] - costs[candidate.edge_indices[edge]];
                if gain > 0.0 {
                    payoffs[parent] += gain;
                    if !payoffs[parent].is_finite() {
                        return Err(PruneError::PayoffOverflow(candidate.node_indices[parent]));
                    }
                }
            }
        }

        let start = if required == Some(root) { root } else { best };
        kept_nodes[start] = true;
        for &node in &order {
            let Some((parent, edge)) = parent_edge[node] else {
                continue;
            };
            if kept_nodes[parent] && payoffs[node] > costs[candidate.edge_indices[edge]] {
                kept_nodes[node] = true;
                kept_edges[edge] = true;
            }
        }
    }

    Ok(Forest {
        graph: Arc::clone(&candidate.graph),
        node_indices: candidate
            .node_indices
            .iter()
            .zip(kept_nodes)
            .filter_map(|(&node, keep)| keep.then_some(node))
            .collect(),
        edge_indices: candidate
            .edge_indices
            .iter()
            .zip(kept_edges)
            .filter_map(|(&edge, keep)| keep.then_some(edge))
            .collect(),
    })
}

/// Build flat adjacency over just the candidate vertices and edges.
fn candidate_adjacency(candidate: &Forest) -> (Vec<usize>, Vec<(usize, usize)>) {
    let local_by_node: HashMap<_, _> = candidate
        .node_indices
        .iter()
        .enumerate()
        .map(|(local, &node)| (node, local))
        .collect();
    let mut offsets = vec![0; candidate.node_indices.len() + 1];
    let mut local_edges = Vec::with_capacity(candidate.edge_indices.len());
    for &edge in &candidate.edge_indices {
        let [u, v] = candidate.graph.endpoints()[edge];
        let (u, v) = (local_by_node[&u], local_by_node[&v]);
        offsets[u + 1] += 1;
        offsets[v + 1] += 1;
        local_edges.push((u, v));
    }
    for node in 1..offsets.len() {
        offsets[node] += offsets[node - 1];
    }

    let mut neighbors = vec![(0, 0); 2 * local_edges.len()];
    let mut next = offsets[..candidate.node_indices.len()].to_vec();
    for (edge, (u, v)) in local_edges.into_iter().enumerate() {
        neighbors[next[u]] = (v, edge);
        neighbors[next[v]] = (u, edge);
        next[u] += 1;
        next[v] += 1;
    }
    (offsets, neighbors)
}

/// Invalid input or a payoff outside the finite floating-point range.
#[derive(Debug)]
pub enum PruneError {
    Prizes(ScoreError),
    MissingRequiredNode(usize),
    PayoffOverflow(usize),
}

impl fmt::Display for PruneError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prizes(error) => error.fmt(formatter),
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

impl std::error::Error for PruneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Prizes(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PruneError, strong_prune};
    use crate::{Forest, Graph, ScoreError, score};
    use std::sync::Arc;

    #[test]
    fn prunes_branches_and_preserves_a_required_vertex_and_singletons() {
        let graph =
            Arc::new(Graph::new(5, vec![[0, 1], [1, 2], [0, 2]], vec![2.0, 4.0, 0.0]).unwrap());
        let candidate = Forest::new(graph, vec![0, 1, 2, 3], vec![0, 1]).unwrap();
        let prizes = [6.0, 5.0, 1.0, 0.0, 0.0];

        let pruned = strong_prune(&candidate, &prizes, None).unwrap();
        assert_eq!(pruned.node_indices(), &[0, 1, 3]);
        assert_eq!(pruned.edge_indices(), &[0]);
        assert_eq!(pruned.num_components(), 2);
        assert_eq!(score(&pruned, &prizes).unwrap(), 3.0);

        let rooted = strong_prune(&candidate, &prizes, Some(2)).unwrap();
        assert_eq!(rooted.node_indices(), &[0, 1, 2, 3]);
        assert_eq!(rooted.edge_indices(), &[0, 1]);
        assert_eq!(score(&rooted, &prizes).unwrap(), 6.0);
        assert!(matches!(
            strong_prune(&candidate, &prizes, Some(4)),
            Err(PruneError::MissingRequiredNode(4))
        ));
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
            [0.0; 6],
            [1.0, 0.0, 1.0, 12.0, 6.0, 0.0],
            [8.0, 2.0, 0.0, 1.0, 1.0, 5.0],
        ] {
            for required in std::iter::once(None).chain((0..6).map(Some)) {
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
                        expected = expected.min(score(&tree, &prizes).unwrap());
                    }
                }

                let result = strong_prune(&candidate, &prizes, required).unwrap();
                assert_eq!(result.num_components(), 1);
                if let Some(node) = required {
                    assert!(result.node_indices().contains(&node));
                }
                assert_eq!(score(&result, &prizes).unwrap(), expected);
            }
        }
    }

    #[test]
    fn rejects_invalid_prizes_and_overflowing_payoffs() {
        let graph = Arc::new(Graph::new(2, vec![[0, 1]], vec![0.0]).unwrap());
        let candidate = Forest::new(graph, vec![0, 1], vec![0]).unwrap();

        assert!(matches!(
            strong_prune(&candidate, &[1.0], None),
            Err(PruneError::Prizes(ScoreError::LengthMismatch { .. }))
        ));
        assert!(matches!(
            strong_prune(&candidate, &[0.0, f64::NAN], None),
            Err(PruneError::Prizes(ScoreError::InvalidPrize {
                node_index: 1,
                ..
            }))
        ));
        assert!(matches!(
            strong_prune(&candidate, &[f64::MAX; 2], None),
            Err(PruneError::PayoffOverflow(0))
        ));
    }
}
