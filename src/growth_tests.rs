use std::sync::Arc;

use crate::{Forest, Graph, score, strong_prune};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Merge(usize),
    Deactivate(usize),
}

struct RootedCase<'a> {
    edges: &'a [[usize; 2]],
    costs: &'a [u32],
    prizes: &'a [u32],
    required_node: usize,
}

struct OracleResult {
    events: Vec<(i128, Event)>,
    nodes: Vec<usize>,
    edges: Vec<usize>,
}

impl RootedCase<'_> {
    fn ticks_per_unit(&self) -> i128 {
        // A live edge grows at rate 1 or 2. Only committed merges can halve
        // the time resolution, and there are at most n - 1 of them. With
        // u32 inputs, this bound also leaves room for budget sums in i128.
        assert!(self.prizes.len() <= 63);
        1 << self.prizes.len()
    }

    /// Simulates dual growth by scanning all cluster budgets and edge slacks.
    fn scan_growth(&self) -> OracleResult {
        let unit = self.ticks_per_unit();
        let mut slack: Vec<_> = self
            .costs
            .iter()
            .map(|&cost| i128::from(cost) * unit)
            .collect();
        let mut budgets: Vec<_> = self
            .prizes
            .iter()
            .map(|&prize| Some(i128::from(prize) * unit))
            .collect();
        let mut cluster_by_node: Vec<_> = (0..budgets.len()).collect();
        // The cluster containing the required node never grows a moat.
        budgets[self.required_node] = None;
        let mut time = 0;
        let mut events = Vec::new();

        while let Some((cluster, remaining)) = budgets
            .iter()
            .enumerate()
            .filter_map(|(cluster, &budget)| budget.map(|remaining| (cluster, remaining)))
            .min_by_key(|&(_, remaining)| remaining)
        {
            let mut elapsed = remaining;
            let mut event = Event::Deactivate(cluster);
            let rates: Vec<_> = self
                .edges
                .iter()
                .map(|&[u, v]| {
                    let (left, right) = (cluster_by_node[u], cluster_by_node[v]);
                    if left == right {
                        0
                    } else {
                        i128::from(budgets[left].is_some()) + i128::from(budgets[right].is_some())
                    }
                })
                .collect();

            for (edge, (&remaining, &rate)) in slack.iter().zip(&rates).enumerate() {
                if rate == 0 {
                    continue;
                }
                assert_eq!(remaining % rate, 0);
                let until_tight = remaining / rate;
                // Deactivation wins ties with merges. Edge order breaks merge ties.
                if until_tight < elapsed {
                    elapsed = until_tight;
                    event = Event::Merge(edge);
                }
            }

            assert!(elapsed >= 0);
            time += elapsed;
            for budget in budgets.iter_mut().flatten() {
                *budget -= elapsed;
                assert!(*budget >= 0);
            }
            for (remaining, rate) in slack.iter_mut().zip(rates) {
                *remaining -= elapsed * rate;
                assert!(*remaining >= 0);
            }

            match event {
                Event::Deactivate(cluster) => {
                    assert_eq!(budgets[cluster].take(), Some(0));
                }
                Event::Merge(edge) => {
                    assert_eq!(slack[edge], 0);
                    let [u, v] = self.edges[edge];
                    let (left, right) = (cluster_by_node[u], cluster_by_node[v]);
                    let root_cluster = cluster_by_node[self.required_node];
                    let merged_budget =
                        budgets[left].take().unwrap_or(0) + budgets[right].take().unwrap_or(0);
                    let merged = budgets.len();
                    budgets.push(
                        (left != root_cluster && right != root_cluster).then_some(merged_budget),
                    );
                    for cluster in &mut cluster_by_node {
                        if *cluster == left || *cluster == right {
                            *cluster = merged;
                        }
                    }
                }
            }
            events.push((time, event));
        }

        let in_root_cluster =
            |node: usize| cluster_by_node[node] == cluster_by_node[self.required_node];
        OracleResult {
            nodes: (0..self.prizes.len())
                .filter(|&node| in_root_cluster(node))
                .collect(),
            edges: events
                .iter()
                .filter_map(|&(_, event)| match event {
                    Event::Merge(edge) if in_root_cluster(self.edges[edge][0]) => Some(edge),
                    _ => None,
                })
                .collect(),
            events,
        }
    }

    fn assert_pruned(
        &self,
        growth: OracleResult,
        expected_nodes: &[usize],
        expected_edges: &[usize],
        expected_objective: u32,
    ) {
        // Recreate the original floating-point inputs at the reference scale.
        let to_weight = |value| f64::from(value) / f64::from(1u32 << 25);
        let graph = Arc::new(
            Graph::new(
                self.prizes.len(),
                self.edges.to_vec(),
                self.costs.iter().copied().map(to_weight).collect(),
            )
            .unwrap(),
        );
        let prizes: Vec<_> = self.prizes.iter().copied().map(to_weight).collect();
        let candidate = Forest::new(graph, growth.nodes, growth.edges).unwrap();
        assert_eq!(candidate.num_components(), 1);
        assert!(candidate.node_indices().contains(&self.required_node));
        let result = strong_prune(&candidate, &prizes, Some(self.required_node)).unwrap();
        assert_eq!(result.node_indices(), expected_nodes);
        assert_eq!(result.edge_indices(), expected_edges);
        assert_eq!(
            score(&result, &prizes).unwrap(),
            to_weight(expected_objective)
        );
    }
}

#[test]
fn budget_expires_before_the_edge_becomes_tight() {
    let case = RootedCase {
        edges: &[[0, 1], [1, 2]],
        costs: &[67_108_864, 33_554_432],
        prizes: &[0, 16_777_208, 16_777_220],
        required_node: 0,
    };
    let growth = case.scan_growth();
    let unit = case.ticks_per_unit();
    assert_eq!(
        growth.events,
        [
            (16_777_208 * unit, Event::Deactivate(1)),
            (16_777_220 * unit, Event::Deactivate(2)),
        ]
    );
    assert_eq!(growth.nodes, [0]);
    assert!(growth.edges.is_empty());
    case.assert_pruned(growth, &[0], &[], 33_554_428);
}

#[test]
fn an_early_merge_changes_the_final_tree() {
    let case = RootedCase {
        edges: &[[0, 1], [1, 2], [2, 3]],
        costs: &[16_777_220, 33_554_432, 33_554_430],
        prizes: &[0, 67_108_864, 16_777_208, 16_777_223],
        required_node: 0,
    };
    let growth = case.scan_growth();
    let unit = case.ticks_per_unit();
    assert_eq!(
        growth.events,
        [
            (16_777_208 * unit, Event::Deactivate(2)),
            (16_777_220 * unit, Event::Merge(0)),
            (16_777_222 * unit, Event::Merge(2)),
            (16_777_223 * unit, Event::Deactivate(5)),
        ]
    );
    assert_eq!(growth.nodes, [0, 1]);
    assert_eq!(growth.edges, [0]);
    case.assert_pruned(growth, &[0, 1], &[0], 50_331_651);
}

#[test]
fn two_active_clusters_merge_at_half_a_tick() {
    let case = RootedCase {
        edges: &[[0, 1], [1, 2]],
        costs: &[1, 1],
        prizes: &[2, 2, 0],
        required_node: 2,
    };
    let growth = case.scan_growth();
    let unit = case.ticks_per_unit();
    assert_eq!(
        growth.events,
        [(unit / 2, Event::Merge(0)), (unit, Event::Merge(1))]
    );
}
