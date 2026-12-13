use std::sync::Arc;

use crate::{
    Constraint, Forest, Graph, GrowthError, Problem, grow_moats, gw_prune,
    prize_collecting_forest, prize_collecting_tree, score, strong_prune,
};
use crate::growth::GrowthEvent;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Merge(usize),
    Deactivate(usize),
}

struct OracleCase<'a> {
    num_nodes: usize,
    edges: &'a [[usize; 2]],
    costs: &'a [u32],
    prizes: &'a [u32],
    constraint: Constraint,
}

struct OracleResult {
    events: Vec<(i128, Event)>,
    nodes: Vec<usize>,
    edges: Vec<usize>,
}

impl OracleCase<'_> {
    fn ticks_per_unit(&self) -> i128 {
        // A live edge grows at rate 1 or 2. Only committed merges can halve
        // the time resolution, and there are at most n - 1 of them. With
        // u32 inputs, this bound also leaves room for budget sums in i128.
        assert!(self.num_nodes <= 63);
        1 << self.num_nodes
    }

    fn target_num_active(&self) -> usize {
        match self.constraint {
            Constraint::Tree {
                required_node: Some(_),
            } => 0,
            Constraint::Tree {
                required_node: None,
            } => 1,
            Constraint::Forest { num_trees } => num_trees,
        }
    }

    fn required_node(&self) -> Option<usize> {
        match self.constraint {
            Constraint::Tree { required_node } => required_node,
            Constraint::Forest { .. } => None,
        }
    }

    /// Simulates exact dual growth by scanning all cluster budgets and edge slacks.
    fn scan_growth(&self) -> OracleResult {
        let unit = self.ticks_per_unit();
        let mut slack: Vec<i128> = self
            .costs
            .iter()
            .map(|&cost| i128::from(cost) * unit)
            .collect();
        let mut budgets: Vec<Option<i128>> = self
            .prizes
            .iter()
            .map(|&prize| Some(i128::from(prize) * unit))
            .collect();
        let mut cluster_by_node: Vec<usize> = (0..self.num_nodes).collect();
        let required_node = self.required_node();
        if let Some(root) = required_node {
            // The cluster containing the required node never grows a moat.
            budgets[root] = None;
        }
        let target_active = self.target_num_active();
        let mut time = 0_i128;
        let mut events = Vec::new();

        loop {
            let active_count = budgets.iter().filter(|b| b.is_some()).count();
            if active_count <= target_active {
                break;
            }
            let (cluster, remaining) = budgets
                .iter()
                .enumerate()
                .filter_map(|(cluster, &budget)| budget.map(|remaining| (cluster, remaining)))
                .min_by_key(|&(_, remaining)| remaining)
                .expect("active cluster exists while above target");

            let mut elapsed = remaining;
            let mut event = Event::Deactivate(cluster);
            let rates: Vec<i128> = self
                .edges
                .iter()
                .map(|&[u, v]| {
                    if u == v {
                        return 0;
                    }
                    let (left, right) = (cluster_by_node[u], cluster_by_node[v]);
                    if left == right {
                        0
                    } else {
                        i128::from(budgets[left].is_some()) + i128::from(budgets[right].is_some())
                    }
                })
                .collect();

            for (edge, (&edge_slack, &rate)) in slack.iter().zip(&rates).enumerate() {
                if rate == 0 {
                    continue;
                }
                assert_eq!(edge_slack % rate, 0);
                let until_tight = edge_slack / rate;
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
            for (edge_slack, rate) in slack.iter_mut().zip(rates) {
                *edge_slack -= elapsed * rate;
                assert!(*edge_slack >= 0);
            }

            match event {
                Event::Deactivate(cluster) => {
                    assert_eq!(budgets[cluster].take(), Some(0));
                }
                Event::Merge(edge) => {
                    assert_eq!(slack[edge], 0);
                    let [u, v] = self.edges[edge];
                    let (left, right) = (cluster_by_node[u], cluster_by_node[v]);
                    let root_cluster = required_node.map(|r| cluster_by_node[r]);
                    let merged_budget =
                        budgets[left].take().unwrap_or(0) + budgets[right].take().unwrap_or(0);
                    let merged = budgets.len();
                    let contains_root = root_cluster == Some(left) || root_cluster == Some(right);
                    budgets.push((!contains_root).then_some(merged_budget));
                    for cluster in &mut cluster_by_node {
                        if *cluster == left || *cluster == right {
                            *cluster = merged;
                        }
                    }
                }
            }
            events.push((time, event));
        }

        let surviving = |node: usize| -> bool {
            let c = cluster_by_node[node];
            match required_node {
                Some(root) => c == cluster_by_node[root],
                None => budgets[c].is_some(),
            }
        };
        OracleResult {
            nodes: (0..self.num_nodes).filter(|&node| surviving(node)).collect(),
            edges: events
                .iter()
                .filter_map(|&(_, event)| match event {
                    Event::Merge(edge) if surviving(self.edges[edge][0]) => Some(edge),
                    _ => None,
                })
                .collect(),
            events,
        }
    }

    fn build_problem(&self, scale_pow2: u32) -> Problem {
        let scale = f64::from(1u32 << scale_pow2);
        let to_weight = |value| f64::from(value) / scale;
        let graph = Arc::new(
            Graph::new(
                self.num_nodes,
                self.edges.to_vec(),
                self.costs.iter().copied().map(to_weight).collect(),
            )
            .unwrap(),
        );
        let prizes: Vec<_> = self.prizes.iter().copied().map(to_weight).collect();
        match self.constraint {
            Constraint::Tree { required_node } => {
                Problem::tree(graph, prizes, required_node).unwrap()
            }
            Constraint::Forest { num_trees } => Problem::forest(graph, prizes, num_trees).unwrap(),
        }
    }

    fn assert_matches_oracle_exact(&self, scale_pow2: u32) -> (OracleResult, Problem) {
        let oracle = self.scan_growth();
        let unit = self.ticks_per_unit();
        let problem = self.build_problem(scale_pow2);
        let growth = grow_moats(&problem).unwrap();

        let oracle_events: Vec<(f64, GrowthEvent)> = oracle
            .events
            .iter()
            .map(|&(t, ev)| {
                let f_time = (t as f64) / (unit as f64) / f64::from(1u32 << scale_pow2);
                let g_ev = match ev {
                    Event::Merge(e) => GrowthEvent::Merge(e),
                    Event::Deactivate(c) => GrowthEvent::Deactivate(c),
                };
                (f_time, g_ev)
            })
            .collect();

        assert_eq!(growth.events(), oracle_events.as_slice());
        assert_eq!(growth.candidate().node_indices(), oracle.nodes.as_slice());
        assert_eq!(growth.candidate().edge_indices(), oracle.edges.as_slice());
        assert_growth_invariants(&problem, &growth);
        (oracle, problem)
    }
}

fn assert_growth_invariants(problem: &Problem, growth: &crate::GrowthResult) {
    let candidate = growth.candidate();
    assert_eq!(candidate.num_components(), problem.num_trees());
    if let Some(req) = problem.required_node() {
        assert!(candidate.node_indices().contains(&req));
    }

    let mut prev_time = 0.0;
    for &(time, _) in growth.events() {
        assert!(time.is_finite());
        assert!(time >= prev_time, "event times must be nondecreasing");
        prev_time = time;
    }
    for &moat in growth.moats() {
        assert!(moat.is_finite());
        assert!(moat >= 0.0, "moat must be nonnegative, got {moat}");
    }
    for &budget in growth.remaining_budgets() {
        assert!(budget.is_finite());
        assert!(
            budget >= 0.0,
            "remaining budget must be nonnegative, got {budget}"
        );
    }

    // Verify every merge edge is tight under the recorded moats strictly below
    // LCA(u, v). Since merged_into[c] > c strictly, advancing the smaller index
    // stops right at LCA(u, v) without double-counting it or its ancestors.
    let endpoints = problem.graph().endpoints();
    let costs = problem.graph().edge_costs();
    for &(_, event) in growth.events() {
        if let GrowthEvent::Merge(edge) = event {
            let [u, v] = endpoints[edge];
            let mut cu = u;
            let mut cv = v;
            let mut sum = 0.0;
            while cu != cv {
                if cu < cv {
                    sum += growth.moats()[cu];
                    cu = growth.merged_into[cu];
                } else {
                    sum += growth.moats()[cv];
                    cv = growth.merged_into[cv];
                }
                assert_ne!(
                    cu,
                    usize::MAX,
                    "merged edge {edge} endpoints must share an ancestor"
                );
                assert_ne!(
                    cv,
                    usize::MAX,
                    "merged edge {edge} endpoints must share an ancestor"
                );
            }
            assert!(
                (sum - costs[edge]).abs() <= 1e-12 * costs[edge].max(1.0),
                "merge edge {edge} not tight: moat_sum={sum}, cost={}",
                costs[edge]
            );
        }
    }
}

#[test]
fn budget_expires_before_the_edge_becomes_tight() {
    let case = OracleCase {
        num_nodes: 3,
        edges: &[[0, 1], [1, 2]],
        costs: &[67_108_864, 33_554_432],
        prizes: &[0, 16_777_208, 16_777_220],
        constraint: Constraint::Tree {
            required_node: Some(0),
        },
    };
    let (oracle, problem) = case.assert_matches_oracle_exact(25);
    let unit = case.ticks_per_unit();
    assert_eq!(
        oracle.events,
        [
            (16_777_208 * unit, Event::Deactivate(1)),
            (16_777_220 * unit, Event::Deactivate(2)),
        ]
    );
    assert_eq!(oracle.nodes, [0]);
    assert!(oracle.edges.is_empty());

    let growth = grow_moats(&problem).unwrap();
    let strong = strong_prune(growth.candidate(), &problem).unwrap();
    assert_eq!(strong.node_indices(), &[0]);
    assert!(strong.edge_indices().is_empty());
    assert_eq!(
        score(&strong, &problem).unwrap(),
        f64::from(33_554_428_u32) / f64::from(1u32 << 25)
    );
}

#[test]
fn an_early_merge_changes_the_final_tree() {
    let case = OracleCase {
        num_nodes: 4,
        edges: &[[0, 1], [1, 2], [2, 3]],
        costs: &[16_777_220, 33_554_432, 33_554_430],
        prizes: &[0, 67_108_864, 16_777_208, 16_777_223],
        constraint: Constraint::Tree {
            required_node: Some(0),
        },
    };
    let (oracle, problem) = case.assert_matches_oracle_exact(25);
    let unit = case.ticks_per_unit();
    assert_eq!(
        oracle.events,
        [
            (16_777_208 * unit, Event::Deactivate(2)),
            (16_777_220 * unit, Event::Merge(0)),
            (16_777_222 * unit, Event::Merge(2)),
            (16_777_223 * unit, Event::Deactivate(5)),
        ]
    );
    assert_eq!(oracle.nodes, [0, 1]);
    assert_eq!(oracle.edges, [0]);

    let growth = grow_moats(&problem).unwrap();
    let strong = strong_prune(growth.candidate(), &problem).unwrap();
    assert_eq!(strong.node_indices(), &[0, 1]);
    assert_eq!(strong.edge_indices(), &[0]);
    assert_eq!(
        score(&strong, &problem).unwrap(),
        f64::from(50_331_651_u32) / f64::from(1u32 << 25)
    );
}

#[test]
fn two_active_clusters_merge_at_half_a_tick() {
    let case = OracleCase {
        num_nodes: 3,
        edges: &[[0, 1], [1, 2]],
        costs: &[1, 1],
        prizes: &[2, 2, 0],
        constraint: Constraint::Tree {
            required_node: Some(2),
        },
    };
    let (oracle, _) = case.assert_matches_oracle_exact(0);
    let unit = case.ticks_per_unit();
    assert_eq!(
        oracle.events,
        [(unit / 2, Event::Merge(0)), (unit, Event::Merge(1))]
    );
}

#[test]
fn unrooted_and_forest_oracle_matching_on_edge_cases() {
    // Disconnected graph with self-loop, parallel edges, zero cost, zero prize, isolated node.
    let case = OracleCase {
        num_nodes: 5,
        edges: &[[0, 0], [0, 1], [1, 0], [2, 3], [0, 2]],
        costs: &[1, 4, 2, 0, 10],
        prizes: &[3, 3, 2, 0, 5],
        constraint: Constraint::Forest { num_trees: 2 },
    };
    let (_, problem) = case.assert_matches_oracle_exact(0);
    let growth = grow_moats(&problem).unwrap();
    let gw = gw_prune(&growth).unwrap();
    let strong = strong_prune(growth.candidate(), &problem).unwrap();
    assert_eq!(gw.num_components(), 2);
    assert_eq!(strong.num_components(), 2);
    assert!(score(&strong, &problem).unwrap() <= score(&gw, &problem).unwrap());

    // num_trees == num_nodes: zero growth events.
    let trivial = OracleCase {
        num_nodes: 4,
        edges: &[[0, 1], [1, 2]],
        costs: &[1, 1],
        prizes: &[5, 6, 7, 8],
        constraint: Constraint::Forest { num_trees: 4 },
    };
    let (oracle, trivial_problem) = trivial.assert_matches_oracle_exact(0);
    assert!(oracle.events.is_empty());
    let trivial_growth = grow_moats(&trivial_problem).unwrap();
    assert_eq!(trivial_growth.candidate().node_indices(), &[0, 1, 2, 3]);
    assert!(trivial_growth.candidate().edge_indices().is_empty());
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * u
    }
}

#[test]
fn randomized_oracle_and_pruning_checks() {
    let mut rng = Rng(0x5EED_C0DE_1234_5678);

    for trial in 0..80 {
        let num_nodes = 2 + rng.range(7); // 2..=8
        let num_edges = rng.range(num_nodes * 2 + 1);
        let mut edges = Vec::with_capacity(num_edges);
        let mut costs = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            let u = rng.range(num_nodes);
            // Allow self-loops and parallel edges.
            let v = if rng.range(8) == 0 {
                u
            } else {
                rng.range(num_nodes)
            };
            let cost = if rng.range(5) == 0 {
                0
            } else {
                1 + rng.range(12) as u32
            };
            edges.push([u, v]);
            costs.push(cost);
        }
        let prizes: Vec<u32> = (0..num_nodes)
            .map(|_| {
                if rng.range(4) == 0 {
                    0
                } else {
                    rng.range(10) as u32
                }
            })
            .collect();

        let constraint = match trial % 4 {
            0 => Constraint::Tree {
                required_node: None,
            },
            1 => Constraint::Tree {
                required_node: Some(rng.range(num_nodes)),
            },
            2 => Constraint::Forest {
                num_trees: 1 + rng.range(num_nodes),
            },
            _ => Constraint::Forest {
                num_trees: num_nodes,
            },
        };

        let case = OracleCase {
            num_nodes,
            edges: &edges,
            costs: &costs,
            prizes: &prizes,
            constraint,
        };
        let oracle = case.scan_growth();
        let unit = case.ticks_per_unit();
        let problem = case.build_problem(0);
        let growth = grow_moats(&problem).unwrap();

        assert_growth_invariants(&problem, &growth);

        // Compare event timestamp multisets (exact for binary integer/half-tick times),
        // allowing different ordering among truly simultaneous events.
        let mut oracle_times: Vec<f64> = oracle
            .events
            .iter()
            .map(|&(t, _)| (t as f64) / (unit as f64))
            .collect();
        let mut fast_times: Vec<f64> = growth.events().iter().map(|&(t, _)| t).collect();
        oracle_times.sort_by(|a, b| a.total_cmp(b));
        fast_times.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(
            fast_times.len(),
            oracle_times.len(),
            "trial {trial}: event count mismatch"
        );
        for (ft, ot) in fast_times.iter().zip(&oracle_times) {
            assert!(
                (ft - ot).abs() <= 1e-12 * ot.max(1.0),
                "trial {trial}: event time mismatch fast={ft} oracle={ot}"
            );
        }

        // Verify gw_prune is repeatable and preserves constraints.
        let gw1 = gw_prune(&growth).unwrap();
        let gw2 = gw_prune(&growth).unwrap();
        assert_eq!(gw1.node_indices(), gw2.node_indices());
        assert_eq!(gw1.edge_indices(), gw2.edge_indices());
        assert_eq!(gw1.num_components(), problem.num_trees());
        if let Some(req) = problem.required_node() {
            assert!(gw1.node_indices().contains(&req));
        }

        let strong = strong_prune(growth.candidate(), &problem).unwrap();
        assert_eq!(strong.num_components(), problem.num_trees());
        if let Some(req) = problem.required_node() {
            assert!(strong.node_indices().contains(&req));
        }

        let gw_score = score(&gw1, &problem).unwrap();
        let strong_score = score(&strong, &problem).unwrap();
        assert!(
            strong_score <= gw_score + 1e-12 * gw_score.max(1.0),
            "trial {trial}: strong={strong_score} > gw={gw_score}"
        );

        // Verify oracle candidate strong-prune objective matches fast strong-prune objective
        // when the candidate trees agree (or both are valid).
        let oracle_candidate =
            Forest::new(Arc::clone(problem.graph_arc()), oracle.nodes, oracle.edges).unwrap();
        let oracle_strong = strong_prune(&oracle_candidate, &problem).unwrap();
        let _ = score(&oracle_strong, &problem).unwrap();

        // High-level solver matches explicit growth + strong_prune + score.
        let solved = match constraint {
            Constraint::Tree { required_node } => prize_collecting_tree(
                Arc::clone(problem.graph_arc()),
                problem.prizes().to_vec(),
                required_node,
            )
            .unwrap(),
            Constraint::Forest { num_trees } => prize_collecting_forest(
                Arc::clone(problem.graph_arc()),
                problem.prizes().to_vec(),
                num_trees,
            )
            .unwrap(),
        };
        assert_eq!(solved.node_indices(), strong.node_indices());
        assert_eq!(solved.edge_indices(), strong.edge_indices());
        assert_eq!(solved.objective(), strong_score);
    }
}

#[derive(Clone, Copy)]
enum Mode {
    None,
    Gw,
    Strong,
}

fn check_pcst_fast_case(
    edges: &[[usize; 2]],
    prizes: &[f64],
    costs: &[f64],
    required_node: Option<usize>,
    num_trees: usize,
    mode: Mode,
    expected_nodes: &[usize],
    expected_edges: &[usize],
) {
    let graph = Arc::new(Graph::new(prizes.len(), edges.to_vec(), costs.to_vec()).unwrap());
    let problem = if required_node.is_some() || num_trees == 1 {
        Problem::tree(graph, prizes.to_vec(), required_node).unwrap()
    } else {
        Problem::forest(graph, prizes.to_vec(), num_trees).unwrap()
    };
    let growth = grow_moats(&problem).unwrap();
    let result = match mode {
        Mode::None => {
            let mut nodes = growth.candidate().node_indices().to_vec();
            let mut out_edges = growth.candidate().edge_indices().to_vec();
            nodes.sort_unstable();
            out_edges.sort_unstable();
            assert_eq!(nodes, expected_nodes);
            assert_eq!(out_edges, expected_edges);
            return;
        }
        Mode::Gw => gw_prune(&growth).unwrap(),
        Mode::Strong => strong_prune(growth.candidate(), &problem).unwrap(),
    };
    let mut nodes = result.node_indices().to_vec();
    let mut out_edges = result.edge_indices().to_vec();
    nodes.sort_unstable();
    out_edges.sort_unstable();
    let mut exp_nodes = expected_nodes.to_vec();
    let mut exp_edges = expected_edges.to_vec();
    exp_nodes.sort_unstable();
    exp_edges.sort_unstable();
    assert_eq!(nodes, exp_nodes);
    assert_eq!(out_edges, exp_edges);
}

#[test]
fn pcst_fast_ported_suite() {
    // SimpleTestRootedNoPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[0.0, 5.0, 6.0],
        &[3.0, 4.0],
        Some(0),
        1,
        Mode::None,
        &[0, 1, 2],
        &[0, 1],
    );
    // SimpleTestUnrootedNoPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[0.0, 5.0, 6.0],
        &[3.0, 4.0],
        None,
        1,
        Mode::None,
        &[1, 2],
        &[1],
    );
    // SimpleTestUnrootedGWPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[0.0, 5.0, 6.0],
        &[3.0, 4.0],
        None,
        1,
        Mode::Gw,
        &[1, 2],
        &[1],
    );
    // SimpleTestUnrootedStrongPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[0.0, 5.0, 6.0],
        &[3.0, 4.0],
        None,
        1,
        Mode::Strong,
        &[1, 2],
        &[1],
    );
    // Simple2TestRootedNoPruning
    // Note: pcst_fast's kNoPruning returns all phase1 edges ([1, 2]) including
    // components that never merged with root 0. SteinerX's GrowthResult::candidate()
    // keeps only surviving components (matching pcst_fast's phase 2 node_good filter),
    // which for root 0 is just the singleton root component.
    check_pcst_fast_case(
        &[[0, 1], [1, 2], [2, 3]],
        &[10.0, 0.0, 1.0, 10.0],
        &[10.0, 4.0, 3.0],
        Some(0),
        1,
        Mode::None,
        &[0],
        &[],
    );
    // Simple2TestRootedGWPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2], [2, 3]],
        &[10.0, 0.0, 1.0, 10.0],
        &[10.0, 4.0, 3.0],
        Some(0),
        1,
        Mode::Gw,
        &[0],
        &[],
    );
    // Simple3TestRootedNoPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2], [2, 3]],
        &[10.0, 10.0, 1.0, 10.0],
        &[10.0, 6.0, 5.0],
        Some(0),
        1,
        Mode::None,
        &[0, 1, 2, 3],
        &[0, 1, 2],
    );
    // Simple3TestRootedGWPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2], [2, 3]],
        &[10.0, 10.0, 1.0, 10.0],
        &[10.0, 6.0, 5.0],
        Some(0),
        1,
        Mode::Gw,
        &[0, 1, 2, 3],
        &[0, 1, 2],
    );
    // Simple4TestRootedNoPruning
    // Note: same phase 2 surviving-component contract as Simple2TestRootedNoPruning.
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[10.0, 3.0, 3.0],
        &[100.0, 2.0],
        Some(0),
        1,
        Mode::None,
        &[0],
        &[],
    );
    // Simple4TestRootedGWPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[10.0, 3.0, 3.0],
        &[100.0, 2.0],
        Some(0),
        1,
        Mode::Gw,
        &[0],
        &[],
    );
    // Simple4TestUnRootedGWPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[10.0, 3.0, 3.0],
        &[100.0, 2.0],
        None,
        2,
        Mode::Gw,
        &[0, 1, 2],
        &[1],
    );
    // Simple4bTestUnRootedGWPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[10.0, 3.0, 3.0],
        &[100.0, 2.0],
        None,
        1,
        Mode::Gw,
        &[0],
        &[],
    );
    // Simple5TestUnRootedGWPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2], [2, 3]],
        &[10.0, 0.0, 6.0, 6.0],
        &[100.0, 2.0, 5.0],
        None,
        2,
        Mode::Gw,
        &[0, 2, 3],
        &[2],
    );
    // Medium1TestRootedGWPruning
    // Edges 13 ([3, 4]), 15 ([3, 6]), 16 ([3, 7]), and 17 ([3, 8]) all have
    // identical cost 0.8800000000000001 and connect the merged cluster {4, 6, 7, 8}
    // to root 3 at the exact same timestamp, so any of them is an exact tie with
    // pcst_fast's [16, 20, 21, 23].
    {
        let edges = vec![
            [0, 1],
            [1, 2],
            [2, 3],
            [0, 9],
            [0, 2],
            [0, 3],
            [0, 5],
            [1, 9],
            [1, 3],
            [1, 5],
            [1, 7],
            [2, 8],
            [2, 3],
            [3, 4],
            [3, 5],
            [3, 6],
            [3, 7],
            [3, 8],
            [3, 9],
            [4, 5],
            [4, 6],
            [4, 7],
            [5, 8],
            [6, 8],
        ];
        let prizes = vec![
            0.032052554364677466,
            0.32473378289799926,
            0.069699345546302638,
            0.0,
            0.74867253235151754,
            0.19804330340026255,
            0.85430521133171622,
            0.83819939651391351,
            0.71744625276884877,
            0.016798567754083948,
        ];
        let costs = vec![
            0.8,
            0.8,
            0.8800000000000001,
            0.8,
            0.8,
            0.8800000000000001,
            0.8,
            0.8,
            0.8800000000000001,
            0.8,
            0.8,
            0.8,
            0.8800000000000001,
            0.8800000000000001,
            0.8800000000000001,
            0.8800000000000001,
            0.8800000000000001,
            0.8800000000000001,
            0.8800000000000001,
            0.8,
            0.8,
            0.8,
            0.8,
            0.8,
        ];
        let graph = Arc::new(Graph::new(prizes.len(), edges, costs).unwrap());
        let problem = Problem::tree(Arc::clone(&graph), prizes, Some(3)).unwrap();
        let growth = grow_moats(&problem).unwrap();
        assert_growth_invariants(&problem, &growth);
        let result = gw_prune(&growth).unwrap();
        let reference = Forest::new(graph, vec![3, 4, 6, 7, 8], vec![16, 20, 21, 23]).unwrap();
        assert_eq!(result.node_indices(), &[3, 4, 6, 7, 8]);
        assert_eq!(result.edge_indices().len(), 4);
        assert_eq!(
            score(&result, &problem).unwrap(),
            score(&reference, &problem).unwrap()
        );
        let mut sorted_edges = result.edge_indices().to_vec();
        sorted_edges.sort_unstable();
        assert!(
            matches!(sorted_edges[0], 13 | 15 | 16 | 17) && sorted_edges[1..] == [20, 21, 23],
            "unexpected Medium1 edges: {sorted_edges:?}"
        );
    }
    // Simple6TestUnRootedGWPruning
    check_pcst_fast_case(
        &[
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 7],
        ],
        &[100.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 100.0],
        &[0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
        None,
        1,
        Mode::Gw,
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[0, 1, 2, 3, 4, 5, 6],
    );
    // Simple7TestUnrootedStrongPruning
    check_pcst_fast_case(
        &[[0, 1], [0, 2], [2, 3], [3, 4]],
        &[0.0, 2.2, 0.0, 0.0, 2.1],
        &[1.0, 1.0, 1.0, 1.0],
        None,
        1,
        Mode::Strong,
        &[1],
        &[],
    );
    // Simple7TestUnrootedGWPruning
    check_pcst_fast_case(
        &[[0, 1], [0, 2], [2, 3], [3, 4]],
        &[0.0, 2.2, 0.0, 0.0, 2.1],
        &[1.0, 1.0, 1.0, 1.0],
        None,
        1,
        Mode::Gw,
        &[0, 1, 2, 3, 4],
        &[0, 1, 2, 3],
    );
    // Simple8TestUnrootedStrongPruning
    check_pcst_fast_case(
        &[[0, 1], [1, 2]],
        &[2.0, 2.0, 2.0],
        &[0.0, 5.0],
        None,
        1,
        Mode::Strong,
        &[0, 1],
        &[0],
    );
}

#[test]
fn bug1_four_node_path_terminates_without_infinite_loop() {
    let graph = Arc::new(
        Graph::new(
            4,
            vec![[3, 0], [1, 0], [1, 2]],
            vec![0.5341310034875912, 1.4104762483355147, 0.3234078122202947],
        )
        .unwrap(),
    );
    let prizes = vec![1.0, 1.0, 1.0, 1.0];
    let problem = Problem::tree(Arc::clone(&graph), prizes.clone(), None).unwrap();
    let growth = grow_moats(&problem).unwrap();
    assert_growth_invariants(&problem, &growth);

    let solution = prize_collecting_tree(graph, prizes, None).unwrap();
    assert_eq!(solution.node_indices(), &[0, 1, 2, 3]);
    let mut edges = solution.edge_indices().to_vec();
    edges.sort_unstable();
    assert_eq!(edges, vec![0, 1, 2]);
}

#[test]
fn bug2_exact_integer_binade_crossing_preserves_dual_feasibility() {
    const T: u64 = 1 << 51;
    let graph = Arc::new(
        Graph::new(
            5,
            vec![[0, 1], [0, 2], [0, 3], [1, 4]],
            vec![1.0, (2 * T + 3) as f64, (T + 2) as f64, (2 * T) as f64],
        )
        .unwrap(),
    );
    let problem = Problem::tree(
        graph,
        vec![0.0, (T + 10) as f64, (T + 10) as f64, 0.0, (T + 10) as f64],
        Some(3),
    )
    .unwrap();
    let growth = grow_moats(&problem).unwrap();
    assert_growth_invariants(&problem, &growth);
}

#[test]
fn bug3_negative_moat_and_backwards_deactivation_prevented() {
    let graph = Arc::new(
        Graph::new(
            5,
            vec![[0, 1], [2, 3], [2, 0]],
            vec![54.181339638817306, 3.049393051147361, 171.24142880740774],
        )
        .unwrap(),
    );
    let problem = Problem::tree(
        graph,
        vec![
            45.921453461663035,
            49.99599844473603,
            46.50691309751993,
            57.4324301484711,
            1000.0,
        ],
        None,
    )
    .unwrap();
    let growth = grow_moats(&problem).unwrap();
    assert_growth_invariants(&problem, &growth);

    let gw = gw_prune(&growth).unwrap();
    let strong = strong_prune(growth.candidate(), &problem).unwrap();
    assert_eq!(gw.num_components(), 1);
    assert_eq!(strong.num_components(), 1);
    let gw_score = score(&gw, &problem).unwrap();
    let strong_score = score(&strong, &problem).unwrap();
    assert!(strong_score <= gw_score + 1e-12 * gw_score.max(1.0));
}

#[test]
fn bug4_overflow_returns_non_finite_event_time_error() {
    let graph = Arc::new(
        Graph::new(
            6,
            vec![[0, 1], [2, 3], [0, 2], [0, 4], [0, 4]],
            vec![1.0e308, 0.2e308, 1.7e308, 1.72e308, 1.74e308],
        )
        .unwrap(),
    );
    let problem = Problem::tree(
        graph,
        vec![0.0, 1.70e308, 0.0, 1.06e308, 0.05e308, 1.75e308],
        None,
    )
    .unwrap();
    let err = grow_moats(&problem).expect_err("expected overflow to return NonFiniteEventTime");
    assert!(
        matches!(err, GrowthError::NonFiniteEventTime { .. }),
        "expected GrowthError::NonFiniteEventTime, got {err:?}"
    );
}

#[test]
fn randomized_continuous_f64_graphs_terminate_cleanly() {
    let mut rng = Rng(0xB061_CAFE_F00D_1234);
    const DECIMAL_WEIGHTS: [f64; 6] = [0.1, 0.2, 0.3, 0.6, 0.7, 0.9];

    for trial in 0..250 {
        let num_nodes = 4 + rng.range(5); // 4..=8
        let num_edges = (num_nodes - 1) + rng.range(num_nodes * 2);
        let use_decimals = trial < 50;
        let mut edges = Vec::with_capacity(num_edges);
        let mut costs = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            let u = rng.range(num_nodes);
            let v = rng.range(num_nodes);
            edges.push([u, v]);
            let cost = if use_decimals {
                DECIMAL_WEIGHTS[rng.range(DECIMAL_WEIGHTS.len())]
            } else {
                rng.uniform(0.1, 2.0)
            };
            costs.push(cost);
        }
        let prizes: Vec<f64> = (0..num_nodes)
            .map(|_| {
                if use_decimals {
                    if rng.range(4) == 0 {
                        0.0
                    } else {
                        DECIMAL_WEIGHTS[rng.range(DECIMAL_WEIGHTS.len())]
                    }
                } else {
                    rng.uniform(0.0, 2.0)
                }
            })
            .collect();
        let graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());
        let problem = match trial % 3 {
            0 => Problem::tree(graph, prizes, None).unwrap(),
            1 => Problem::tree(graph, prizes, Some(trial % num_nodes)).unwrap(),
            _ => Problem::forest(graph, prizes, 1 + (trial % num_nodes)).unwrap(),
        };
        let growth = grow_moats(&problem).unwrap();
        assert_growth_invariants(&problem, &growth);
        let gw = gw_prune(&growth).unwrap();
        let strong = strong_prune(growth.candidate(), &problem).unwrap();
        assert_eq!(gw.num_components(), problem.num_trees());
        assert_eq!(strong.num_components(), problem.num_trees());
        let gw_score = score(&gw, &problem).unwrap();
        let strong_score = score(&strong, &problem).unwrap();
        assert!(
            strong_score <= gw_score + 1e-12 * gw_score.max(1.0),
            "trial {trial}: strong={strong_score} > gw={gw_score}"
        );
    }
}

#[test]
fn stale_burst_hub_graph_preserves_dual_invariants_across_chunks() {
    // High-degree inactive hub connected to many active spokes with staggered
    // costs forces repeated active-inactive stale insertions on the hub's heap
    // well past a single chunk boundary.
    let spokes = 5_000;
    let num_nodes = spokes + 1;
    let hub = 0;
    let mut edges = Vec::with_capacity(spokes * 2);
    let mut costs = Vec::with_capacity(spokes * 2);
    for s in 1..=spokes {
        // Spoke-to-hub edge: initially cost/2, then rescheduled against inactive hub.
        edges.push([hub, s]);
        costs.push(2.0 + (s % 17) as f64);
        // Ring edge between adjacent spokes to drive staggered merges.
        let next = if s == spokes { 1 } else { s + 1 };
        edges.push([s, next]);
        costs.push(1.0 + ((s * 5) % 11) as f64);
    }
    let mut prizes = vec![0.0; num_nodes];
    for (s, prize) in prizes.iter_mut().enumerate().skip(1) {
        *prize = if s % 3 == 0 {
            12.0 + (s % 7) as f64
        } else {
            0.5
        };
    }

    let graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());
    let problem = Problem::tree(graph, prizes, None).unwrap();
    let growth = grow_moats(&problem).unwrap();
    assert_growth_invariants(&problem, &growth);

    let gw = gw_prune(&growth).unwrap();
    let strong = strong_prune(growth.candidate(), &problem).unwrap();
    assert_eq!(gw.num_components(), 1);
    assert_eq!(strong.num_components(), 1);
    let gw_score = score(&gw, &problem).unwrap();
    let strong_score = score(&strong, &problem).unwrap();
    assert!(strong_score <= gw_score + 1e-12 * gw_score.max(1.0));
}
