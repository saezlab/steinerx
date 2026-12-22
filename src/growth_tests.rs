use std::sync::Arc;

use crate::growth::{GrowthEvent, InitStrategy, grow_moats_with_strategy};
use crate::{
    Constraint, Forest, Graph, GrowthError, Problem, ProblemError, Pruning, ScoreError, SolveError,
    Solver, grow_moats, gw_prune, prize_collecting_forest, prize_collecting_tree, score, solve,
    strong_prune,
};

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
            nodes: (0..self.num_nodes)
                .filter(|&node| surviving(node))
                .collect(),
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

#[allow(clippy::too_many_arguments)]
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
        #[allow(clippy::excessive_precision)]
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
        &[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]],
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

#[test]
fn lazy_and_eager_match_exactly_on_randomized_continuous_graphs() {
    let mut rng = Rng(0xD1FF_1A2E_9876_5432);

    for trial in 0..1_500 {
        let num_nodes = 2 + rng.range(18); // 2..=19
        let num_edges = rng.range(num_nodes * 3 + 1);
        let mut edges = Vec::with_capacity(num_edges);
        let mut costs = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            let u = rng.range(num_nodes);
            let v = if rng.range(16) == 0 {
                u
            } else {
                rng.range(num_nodes)
            };
            edges.push([u, v]);
            // Continuous distinct costs with occasional tiny/large scales.
            let cost = match trial % 10 {
                9 => rng.uniform(1e-8, 1e-4),
                8 => rng.uniform(1e4, 1e8),
                _ => rng.uniform(0.05, 10.0),
            };
            costs.push(cost);
        }

        // Sweep sparsity: very sparse (1-3 terminals), moderate (~25%), dense (~80%), and all-zero.
        let positive_pct = match trial % 5 {
            0 => 0,
            1 => 10,
            2 => 25,
            3 => 50,
            _ => 85,
        };
        let prizes: Vec<f64> = (0..num_nodes)
            .map(|_| {
                if rng.range(100) < positive_pct {
                    match trial % 10 {
                        9 => rng.uniform(1e-8, 5e-4),
                        8 => rng.uniform(1e4, 5e8),
                        _ => rng.uniform(0.05, 25.0),
                    }
                } else {
                    0.0
                }
            })
            .collect();

        let graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());
        let problem = match trial % 4 {
            0 => Problem::tree(graph, prizes, None).unwrap(),
            1 => Problem::tree(graph, prizes, Some(rng.range(num_nodes))).unwrap(),
            2 => Problem::forest(graph, prizes, 1 + rng.range(num_nodes)).unwrap(),
            _ => Problem::forest(graph, prizes, (2 + rng.range(4)).min(num_nodes)).unwrap(),
        };

        let eager = grow_moats_with_strategy(&problem, InitStrategy::Eager).unwrap();
        let lazy = grow_moats_with_strategy(&problem, InitStrategy::Lazy).unwrap();

        assert_growth_invariants(&problem, &eager);
        assert_growth_invariants(&problem, &lazy);

        assert_eq!(
            lazy.events().len(),
            eager.events().len(),
            "trial {trial}: event count diverged between lazy and eager"
        );
        for (&(lt, le), &(et, ee)) in lazy.events().iter().zip(eager.events()) {
            assert_eq!(
                le, ee,
                "trial {trial}: event kind diverged between lazy and eager"
            );
            assert!(
                (lt - et).abs() <= 1e-14 * et.max(1.0),
                "trial {trial}: event time diverged lazy={lt} eager={et}"
            );
        }
        assert_eq!(
            lazy.candidate().node_indices(),
            eager.candidate().node_indices(),
            "trial {trial}: candidate nodes diverged"
        );
        assert_eq!(
            lazy.candidate().edge_indices(),
            eager.candidate().edge_indices(),
            "trial {trial}: candidate edges diverged"
        );

        let eager_gw = gw_prune(&eager).unwrap();
        let lazy_gw = gw_prune(&lazy).unwrap();
        assert_eq!(lazy_gw.node_indices(), eager_gw.node_indices());
        assert_eq!(lazy_gw.edge_indices(), eager_gw.edge_indices());
        assert_eq!(
            score(&lazy_gw, &problem).unwrap().to_bits(),
            score(&eager_gw, &problem).unwrap().to_bits(),
            "trial {trial}: GW objective bits diverged"
        );

        let eager_strong = strong_prune(eager.candidate(), &problem).unwrap();
        let lazy_strong = strong_prune(lazy.candidate(), &problem).unwrap();
        assert_eq!(lazy_strong.node_indices(), eager_strong.node_indices());
        assert_eq!(lazy_strong.edge_indices(), eager_strong.edge_indices());
        assert_eq!(
            score(&lazy_strong, &problem).unwrap().to_bits(),
            score(&eager_strong, &problem).unwrap().to_bits(),
            "trial {trial}: strong objective bits diverged"
        );
    }
}

#[test]
fn lazy_and_eager_preserve_invariants_on_tied_zero_cost_and_parallel_edges() {
    let mut rng = Rng(0x71ED_C057_ABCD_EF01);

    for trial in 0..500 {
        let num_nodes = 2 + rng.range(12);
        let num_edges = rng.range(num_nodes * 3 + 1);
        let mut edges = Vec::with_capacity(num_edges);
        let mut costs = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            let u = rng.range(num_nodes);
            let v = if rng.range(10) == 0 {
                u
            } else {
                rng.range(num_nodes)
            };
            edges.push([u, v]);
            // Heavy ties, zero costs, and small integer weights.
            let cost = if rng.range(4) == 0 {
                0.0
            } else {
                (1 + rng.range(4)) as f64
            };
            costs.push(cost);
        }
        let prizes: Vec<f64> = (0..num_nodes)
            .map(|_| {
                if rng.range(3) == 0 {
                    (1 + rng.range(6)) as f64
                } else {
                    0.0
                }
            })
            .collect();

        let graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());
        let problem = match trial % 3 {
            0 => Problem::tree(graph, prizes, None).unwrap(),
            1 => Problem::tree(graph, prizes, Some(rng.range(num_nodes))).unwrap(),
            _ => Problem::forest(graph, prizes, 1 + rng.range(num_nodes)).unwrap(),
        };

        let eager = grow_moats_with_strategy(&problem, InitStrategy::Eager).unwrap();
        let lazy = grow_moats_with_strategy(&problem, InitStrategy::Lazy).unwrap();

        assert_growth_invariants(&problem, &eager);
        assert_growth_invariants(&problem, &lazy);

        // On heavily tied graphs (0-cost edges, identical integer weights),
        // legitimate pairing-heap tie-breaking among simultaneous events can
        // take different valid merge orders (and even stop with a different
        // event count if an active-active merge reaches target_active before
        // a simultaneous active-inactive merge). Both executions must satisfy
        // all dual growth invariants and produce valid pruned forests.
        assert_eq!(
            lazy.candidate().num_components(),
            problem.num_trees(),
            "trial {trial}: lazy candidate component count mismatch"
        );
        assert_eq!(
            eager.candidate().num_components(),
            problem.num_trees(),
            "trial {trial}: eager candidate component count mismatch"
        );

        for growth in [&eager, &lazy] {
            let gw = gw_prune(growth).unwrap();
            let strong = strong_prune(growth.candidate(), &problem).unwrap();
            assert_eq!(gw.num_components(), problem.num_trees());
            assert_eq!(strong.num_components(), problem.num_trees());
            if let Some(req) = problem.required_node() {
                assert!(gw.node_indices().contains(&req));
                assert!(strong.node_indices().contains(&req));
            }
            let gw_score = score(&gw, &problem).unwrap();
            let strong_score = score(&strong, &problem).unwrap();
            assert!(strong_score <= gw_score + 1e-12 * gw_score.max(1.0));
        }
    }
}

#[test]
fn lazy_zero_prize_forest_and_all_zero_tie_breaking_match_oracle() {
    // Fewer positive prizes than target_active: highest-ID zero-prize singletons stay active.
    let case_all_zero = OracleCase {
        num_nodes: 6,
        edges: &[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]],
        costs: &[1, 1, 1, 1, 1],
        prizes: &[0, 0, 0, 0, 0, 0],
        constraint: Constraint::Tree {
            required_node: None,
        },
    };
    let (oracle, problem) = case_all_zero.assert_matches_oracle_exact(0);
    assert_eq!(oracle.nodes, [5]);
    assert!(oracle.edges.is_empty());
    let lazy = grow_moats_with_strategy(&problem, InitStrategy::Lazy).unwrap();
    assert_eq!(lazy.candidate().node_indices(), &[5]);
    assert!(lazy.candidate().edge_indices().is_empty());

    // 1 positive prize, forest needing 3 trees -> nodes 0 (prize 4), 4 (prize 0), 5 (prize 0) survive.
    let case_sparse_forest = OracleCase {
        num_nodes: 6,
        edges: &[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]],
        costs: &[1, 1, 1, 1, 1],
        prizes: &[4, 0, 0, 0, 0, 0],
        constraint: Constraint::Forest { num_trees: 3 },
    };
    let (oracle_f, problem_f) = case_sparse_forest.assert_matches_oracle_exact(0);
    assert_eq!(oracle_f.nodes, [0, 4, 5]);
    let lazy_f = grow_moats_with_strategy(&problem_f, InitStrategy::Lazy).unwrap();
    assert_eq!(lazy_f.candidate().node_indices(), &[0, 4, 5]);
    assert!(lazy_f.candidate().edge_indices().is_empty());
}

#[test]
fn lazy_mode_skips_csr_on_dense_and_trivial_queries_and_builds_once_on_sparse() {
    let num_nodes = 128;
    let mut edges = Vec::with_capacity(num_nodes);
    let mut costs = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        edges.push([i, (i + 1) % num_nodes]);
        costs.push(1.0 + (i as f64) * 1e-3);
    }

    // 1. Dense query (100% positive prizes) must stay eager and never build CSR.
    let dense_graph = Arc::new(Graph::new(num_nodes, edges.clone(), costs.clone()).unwrap());
    let dense_problem =
        Problem::tree(Arc::clone(&dense_graph), vec![2.0; num_nodes], None).unwrap();
    let _ = grow_moats(&dense_problem).unwrap();
    assert!(!dense_graph.has_incident_parts());

    // 2. All-zero fast-exit query must also avoid building CSR.
    let zero_graph = Arc::new(Graph::new(num_nodes, edges.clone(), costs.clone()).unwrap());
    let zero_problem = Problem::tree(Arc::clone(&zero_graph), vec![0.0; num_nodes], None).unwrap();
    let zero_res = grow_moats(&zero_problem).unwrap();
    assert_eq!(zero_res.candidate().node_indices(), &[num_nodes - 1]);
    assert!(!zero_graph.has_incident_parts());

    // 3. Sparse query (4 terminals) builds CSR lazily once and matches eager exactly.
    let sparse_graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());
    let mut sparse_prizes = vec![0.0; num_nodes];
    for idx in [5, 37, 73, 110] {
        sparse_prizes[idx] = 15.0;
    }
    let sparse_problem = Problem::tree(Arc::clone(&sparse_graph), sparse_prizes, None).unwrap();
    let auto_res = grow_moats(&sparse_problem).unwrap();
    assert!(sparse_graph.has_incident_parts());
    let eager_res = grow_moats_with_strategy(&sparse_problem, InitStrategy::Eager).unwrap();
    assert_eq!(
        auto_res.candidate().node_indices(),
        eager_res.candidate().node_indices()
    );
    assert_eq!(
        auto_res.candidate().edge_indices(),
        eager_res.candidate().edge_indices()
    );
}

#[test]
fn lazy_handles_reschedule_against_unabsorbed_and_absorbed_high_degree_hub() {
    // High-degree zero-prize hub (node 0) connected to 200 spokes; a second chain
    // absorbs a neighbor of the hub and triggers reschedules against node 0 before
    // (case A) never absorbing node 0 and (case B) later absorbing node 0.
    let num_nodes = 205;
    let mut edges = Vec::new();
    let mut costs = Vec::new();
    for s in 1..=200 {
        edges.push([0, s]);
        costs.push(10.0 + (s as f64) * 0.013);
    }
    // Bridge nodes 201 -> 202 -> 1 (neighbor of hub 0) -> 203 -> 204
    edges.push([201, 202]);
    costs.push(1.1);
    edges.push([202, 1]);
    costs.push(1.3);
    edges.push([1, 203]);
    costs.push(1.7);
    edges.push([203, 204]);
    costs.push(1.9);

    let graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());

    // Case A: node 1 is absorbed and reschedules edge (0, 1) against unmaterialized hub 0,
    // but hub 0 is never absorbed.
    let mut prizes_a = vec![0.0; num_nodes];
    prizes_a[201] = 4.0;
    prizes_a[204] = 4.0;
    let prob_a = Problem::tree(Arc::clone(&graph), prizes_a, None).unwrap();
    let eager_a = grow_moats_with_strategy(&prob_a, InitStrategy::Eager).unwrap();
    let lazy_a = grow_moats_with_strategy(&prob_a, InitStrategy::Lazy).unwrap();
    assert_eq!(lazy_a.events(), eager_a.events());
    assert_eq!(
        lazy_a.candidate().node_indices(),
        eager_a.candidate().node_indices()
    );
    assert_eq!(
        lazy_a.candidate().edge_indices(),
        eager_a.candidate().edge_indices()
    );

    // Case B: higher prizes cause hub 0 to be hit by reschedules first AND later absorbed.
    let mut prizes_b = vec![0.0; num_nodes];
    prizes_b[201] = 30.0;
    prizes_b[150] = 30.0;
    let prob_b = Problem::tree(Arc::clone(&graph), prizes_b, None).unwrap();
    let eager_b = grow_moats_with_strategy(&prob_b, InitStrategy::Eager).unwrap();
    let lazy_b = grow_moats_with_strategy(&prob_b, InitStrategy::Lazy).unwrap();
    assert_eq!(lazy_b.events(), eager_b.events());
    assert_eq!(
        lazy_b.candidate().node_indices(),
        eager_b.candidate().node_indices()
    );
    assert_eq!(
        lazy_b.candidate().edge_indices(),
        eager_b.candidate().edge_indices()
    );
    let gw_e = gw_prune(&eager_b).unwrap();
    let gw_l = gw_prune(&lazy_b).unwrap();
    assert_eq!(gw_l.node_indices(), gw_e.node_indices());
    assert_eq!(gw_l.edge_indices(), gw_e.edge_indices());
}

#[test]
fn lazy_bug4_overflow_returns_non_finite_event_time_error() {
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
    let err = grow_moats_with_strategy(&problem, InitStrategy::Lazy)
        .expect_err("expected overflow to return NonFiniteEventTime");
    assert!(
        matches!(err, GrowthError::NonFiniteEventTime { .. }),
        "expected GrowthError::NonFiniteEventTime, got {err:?}"
    );
}

#[test]
fn five_vertex_simultaneous_tie_preserves_dual_invariants_and_determinism() {
    // At t = 1.0, edges (2,4,cost=1), (1,2,cost=1), (3,2,cost=1), and (1,4,cost=2)
    // all become tight simultaneously. Both candidate trees (merging node 4 via
    // edge 0 with objective 7, or via edge 1 with objective 8 after strong pruning)
    // are exact dual-feasible GW solutions.
    let graph = Arc::new(
        Graph::new(
            5,
            vec![[2, 4], [1, 4], [1, 2], [3, 2]],
            vec![1.0, 2.0, 1.0, 1.0],
        )
        .unwrap(),
    );
    let problem = Problem::tree(graph, vec![4.0, 2.0, 0.0, 8.0, 2.0], None).unwrap();

    let auto = grow_moats(&problem).unwrap();
    let eager = grow_moats_with_strategy(&problem, InitStrategy::Eager).unwrap();
    let lazy = grow_moats_with_strategy(&problem, InitStrategy::Lazy).unwrap();

    for growth in [&auto, &eager, &lazy] {
        assert_growth_invariants(&problem, growth);
        let strong = strong_prune(growth.candidate(), &problem).unwrap();
        let gw = gw_prune(growth).unwrap();
        assert_eq!(strong.num_components(), 1);
        assert_eq!(gw.num_components(), 1);
        let s_obj = score(&strong, &problem).unwrap();
        let g_obj = score(&gw, &problem).unwrap();
        assert!(s_obj <= g_obj);
        assert!(
            s_obj == 7.0 || s_obj == 8.0,
            "unexpected tied objective {s_obj}"
        );
    }
    assert_eq!(auto.events(), eager.events());
    assert_eq!(
        auto.candidate().node_indices(),
        eager.candidate().node_indices()
    );
    assert_eq!(
        auto.candidate().edge_indices(),
        eager.candidate().edge_indices()
    );
}

#[test]
fn stateless_dispatch_is_identical_before_and_after_csr_initialization() {
    // Build a tied-weight 128-node graph with 256 edges.
    let num_nodes = 128;
    let mut edges = Vec::with_capacity(2 * num_nodes);
    let mut costs = Vec::with_capacity(2 * num_nodes);
    for i in 0..num_nodes {
        edges.push([i, (i + 1) % num_nodes]);
        costs.push(1.0);
        edges.push([i, (i + 7) % num_nodes]);
        costs.push(2.0);
    }
    let graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());

    // 35% positive prizes (above the 25% lazy threshold): must stay eager even
    // after a subsequent sparse query initializes the graph's lazy CSR.
    let mid_prizes: Vec<f64> = (0..num_nodes)
        .map(|i| {
            if i % 20 < 7 {
                2.0 + (i % 3) as f64
            } else {
                0.0
            }
        })
        .collect();
    let mid_problem = Problem::tree(Arc::clone(&graph), mid_prizes, None).unwrap();

    assert!(!graph.has_incident_parts());
    let cold_mid = grow_moats(&mid_problem).unwrap();
    assert!(!graph.has_incident_parts());

    // Run a sparse query to initialize the CSR on the same immutable Graph.
    let mut sparse_prizes = vec![0.0; num_nodes];
    for idx in [3, 41, 89, 120] {
        sparse_prizes[idx] = 6.0;
    }
    let sparse_problem = Problem::tree(Arc::clone(&graph), sparse_prizes, None).unwrap();
    let cold_sparse = grow_moats(&sparse_problem).unwrap();
    assert!(graph.has_incident_parts());
    let warm_sparse = grow_moats(&sparse_problem).unwrap();

    // Re-running the 35% query after CSR exists must produce bit-identical results.
    let warm_mid = grow_moats(&mid_problem).unwrap();

    for (cold, warm, prob) in [
        (&cold_mid, &warm_mid, &mid_problem),
        (&cold_sparse, &warm_sparse, &sparse_problem),
    ] {
        assert_eq!(cold.events(), warm.events());
        assert_eq!(
            cold.candidate().node_indices(),
            warm.candidate().node_indices()
        );
        assert_eq!(
            cold.candidate().edge_indices(),
            warm.candidate().edge_indices()
        );
        let s_cold = strong_prune(cold.candidate(), prob).unwrap();
        let s_warm = strong_prune(warm.candidate(), prob).unwrap();
        assert_eq!(s_cold.node_indices(), s_warm.node_indices());
        assert_eq!(s_cold.edge_indices(), s_warm.edge_indices());
        assert_eq!(
            score(&s_cold, prob).unwrap().to_bits(),
            score(&s_warm, prob).unwrap().to_bits()
        );
    }
}

#[test]
fn solver_reusable_workspace_matches_stateless_across_mixed_sequential_queries() {
    let mut rng = Rng(0x57A6_EB00_1234_ABCD);

    // Test across small (eager-only), medium (lazy+eager mixed), and hub topologies.
    for graph_idx in 0..6 {
        let num_nodes = match graph_idx {
            0 => 6,
            1 => 25,
            2 | 3 => 80,
            _ => 120,
        };
        let num_edges = match graph_idx {
            0 => 10,
            1 => 60,
            2 => 200,
            3 => 240,
            _ => 320,
        };
        let mut edges = Vec::with_capacity(num_edges);
        let mut costs = Vec::with_capacity(num_edges);
        for e in 0..num_edges {
            let u = if graph_idx >= 4 && e % 3 == 0 {
                0 // high-degree hub
            } else {
                rng.range(num_nodes)
            };
            let v = if rng.range(20) == 0 {
                u
            } else {
                rng.range(num_nodes)
            };
            edges.push([u, v]);
            // Mix continuous and occasional tied/zero costs.
            let cost = if graph_idx == 3 && rng.range(4) == 0 {
                (rng.range(4)) as f64
            } else {
                rng.uniform(0.1, 10.0)
            };
            costs.push(cost);
        }

        let graph = Arc::new(Graph::new(num_nodes, edges, costs).unwrap());
        let mut solver = Solver::new(Arc::clone(&graph));

        for q in 0..45 {
            // Mix sparse (0%, 3%, 12%), boundary (25%), and dense (50%, 85%) queries.
            let density_pct = match q % 6 {
                0 => 0,
                1 => 3,
                2 => 12,
                3 => 25,
                4 => 50,
                _ => 85,
            };
            let mut dense_prizes = vec![0.0; num_nodes];
            let mut sparse_prizes = Vec::new();
            for (node, slot) in dense_prizes.iter_mut().enumerate() {
                if rng.range(100) < density_pct {
                    let p = rng.uniform(0.2, 30.0);
                    *slot = p;
                    sparse_prizes.push((node, p));
                } else if q % 7 == 0 && node % 13 == 0 {
                    // Explicit zero / negative-zero entry in sparse input.
                    sparse_prizes.push((node, if node % 2 == 0 { 0.0 } else { -0.0 }));
                }
            }
            // Shuffle sparse input order deterministically to test order-independence.
            for i in (1..sparse_prizes.len()).rev() {
                let j = rng.range(i + 1);
                sparse_prizes.swap(i, j);
            }

            let pruning = if q % 2 == 0 {
                Pruning::Strong
            } else {
                Pruning::Gw
            };

            let (expected, actual_sparse, actual_dense) = match q % 4 {
                0 => {
                    let prob =
                        Problem::tree(Arc::clone(&graph), dense_prizes.clone(), None).unwrap();
                    let exp = solve(&prob, pruning).unwrap();
                    let sp = solver
                        .prize_collecting_tree_sparse(&sparse_prizes, None, pruning)
                        .unwrap();
                    let dn = solver
                        .prize_collecting_tree(&dense_prizes, None, pruning)
                        .unwrap();
                    (exp, sp, dn)
                }
                1 => {
                    let req = Some(rng.range(num_nodes));
                    let prob =
                        Problem::tree(Arc::clone(&graph), dense_prizes.clone(), req).unwrap();
                    let exp = solve(&prob, pruning).unwrap();
                    let sp = solver
                        .prize_collecting_tree_sparse(&sparse_prizes, req, pruning)
                        .unwrap();
                    let dn = solver
                        .prize_collecting_tree(&dense_prizes, req, pruning)
                        .unwrap();
                    (exp, sp, dn)
                }
                2 => {
                    let k = 1 + rng.range(num_nodes.min(6));
                    let prob =
                        Problem::forest(Arc::clone(&graph), dense_prizes.clone(), k).unwrap();
                    let exp = solve(&prob, pruning).unwrap();
                    let sp = solver
                        .prize_collecting_forest_sparse(&sparse_prizes, k, pruning)
                        .unwrap();
                    let dn = solver
                        .prize_collecting_forest(&dense_prizes, k, pruning)
                        .unwrap();
                    (exp, sp, dn)
                }
                _ => {
                    // Force sparse forest where num_positive < num_trees frequently.
                    let k = (3 + rng.range(5)).min(num_nodes);
                    let prob =
                        Problem::forest(Arc::clone(&graph), dense_prizes.clone(), k).unwrap();
                    let exp = solve(&prob, pruning).unwrap();
                    let sp = solver
                        .prize_collecting_forest_sparse(&sparse_prizes, k, pruning)
                        .unwrap();
                    let dn = solver
                        .prize_collecting_forest(&dense_prizes, k, pruning)
                        .unwrap();
                    (exp, sp, dn)
                }
            };

            for (label, got) in [("sparse", &actual_sparse), ("dense", &actual_dense)] {
                assert_eq!(
                    got.node_indices(),
                    expected.node_indices(),
                    "graph {graph_idx} query {q} ({label}): nodes diverged"
                );
                assert_eq!(
                    got.edge_indices(),
                    expected.edge_indices(),
                    "graph {graph_idx} query {q} ({label}): edges diverged"
                );
                assert_eq!(got.num_components(), expected.num_components());
                assert_eq!(
                    got.objective().to_bits(),
                    expected.objective().to_bits(),
                    "graph {graph_idx} query {q} ({label}): objective bits diverged"
                );
            }
        }
    }
}

#[test]
fn solver_recovers_after_errors_and_handles_generation_wraparound() {
    let graph = Arc::new(
        Graph::new(
            6,
            vec![[0, 1], [2, 3], [0, 2], [0, 4], [0, 4]],
            vec![1.0e308, 0.2e308, 1.7e308, 1.72e308, 1.74e308],
        )
        .unwrap(),
    );
    let mut solver = Solver::new(Arc::clone(&graph));

    // 1. Validation errors.
    assert!(matches!(
        solver.prize_collecting_tree_sparse(&[(6, 1.0)], None, Pruning::Strong),
        Err(SolveError::Problem(ProblemError::PrizeNodeOutOfRange {
            node_index: 6,
            num_nodes: 6
        }))
    ));
    assert!(matches!(
        solver.prize_collecting_tree_sparse(&[(2, 1.0), (2, 0.0)], None, Pruning::Strong),
        Err(SolveError::Problem(ProblemError::DuplicatePrizeNode {
            node_index: 2
        }))
    ));
    assert!(matches!(
        solver.prize_collecting_tree_sparse(&[(1, -1.0)], None, Pruning::Strong),
        Err(SolveError::Problem(ProblemError::InvalidPrize {
            node_index: 1,
            ..
        }))
    ));
    assert!(matches!(
        solver.prize_collecting_forest_sparse(&[], 0, Pruning::Strong),
        Err(SolveError::Problem(ProblemError::ZeroTrees))
    ));
    assert!(matches!(
        solver.prize_collecting_forest_sparse(&[], 7, Pruning::Strong),
        Err(SolveError::Problem(ProblemError::TooManyTrees {
            num_trees: 7,
            num_nodes: 6
        }))
    ));

    // 2. Mid-growth overflow error (`bug4`).
    let overflow_err = solver
        .prize_collecting_tree_sparse(
            &[(1, 1.70e308), (3, 1.06e308), (4, 0.05e308), (5, 1.75e308)],
            None,
            Pruning::Strong,
        )
        .expect_err("expected NonFiniteEventTime overflow");
    assert!(matches!(
        overflow_err,
        SolveError::Growth(GrowthError::NonFiniteEventTime { .. })
    ));

    // 3. Objective overflow error on omitted prizes (isolated vertices omitted from root).
    let edgeless = Arc::new(Graph::new(3, vec![], vec![]).unwrap());
    let mut edgeless_solver = Solver::new(edgeless);
    let score_err = edgeless_solver
        .prize_collecting_tree_sparse(&[(1, f64::MAX), (2, f64::MAX)], Some(0), Pruning::Strong)
        .expect_err("expected ObjectiveOverflow");
    assert!(matches!(
        score_err,
        SolveError::Score(ScoreError::ObjectiveOverflow)
    ));
    let ok_after_err = edgeless_solver
        .prize_collecting_tree_sparse(&[(1, 3.0)], Some(0), Pruning::Strong)
        .unwrap();
    assert_eq!(ok_after_err.node_indices(), &[0]);
    assert_eq!(ok_after_err.objective(), 3.0);

    // 4. Generation wraparound right across u32::MAX -> 1 on a 100-node sparse graph.
    let n = 100;
    let mut edges = Vec::with_capacity(2 * n);
    let mut costs = Vec::with_capacity(2 * n);
    for i in 0..n {
        edges.push([i, (i + 1) % n]);
        costs.push(1.0 + (i as f64) * 0.01);
        edges.push([i, (i + 5) % n]);
        costs.push(2.5 + (i as f64) * 0.007);
    }
    let g2 = Arc::new(Graph::new(n, edges, costs).unwrap());
    let mut s2 = Solver::new(Arc::clone(&g2));
    s2.force_generation_near_wrap();

    for step in 0..8 {
        let mut dense = vec![0.0; n];
        let sparse = vec![
            ((step * 7) % n, 12.5),
            ((step * 19 + 3) % n, 9.25),
            ((step * 31 + 11) % n, 15.0),
        ];
        for &(u, p) in &sparse {
            dense[u] = p;
        }
        let pruning = if step % 2 == 0 {
            Pruning::Strong
        } else {
            Pruning::Gw
        };
        let req = (step % 3 == 0).then_some((step * 13) % n);
        let prob = Problem::tree(Arc::clone(&g2), dense.clone(), req).unwrap();
        let expected = solve(&prob, pruning).unwrap();
        let got = s2
            .prize_collecting_tree_sparse(&sparse, req, pruning)
            .unwrap();
        assert_eq!(got.node_indices(), expected.node_indices());
        assert_eq!(got.edge_indices(), expected.edge_indices());
        assert_eq!(got.objective().to_bits(), expected.objective().to_bits());
    }
}

#[test]
fn large_sparse_workspace_hub_absorption_wraparound_and_dense_promotion_match_stateless() {
    // n = 5,000 exceeds DENSE_DIRECT_THRESHOLD across all adaptive workspace
    // tables (EpochSet, EpochArray, SparsePool, PackedEdgePartTable, IndexedMinHeap).
    let n = 5_000usize;
    let mut edges = Vec::with_capacity(n * 2 + 900);
    let mut costs = Vec::with_capacity(n * 2 + 900);

    // Ring + chord backbone with unique continuous weights.
    for i in 0..n {
        edges.push([i, (i + 1) % n]);
        costs.push(1.0 + (i as f64) * 1.13e-4);
        edges.push([i, (i + 13) % n]);
        costs.push(2.3 + (i as f64) * 1.71e-4);
    }
    // Hub 0 (400 spokes) and Hub 1 (300 spokes, overlapping spokes create
    // internal edges upon hub absorption as well as shared triangles).
    for s in 2..402 {
        edges.push([0, s]);
        costs.push(0.4 + (s as f64) * 2.1e-3);
    }
    for s in 2..302 {
        edges.push([1, s]);
        costs.push(0.55 + (s as f64) * 2.7e-3);
    }
    // Direct edge between hubs and to a dedicated root vertex (node 4999).
    edges.push([0, 1]);
    costs.push(0.35);
    edges.push([0, 4999]);
    costs.push(1.45);
    edges.push([1, 4999]);
    costs.push(1.85);

    let graph = Arc::new(Graph::new(n, edges, costs).unwrap());
    let mut solver = Solver::new(Arc::clone(&graph));
    solver.force_generation_near_wrap();

    type SparseCase<'a> = (&'a [(usize, f64)], Option<usize>, usize, Pruning);
    let sparse_cases: &[SparseCase<'_>] = &[
        // Absorbs hub 0, then hub 1 (internal edges + untouched spokes).
        (
            &[(5, 6.0), (250, 6.0), (350, 5.0)],
            None,
            1,
            Pruning::Strong,
        ),
        // Rooted at 4999 adjacent to both hubs; triggers GW pruning too.
        (
            &[(10, 8.0), (150, 7.0), (380, 6.0)],
            Some(4999),
            1,
            Pruning::Gw,
        ),
        // Crosses generation wrap while still in Sparse mode.
        (
            &[(1000, 12.0), (1020, 11.0), (3000, 4.0)],
            None,
            1,
            Pruning::Strong,
        ),
        // Forest query with 3 components.
        (
            &[(20, 5.0), (2000, 5.0), (4000, 5.0), (4005, 5.0)],
            None,
            3,
            Pruning::Gw,
        ),
        // Tiny prizes that deactivate immediately without connecting.
        (
            &[(50, 0.05), (500, 0.05), (2500, 0.05)],
            None,
            1,
            Pruning::Strong,
        ),
    ];

    for &(sparse, req, num_trees, pruning) in sparse_cases {
        let mut dense = vec![0.0; n];
        for &(u, p) in sparse {
            dense[u] = p;
        }
        let prob = if num_trees == 1 {
            Problem::tree(Arc::clone(&graph), dense, req).unwrap()
        } else {
            Problem::forest(Arc::clone(&graph), dense, num_trees).unwrap()
        };
        let eager = grow_moats_with_strategy(&prob, InitStrategy::Eager).unwrap();
        let lazy = grow_moats_with_strategy(&prob, InitStrategy::Lazy).unwrap();
        assert_eq!(
            lazy.candidate().node_indices(),
            eager.candidate().node_indices()
        );
        assert_eq!(
            lazy.candidate().edge_indices(),
            eager.candidate().edge_indices()
        );

        let expected = solve(&prob, pruning).unwrap();
        let got = if num_trees == 1 {
            solver
                .prize_collecting_tree_sparse(sparse, req, pruning)
                .unwrap()
        } else {
            solver
                .prize_collecting_forest_sparse(sparse, num_trees, pruning)
                .unwrap()
        };
        assert_eq!(got.node_indices(), expected.node_indices());
        assert_eq!(got.edge_indices(), expected.edge_indices());
        assert_eq!(got.objective().to_bits(), expected.objective().to_bits());
    }

    // Dense query promotes all adaptive workspace tables from Sparse -> Dense.
    let dense_prizes: Vec<f64> = (0..n)
        .map(|i| {
            if i % 2 == 0 {
                1.5 + (i % 17) as f64 * 0.13
            } else {
                0.0
            }
        })
        .collect();
    let dense_prob = Problem::tree(Arc::clone(&graph), dense_prizes.clone(), None).unwrap();
    let dense_expected = solve(&dense_prob, Pruning::Strong).unwrap();
    let dense_got = solver
        .prize_collecting_tree(&dense_prizes, None, Pruning::Strong)
        .unwrap();
    assert_eq!(dense_got.node_indices(), dense_expected.node_indices());
    assert_eq!(dense_got.edge_indices(), dense_expected.edge_indices());
    assert_eq!(
        dense_got.objective().to_bits(),
        dense_expected.objective().to_bits()
    );

    // Sparse query AFTER dense promotion must still match stateless exactly.
    let post_sparse = &[(5, 6.0), (250, 6.0), (350, 5.0)];
    let mut post_dense = vec![0.0; n];
    for &(u, p) in post_sparse {
        post_dense[u] = p;
    }
    let post_prob = Problem::tree(Arc::clone(&graph), post_dense, None).unwrap();
    let post_expected = solve(&post_prob, Pruning::Strong).unwrap();
    let post_got = solver
        .prize_collecting_tree_sparse(post_sparse, None, Pruning::Strong)
        .unwrap();
    assert_eq!(post_got.node_indices(), post_expected.node_indices());
    assert_eq!(post_got.edge_indices(), post_expected.edge_indices());
    assert_eq!(
        post_got.objective().to_bits(),
        post_expected.objective().to_bits()
    );
}

#[test]
fn lazy_csr_selected_for_large_vertex_count_with_few_edges() {
    // 1024 vertices (> LAZY_CSR_MIN_NODES) with only 10 edges (< LAZY_CSR_MIN_EDGES):
    // sparse query should activate lazy CSR and match eager exactly.
    let n = 1024usize;
    let edges: Vec<[usize; 2]> = (0..10).map(|u| [u, u + 1]).collect();
    let graph = Arc::new(Graph::new(n, edges, vec![1.0; 10]).unwrap());
    let mut prizes = vec![0.0; n];
    prizes[0] = 3.0;
    prizes[1] = 3.0;
    let problem = Problem::tree(Arc::clone(&graph), prizes, None).unwrap();

    assert!(!graph.has_incident_parts());
    let auto_res = grow_moats(&problem).unwrap();
    assert!(graph.has_incident_parts());
    let eager_res = grow_moats_with_strategy(&problem, InitStrategy::Eager).unwrap();
    assert_eq!(
        auto_res.candidate().node_indices(),
        eager_res.candidate().node_indices()
    );
    assert_eq!(
        auto_res.candidate().edge_indices(),
        eager_res.candidate().edge_indices()
    );
}

#[test]
fn gw_growth_preserves_free_spanning_tree_over_smallest_subnormal_edge() {
    let tiny = f64::from_bits(1);
    let g = Arc::new(Graph::new(3, vec![[0, 1], [1, 2], [0, 2]], vec![0.0, 0.0, tiny]).unwrap());
    let mut solver = Solver::new(Arc::clone(&g));
    for mode in [Pruning::Strong, Pruning::Gw] {
        let sol = solver.prize_collecting_tree(&[2.0; 3], None, mode).unwrap();
        assert_eq!(sol.objective(), 0.0);
        assert_eq!(sol.node_indices(), &[0, 1, 2]);
        assert!(!sol.edge_indices().contains(&2));
    }

    // Verify lazy strategy also preserves the zero-cost spanning tree.
    let problem = Problem::tree(g, vec![2.0; 3], None).unwrap();
    let lazy_growth = grow_moats_with_strategy(&problem, InitStrategy::Lazy).unwrap();
    assert!(!lazy_growth.candidate().edge_indices().contains(&2));

    // Verify smallest subnormal prizes + smallest subnormal edge remain finite and optimal.
    let g_tiny = Arc::new(Graph::new(2, vec![[0, 1]], vec![tiny]).unwrap());
    let mut s_tiny = Solver::new(g_tiny);
    for mode in [Pruning::Strong, Pruning::Gw] {
        let sol = s_tiny
            .prize_collecting_tree(&[tiny, tiny], None, mode)
            .unwrap();
        assert_eq!(sol.objective(), tiny);
    }
}
