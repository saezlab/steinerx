use super::{DirectedSolveError, DirectedWorkspace, solver::search_oriented};
use crate::{DiGraph, Orientation};

/// Default number of top-ranked candidate roots evaluated for [`crate::RootSpec::Any`].
pub(crate) const DEFAULT_TOP_K_ROOTS: usize = 64;

/// Maximum number of mandatory terminals sampled for backward stem-distance
/// scoring during [`crate::RootSpec::Any`] screening.
pub(crate) const MAX_SAMPLED_TERMINALS: usize = 32;

/// Candidate roots selected by [`screen_any_roots`] together with whether the
/// candidate list covers every non-dominated feasible root (`exhaustive == true`).
pub(crate) struct ScreenedRoots {
    pub(crate) candidates: Vec<usize>,
    pub(crate) exhaustive: bool,
}

/// Localized $V_{\text{anc}}(K)$ screening for [`crate::RootSpec::Any`]:
///
/// 1. Computes the backward ancestor cone $V_{\text{anc}}(K)$ for
///    $K = T \cup \{v : \pi_v > 0\}$.
/// 2. Runs iterative Tarjan SCC + condensation DAG on $V_{\text{anc}}(K)$
///    (safe on arbitrarily deep paths).
/// 3. When $T \neq \emptyset$, filters strictly to common ancestors of all
///    $t \in T$ via bottom-up bitset propagation on the condensation DAG
///    (failing fast with [`DirectedSolveError::Infeasible`] if empty).
/// 4. Prunes unprized degree-1 dead stems (keeping $K$ plus branching vertices
///    with $\ge 2$ distinct outgoing neighbors inside $V_{\text{anc}}(K)$, with
///    fallback to all feasible vertices when none qualify, e.g. a pure cycle).
/// 5. Ranks candidates by bottom-up distance-discounted reachable prize (and
///    backward stem distance to $T$ when $T \neq \emptyset$) and returns up to
///    `top_k_roots` deterministic candidates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn screen_any_roots(
    graph: &DiGraph,
    costs: &[f64],
    orientation: Orientation,
    positive_prizes: &[(usize, f64)],
    required_terminals: &[usize],
    top_k_roots: Option<usize>,
    ws: &mut DirectedWorkspace,
) -> Result<ScreenedRoots, DirectedSolveError> {
    if graph.num_nodes() == 0 {
        return Ok(ScreenedRoots {
            candidates: Vec::new(),
            exhaustive: true,
        });
    }

    // 1. Backward ancestor cone V_anc(K).
    ws.anc_marks.reset();
    ws.bfs_queue.clear();
    ws.prize_table.reset();
    for &(v, p) in positive_prizes {
        ws.prize_table.set(v, p);
        if ws.anc_marks.insert(v) {
            ws.bfs_queue.push(v);
        }
    }
    for &t in required_terminals {
        if ws.anc_marks.insert(t) {
            ws.bfs_queue.push(t);
        }
    }

    if ws.bfs_queue.is_empty() {
        // K = ∅ -> optimal unrooted arborescence is singleton [0] with objective 0.0.
        return Ok(ScreenedRoots {
            candidates: vec![0],
            exhaustive: true,
        });
    }

    let mut cursor = 0usize;
    while cursor < ws.bfs_queue.len() {
        let v = ws.bfs_queue[cursor];
        cursor += 1;
        graph.for_each_backward(orientation, v, |_arc, u| {
            if ws.anc_marks.insert(u) {
                ws.bfs_queue.push(u);
            }
        });
    }

    let anc_nodes = ws.bfs_queue.clone();
    let k = anc_nodes.len();
    ws.node_to_local.reset();
    for (local_i, &global_v) in anc_nodes.iter().enumerate() {
        ws.node_to_local.set(global_v, local_i);
    }

    // Build compact local CSR over V_anc(K) (keeping min cost per distinct (u, v) pair)
    // and track distinct outgoing degree in V_anc(K) + min outgoing arc cost per vertex.
    let mut adj_offsets = Vec::with_capacity(k + 1);
    let mut adj_targets = Vec::new();
    let mut adj_costs = Vec::new();
    let mut distinct_out_deg = vec![0usize; k];
    let mut min_out_cost = vec![f64::INFINITY; k];
    let mut scratch_neighbors: Vec<(usize, f64)> = Vec::new();

    adj_offsets.push(0);
    for (lu, &gu) in anc_nodes.iter().enumerate() {
        scratch_neighbors.clear();
        graph.for_each_forward(orientation, gu, |arc_id, gv| {
            if ws.anc_marks.contains(gv) {
                let lv = *ws.node_to_local.get(gv).unwrap();
                if lv != lu {
                    scratch_neighbors.push((lv, costs[arc_id]));
                }
            }
        });
        scratch_neighbors.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        scratch_neighbors.dedup_by(|b, a| a.0 == b.0);

        distinct_out_deg[lu] = scratch_neighbors.len();
        for &(lv, c) in &scratch_neighbors {
            adj_targets.push(lv);
            adj_costs.push(c);
            if c < min_out_cost[lu] {
                min_out_cost[lu] = c;
            }
        }
        adj_offsets.push(adj_targets.len());
    }

    // 2. Iterative Tarjan's SCC algorithm on V_anc(K).
    // Emits SCCs in reverse topological order: for every DAG edge c -> d, d < c.
    let mut disc = vec![usize::MAX; k];
    let mut low = vec![0usize; k];
    let mut on_stack = vec![false; k];
    let mut tarjan_stack = Vec::with_capacity(k);
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
    let mut scc_of = vec![usize::MAX; k];
    let mut num_sccs = 0usize;
    let mut timer = 0usize;

    for start in 0..k {
        if disc[start] != usize::MAX {
            continue;
        }
        disc[start] = timer;
        low[start] = timer;
        timer += 1;
        on_stack[start] = true;
        tarjan_stack.push(start);
        dfs_stack.push((start, adj_offsets[start]));

        while let Some((u_val, e_idx)) = dfs_stack.last_mut() {
            let u = *u_val;
            if *e_idx < adj_offsets[u + 1] {
                let v = adj_targets[*e_idx];
                *e_idx += 1;
                if disc[v] == usize::MAX {
                    disc[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    on_stack[v] = true;
                    tarjan_stack.push(v);
                    dfs_stack.push((v, adj_offsets[v]));
                } else if on_stack[v] {
                    low[u] = low[u].min(disc[v]);
                }
            } else {
                dfs_stack.pop();
                if low[u] == disc[u] {
                    let cid = num_sccs;
                    num_sccs += 1;
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        scc_of[w] = cid;
                        if w == u {
                            break;
                        }
                    }
                }
                if let Some(&(parent, _)) = dfs_stack.last() {
                    low[parent] = low[parent].min(low[u]);
                }
            }
        }
    }

    // Build deduplicated condensation DAG edges (c -> d, min_cost) grouped by source SCC `c`.
    let mut scc_prize = vec![0.0_f64; num_sccs];
    let mut dag_raw: Vec<(usize, usize, f64)> = Vec::new();
    for lu in 0..k {
        let cu = scc_of[lu];
        let p = ws.prize_table.get(anc_nodes[lu]).copied().unwrap_or(0.0);
        scc_prize[cu] += p;
        for idx in adj_offsets[lu]..adj_offsets[lu + 1] {
            let cv = scc_of[adj_targets[idx]];
            if cu != cv {
                debug_assert!(cv < cu, "Tarjan emits SCCs in reverse topological order");
                dag_raw.push((cu, cv, adj_costs[idx]));
            }
        }
    }
    dag_raw.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
    });
    dag_raw.dedup_by(|b, a| a.0 == b.0 && a.1 == b.1);

    let mut dag_offsets = vec![0usize; num_sccs + 1];
    for &(cu, _, _) in &dag_raw {
        dag_offsets[cu + 1] += 1;
    }
    for c in 0..num_sccs {
        dag_offsets[c + 1] += dag_offsets[c];
    }

    // 3. Common-ancestor filter on condensation DAG when required_terminals is non-empty.
    // Process required SCCs in fixed-width bitset blocks (64-bit fast path or 256-bit
    // chunks) so peak memory stays O(|SCCs|) instead of O(|SCCs| * |T_scc|).
    let mut scc_feasible = vec![true; num_sccs];
    if !required_terminals.is_empty() {
        let mut req_sccs: Vec<usize> = required_terminals
            .iter()
            .map(|&t| scc_of[*ws.node_to_local.get(t).expect("terminal in V_anc(K)")])
            .collect();
        req_sccs.sort_unstable();
        req_sccs.dedup();

        if req_sccs.len() <= 64 {
            let mut reach = vec![0u64; num_sccs];
            let mut target = 0u64;
            for (bit_i, &scc_id) in req_sccs.iter().enumerate() {
                let bit = 1u64 << bit_i;
                reach[scc_id] |= bit;
                target |= bit;
            }

            let mut any_feasible = false;
            for c in 0..num_sccs {
                let mut acc = reach[c];
                for &(_, d, _) in &dag_raw[dag_offsets[c]..dag_offsets[c + 1]] {
                    acc |= reach[d];
                }
                reach[c] = acc;
                let full = acc == target;
                scc_feasible[c] = full;
                any_feasible |= full;
            }

            if !any_feasible {
                return Err(DirectedSolveError::Infeasible {
                    root: None,
                    unreachable_terminal: required_terminals[0],
                });
            }
        } else {
            const BLOCK_WORDS: usize = 4;
            const BLOCK_BITS: usize = BLOCK_WORDS * 64;
            let mut reach = vec![[0u64; BLOCK_WORDS]; num_sccs];

            for (chunk_idx, chunk) in req_sccs.chunks(BLOCK_BITS).enumerate() {
                if chunk_idx > 0 {
                    reach.fill([0u64; BLOCK_WORDS]);
                }
                let mut target = [0u64; BLOCK_WORDS];
                for (bit_i, &scc_id) in chunk.iter().enumerate() {
                    let w = bit_i >> 6;
                    let bit = 1u64 << (bit_i & 63);
                    reach[scc_id][w] |= bit;
                    target[w] |= bit;
                }

                let mut any_feasible = false;
                for c in 0..num_sccs {
                    let mut acc = reach[c];
                    for &(_, d, _) in &dag_raw[dag_offsets[c]..dag_offsets[c + 1]] {
                        let rd = reach[d];
                        for w in 0..BLOCK_WORDS {
                            acc[w] |= rd[w];
                        }
                    }
                    reach[c] = acc;
                    if scc_feasible[c] {
                        if acc == target {
                            any_feasible = true;
                        } else {
                            scc_feasible[c] = false;
                        }
                    }
                }

                if !any_feasible {
                    return Err(DirectedSolveError::Infeasible {
                        root: None,
                        unreachable_terminal: required_terminals[0],
                    });
                }
            }
        }
    }

    // 4. Bottom-up distance-discounted reachable prize on condensation DAG.
    // Cap each SCC score at total query prize so reconvergent diamond DAGs cannot
    // exponentially double-count prizes or overflow to +inf.
    let total_prize_cap: f64 = positive_prizes
        .iter()
        .fold(0.0_f64, |acc, &(_, p)| (acc + p).min(f64::MAX));
    let mut scc_score = vec![0.0_f64; num_sccs];
    for c in 0..num_sccs {
        let mut score = scc_prize[c].min(total_prize_cap);
        for &(_, d, min_c) in &dag_raw[dag_offsets[c]..dag_offsets[c + 1]] {
            let contrib = scc_score[d] - min_c;
            if contrib > 0.0 {
                score = (score + contrib).min(total_prize_cap);
            }
        }
        scc_score[c] = score;
    }

    // 5. Stem pruning: keep vertices in K or branching vertices (distinct_out_deg >= 2).
    let mut is_in_k = vec![false; k];
    for &(v, _) in positive_prizes {
        if let Some(&lv) = ws.node_to_local.get(v) {
            is_in_k[lv] = true;
        }
    }
    for &t in required_terminals {
        if let Some(&lv) = ws.node_to_local.get(t) {
            is_in_k[lv] = true;
        }
    }

    let mut candidates_local: Vec<usize> = (0..k)
        .filter(|&lu| scc_feasible[scc_of[lu]] && (is_in_k[lu] || distinct_out_deg[lu] >= 2))
        .collect();
    if candidates_local.is_empty() {
        // Fallback (e.g., pure directed cycle with no branching vertices and zero prizes).
        candidates_local = (0..k).filter(|&lu| scc_feasible[scc_of[lu]]).collect();
    }

    // 6. Optional backward stem-distance scoring when T != ∅ (all terminals up to
    //    `MAX_SAMPLED_TERMINALS`, or evenly spaced endpoints-inclusive samples otherwise).
    let mut stem_penalty = vec![0.0_f64; k];
    if !required_terminals.is_empty() {
        let rev = orientation.reversed();
        let num_req = required_terminals.len();
        let sample_count = num_req.min(MAX_SAMPLED_TERMINALS);
        for s_idx in 0..sample_count {
            let t_idx = if sample_count == num_req || sample_count <= 1 {
                s_idx
            } else {
                ((s_idx as u64 * (num_req - 1) as u64) / (sample_count - 1) as u64) as usize
            };
            let t = required_terminals[t_idx];
            let _ = search_oriented(&mut ws.dijkstra, graph, costs, rev, &[t], None, None, false);
            for &lu in &candidates_local {
                let gv = anc_nodes[lu];
                if let Some(d_sum) = ws.dijkstra.exact_node_sum(costs, gv) {
                    stem_penalty[lu] += d_sum.finish().unwrap_or(f64::INFINITY);
                } else {
                    stem_penalty[lu] = f64::INFINITY;
                }
            }
        }
    }

    // Rank candidates:
    // - Higher (scc_score - stem_penalty) first (preferring deepest branching LCA with high
    //   discounted prize and low distance to T),
    // - Then higher own prize (prefers prized entry points inside an SCC),
    // - Then lower min_out_cost (prefers low-cost exit from an SCC),
    // - Deterministic tie-break by smaller global vertex ID.
    let mut ranked: Vec<(f64, f64, f64, usize)> = candidates_local
        .into_iter()
        .map(|lu| {
            let gv = anc_nodes[lu];
            let base = scc_score[scc_of[lu]];
            let primary = if required_terminals.is_empty() {
                base
            } else if stem_penalty[lu].is_finite() {
                base - stem_penalty[lu]
            } else {
                f64::NEG_INFINITY
            };
            let own_prize = ws.prize_table.get(gv).copied().unwrap_or(0.0);
            (primary, own_prize, min_out_cost[lu], gv)
        })
        .collect();

    ranked.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let truncated = top_k_roots.is_some_and(|limit| ranked.len() > limit.max(1));
    if let Some(limit) = top_k_roots {
        ranked.truncate(limit.max(1));
    }

    let mut selected: Vec<usize> = ranked.into_iter().map(|(_, _, _, gv)| gv).collect();

    // When T is empty and positive prizes exist, preserve the highest-prize singleton
    // vertex in the candidate list so RootSpec::Any never performs worse than the
    // best singleton even under small `top_k_roots` (including `top_k_roots = Some(1)`).
    if required_terminals.is_empty() && !selected.is_empty() {
        if let Some((v_max, _)) = positive_prizes
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        {
            if !selected.contains(&v_max) {
                let last = selected.len() - 1;
                selected[last] = v_max;
            }
        }
    }

    Ok(ScreenedRoots {
        candidates: selected,
        exhaustive: !truncated,
    })
}
