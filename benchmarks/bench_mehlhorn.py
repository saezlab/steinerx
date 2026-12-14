"""Benchmark SteinerX Mehlhorn steiner_tree vs NetworkX approximation.steiner_tree."""

from __future__ import annotations

import statistics
import time

import networkx as nx
import numpy as np

from generators import gen_graph, make_rng
import steinerx as sx


def _build_nx_graph(n: int, edges: np.ndarray, costs: np.ndarray) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for (u, v), w in zip(edges.tolist(), costs.tolist()):
        if u != v and (not g.has_edge(u, v) or w < g[u][v]["weight"]):
            g.add_edge(u, v, weight=w)
    return g


def run_case(name: str, topo: str, n: int, k: int, q: int, seed: int) -> None:
    rng = make_rng(seed)
    n_actual, edges, costs = gen_graph(topo, n, rng)
    nx_g = _build_nx_graph(n_actual, edges, costs)
    # Use largest connected component so every random terminal set is connected.
    lcc = sorted(max(nx.connected_components(nx_g), key=len))
    nx_sub = nx_g.subgraph(lcc).copy()
    sx_g = sx.Graph.from_networkx(nx_sub)

    queries = [
        [lcc[int(i)] for i in rng.choice(len(lcc), size=k, replace=False)]
        for _ in range(q)
    ]

    # Single-query comparison (first 5 queries for NetworkX on larger graphs).
    nx_q = min(q, 5 if n >= 4096 else q)
    nx_times = []
    nx_costs = []
    for terms in queries[:nx_q]:
        t0 = time.perf_counter()
        t_nx = nx.algorithms.approximation.steiner_tree(
            nx_sub, terms, weight="weight", method="mehlhorn"
        )
        nx_times.append((time.perf_counter() - t0) * 1e3)
        nx_costs.append(sum(d["weight"] for _, _, d in t_nx.edges(data=True)))

    solver = sx.Solver(sx_g)
    # Warmup
    _ = solver.steiner_tree(terminals=queries[0])
    sx_times = []
    sx_costs = []
    for terms in queries[:nx_q]:
        t0 = time.perf_counter()
        sol = solver.steiner_tree(terminals=terms)
        sx_times.append((time.perf_counter() - t0) * 1e3)
        sx_costs.append(sol.objective)

    # Batch comparison (w=1 vs w=4) across all q queries.
    b1 = sx.BatchSolver(sx_g, workers=1)
    b4 = sx.BatchSolver(sx_g, workers=4)
    _ = b1.steiner_tree(terminals=queries[:2], return_solution=False)
    _ = b4.steiner_tree(terminals=queries[:2], return_solution=False)

    t0 = time.perf_counter()
    _ = b1.steiner_tree(terminals=queries, return_solution=False)
    b1_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    _ = b4.steiner_tree(terminals=queries, return_solution=False)
    b4_ms = (time.perf_counter() - t0) * 1e3

    nx_med = statistics.median(nx_times)
    sx_med = statistics.median(sx_times)
    max_rel = max(
        abs(a - b) / max(b, 1e-12) for a, b in zip(sx_costs, nx_costs)
    )
    print(
        f"{name:<18} n={sx_g.num_nodes:>6} m={sx_g.num_edges:>7} k={k:>2} | "
        f"nx={nx_med:>7.2f}ms  sx={sx_med:>6.3f}ms ({nx_med / sx_med:>5.1f}x) | "
        f"batch(Q={q:>3}): w1={b1_ms:>6.2f}ms w4={b4_ms:>6.2f}ms ({b1_ms / b4_ms:.2f}x) | "
        f"max_cost_diff={max_rel:.2e}"
    )


def main() -> None:
    run_case("er_2k_k10", "er", 2048, 10, 40, 201)
    run_case("er_16k_k20", "er", 16384, 20, 40, 202)
    run_case("ba_16k_k20", "ba", 16384, 20, 40, 203)


if __name__ == "__main__":
    main()
