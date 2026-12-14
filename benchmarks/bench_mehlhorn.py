"""Benchmark SteinerX Mehlhorn steiner_tree vs NetworkX approximation.steiner_tree."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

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


def run_case(name: str, topo: str, n: int, k: int, q: int, seed: int) -> dict[str, Any]:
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
    return {
        "workload": name,
        "topology": topo,
        "num_nodes": sx_g.num_nodes,
        "num_edges": sx_g.num_edges,
        "num_terminals": k,
        "num_queries": q,
        "nx_median_ms": nx_med,
        "sx_median_ms": sx_med,
        "speedup_1w": nx_med / sx_med,
        "batch_w1_ms": b1_ms,
        "batch_w4_ms": b4_ms,
        "batch_4w_per_query_ms": b4_ms / q,
        "batch_scaling_4w": b1_ms / b4_ms,
        "speedup_4w_effective": nx_med / (b4_ms / q),
        "max_cost_diff": max_rel,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one JSON object per workload instead of formatted text.",
    )
    args = parser.parse_args()

    specs = [
        ("er_2k_k10", "er", 2048, 10, 40, 201),
        ("er_16k_k20", "er", 16384, 20, 40, 202),
        ("ba_16k_k20", "ba", 16384, 20, 40, 203),
    ]
    for spec in specs:
        r = run_case(*spec)
        if args.json:
            print(json.dumps(r))
        else:
            print(
                f"{r['workload']:<18} n={r['num_nodes']:>6} m={r['num_edges']:>7} k={r['num_terminals']:>2} | "
                f"nx={r['nx_median_ms']:>7.2f}ms  sx={r['sx_median_ms']:>6.3f}ms ({r['speedup_1w']:>5.1f}x) | "
                f"batch(Q={r['num_queries']:>3}): w1={r['batch_w1_ms']:>6.2f}ms w4={r['batch_w4_ms']:>6.2f}ms "
                f"({r['batch_scaling_4w']:.2f}x) | max_cost_diff={r['max_cost_diff']:.2e}"
            )


if __name__ == "__main__":
    main()
