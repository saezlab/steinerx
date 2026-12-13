"""Stage B permutation benchmark across biologically informative regimes.

Evaluates reusable `steinerx.Solver` throughput, latency, memory, structural
nontriviality (% singleton vs. multi-node Steiner trees with bridge nodes),
objective distribution, and exact selected-ID agreement with stateless
`prize_collecting_tree` across graph topologies, terminal counts, prize scales,
and uniform vs. degree-matched sampling.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from typing import Any

import numpy as np

from generators import gen_graph, make_rng

import steinerx as sx


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _build_degree_bins(num_nodes: int, endpoints: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    deg = np.zeros(num_nodes, dtype=np.int64)
    np.add.at(deg, endpoints[:, 0], 1)
    np.add.at(deg, endpoints[:, 1], 1)
    # Log2 degree bins keep degree-matched sampling meaningful even on BA hubs.
    bins = np.floor(np.log2(np.maximum(deg, 1))).astype(np.int64)
    by_bin: dict[int, np.ndarray] = {}
    for b in np.unique(bins):
        by_bin[int(b)] = np.flatnonzero(bins == b)
    return bins, by_bin


def _sample_permutation(
    rng: np.random.Generator,
    num_nodes: int,
    base_nodes: np.ndarray,
    base_prizes: np.ndarray,
    sampling: str,
    node_bins: np.ndarray,
    by_bin: dict[int, np.ndarray],
) -> dict[int, float]:
    k = len(base_nodes)
    if sampling == "uniform":
        chosen = rng.choice(num_nodes, size=k, replace=False)
        return {int(u): float(p) for u, p in zip(chosen.tolist(), base_prizes.tolist())}

    # Degree-matched sampling: sample without replacement within each log2-degree bin.
    chosen_list: list[int] = []
    used: set[int] = set()
    for orig_u in base_nodes.tolist():
        pool = by_bin[int(node_bins[orig_u])]
        if len(pool) <= len(used):
            candidate = int(rng.integers(0, num_nodes))
            while candidate in used:
                candidate = int(rng.integers(0, num_nodes))
        else:
            for _ in range(32):
                candidate = int(pool[int(rng.integers(0, len(pool)))])
                if candidate not in used:
                    break
            else:
                remaining = [int(x) for x in pool.tolist() if int(x) not in used]
                candidate = (
                    remaining[int(rng.integers(0, len(remaining)))]
                    if remaining
                    else int(rng.integers(0, num_nodes))
                )
                while candidate in used:
                    candidate = int(rng.integers(0, num_nodes))
        used.add(candidate)
        chosen_list.append(candidate)
    return {u: float(p) for u, p in zip(chosen_list, base_prizes.tolist())}


def run_config(
    *,
    topo: str,
    target_n: int,
    k_terms: int,
    scale: float,
    num_perms: int,
    sampling: str,
    verify_count: int,
    seed: int,
) -> dict[str, Any]:
    rng = make_rng(seed)
    n, endpoints, costs = gen_graph(topo, target_n, rng, avg_degree=6.0, attach=2, knn_k=6)
    node_bins, by_bin = _build_degree_bins(n, endpoints)

    base_nodes = rng.choice(n, size=min(n, k_terms), replace=False)
    base_prizes = rng.uniform(25.0, 120.0, size=len(base_nodes)) * scale

    perms = [
        _sample_permutation(rng, n, base_nodes, base_prizes, sampling, node_bins, by_bin)
        for _ in range(num_perms)
    ]

    graph = sx.Graph.from_arrays(endpoints, edge_costs=costs, num_nodes=n)
    solver = sx.Solver(graph)
    # Warmup once so CSR is initialized before measuring permutation throughput.
    _ = solver.prize_collecting_tree(prizes=perms[0], pruning="strong")

    latencies_ms: list[float] = []
    objectives: list[float] = []
    singleton_count = 0
    selected_terminals: list[int] = []
    selected_steiner: list[int] = []
    selected_nodes_counts: list[int] = []
    verified_exact = True

    t_all = time.perf_counter()
    for idx, prize_dict in enumerate(perms):
        t0 = time.perf_counter()
        sol = solver.prize_collecting_tree(prizes=prize_dict, pruning="strong")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        nodes = sol.node_indices
        n_sel = int(len(nodes))
        if n_sel <= 1:
            singleton_count += 1
        n_term = sum(1 for u in nodes.tolist() if u in prize_dict)
        selected_terminals.append(n_term)
        selected_steiner.append(n_sel - n_term)
        selected_nodes_counts.append(n_sel)
        objectives.append(float(sol.objective))

        if idx < verify_count:
            ref = sx.prize_collecting_tree(graph, prizes=prize_dict, pruning="strong")
            if not (
                np.array_equal(nodes, ref.node_indices)
                and np.array_equal(sol.edge_indices, ref.edge_indices)
                and sol.objective == ref.objective
            ):
                verified_exact = False

    total_s = time.perf_counter() - t_all
    arr_ms = np.array(latencies_ms, dtype=np.float64)
    arr_obj = np.array(objectives, dtype=np.float64)
    return {
        "topology": topo,
        "nodes": n,
        "edges": int(len(endpoints)),
        "terminals": k_terms,
        "scale": scale,
        "sampling": sampling,
        "permutations": num_perms,
        "perms_per_sec": num_perms / total_s if total_s > 0 else 0.0,
        "median_ms": float(np.median(arr_ms)),
        "p95_ms": float(np.percentile(arr_ms, 95)),
        "pct_singleton": 100.0 * singleton_count / num_perms,
        "mean_nodes": float(np.mean(selected_nodes_counts)),
        "mean_terminals": float(np.mean(selected_terminals)),
        "mean_steiner": float(np.mean(selected_steiner)),
        "obj_min": float(np.min(arr_obj)),
        "obj_median": float(np.median(arr_obj)),
        "obj_max": float(np.max(arr_obj)),
        "exact_vs_stateless": verified_exact,
        "peak_rss_mb": _peak_rss_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=65536)
    parser.add_argument("--topologies", type=str, default="ba,er,grid")
    parser.add_argument("--terminals", type=str, default="5,20,100")
    parser.add_argument("--scales", type=str, default="0.01,0.1,0.5,1.0")
    parser.add_argument("--sampling", type=str, default="uniform,degree_matched")
    parser.add_argument("--permutations", type=int, default=50)
    parser.add_argument("--verify-stateless", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    topos = [x.strip() for x in args.topologies.split(",") if x.strip()]
    terms = [int(x.strip()) for x in args.terminals.split(",") if x.strip()]
    scales = [float(x.strip()) for x in args.scales.split(",") if x.strip()]
    samplings = [x.strip() for x in args.sampling.split(",") if x.strip()]

    results: list[dict[str, Any]] = []
    if not args.json:
        print(
            f"{'Topo':9s} {'k':>4s} {'Scale':>5s} {'Sampling':14s} | "
            f"{'Perm/s':>8s} {'Med ms':>7s} {'P95 ms':>7s} | "
            f"{'%Sing':>5s} {'Nodes':>6s} {'Terms':>5s} {'Stein':>5s} | {'Exact'}"
        )
        print("-" * 102)

    cfg_idx = 0
    for topo in topos:
        for k in terms:
            for scale in scales:
                for sampling in samplings:
                    cfg_idx += 1
                    row = run_config(
                        topo=topo,
                        target_n=args.nodes,
                        k_terms=k,
                        scale=scale,
                        num_perms=args.permutations,
                        sampling=sampling,
                        verify_count=args.verify_stateless,
                        seed=args.seed + cfg_idx * 17,
                    )
                    results.append(row)
                    if not args.json:
                        print(
                            f"{row['topology']:9s} {row['terminals']:4d} {row['scale']:5.2f} {row['sampling']:14s} | "
                            f"{row['perms_per_sec']:8.1f} {row['median_ms']:7.3f} {row['p95_ms']:7.3f} | "
                            f"{row['pct_singleton']:5.1f} {row['mean_nodes']:6.1f} {row['mean_terminals']:5.1f} {row['mean_steiner']:5.1f} | {row['exact_vs_stateless']}"
                        )

    if args.json:
        print(json.dumps(results, indent=2))
    if not all(r["exact_vs_stateless"] for r in results):
        raise SystemExit("ERROR: Stage B Solver disagreed with stateless solver on at least one permutation.")


if __name__ == "__main__":
    main()
