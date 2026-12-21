"""Compare SteinerX directed solvers & certified reduced-cost arc fixing against
steinerpy's exact HiGHS MIP backend (optional `bench-exact` environment).

Covers two directed graph families across configurable vertex counts:
  - ``cyclic``: directed Erdős–Rényi digraphs with a rooted spanning backbone
    and cycles (average out-degree ~6).
  - ``layered_dag``: 5-layer signaling cascade DAGs (receptors -> adaptors ->
    kinases -> downstream transcription factors) where optimal unrooted roots
    are often zero-prize upstream branching nodes.

For each graph, evaluates three regimes:
  1. ``DST(rooted)``: mandatory-terminal Steiner arborescence (k=10) + certified
     reduced-cost arc elimination before HiGHS.
  2. ``DPCST(rooted)``: rooted prize-collecting arborescence + certified
     reduced-cost arc elimination before HiGHS.
  3. ``DPCST(unrooted)``: unrooted single-tree prize-collecting arborescence
     (``root=None``) vs exact HiGHS unrooted MIP.

Usage:
    pixi run -e bench-exact python benchmarks/compare_steinerpy.py
    pixi run -e bench-exact python benchmarks/compare_steinerpy.py --sizes 60 90 120 --trials 5
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from typing import Any

import networkx as nx
import numpy as np

from steinerx import DiGraph, DiSolver
from steinerx.experimental import DirectedProblem, dual_ascent


def _import_steinerpy() -> Any:
    try:
        import steinerpy
    except ImportError:
        print(
            "steinerpy is not installed. Run with the optional exact benchmark "
            "environment:\n  pixi install -e bench-exact\n  "
            "pixi run -e bench-exact python benchmarks/compare_steinerpy.py",
            file=sys.stderr,
        )
        sys.exit(1)
    return steinerpy


def _make_cyclic_digraph(
    rng: np.random.Generator, n: int, avg_deg: float = 6.0
) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    # Connected backbone out of root 0 guarantees feasibility.
    for v in range(1, n):
        parent = int(rng.integers(0, v))
        g.add_edge(parent, v, weight=float(np.round(rng.uniform(0.5, 5.0), 3)))
    edge_prob = min(0.5, max(0.0, (avg_deg - 1.0) / max(1, n - 1)))
    for u in range(n):
        for v in range(n):
            if u != v and not g.has_edge(u, v) and rng.random() < edge_prob:
                g.add_edge(u, v, weight=float(np.round(rng.uniform(0.5, 5.0), 3)))
    return g


def _make_layered_signaling_dag(
    rng: np.random.Generator, n: int
) -> tuple[nx.DiGraph, list[list[int]]]:
    """Build a 5-layer feed-forward signaling DAG with root 0 at layer 0."""
    # Layer sizes: ~8% receptors (incl. node 0), ~17%, ~25%, ~25%, ~25% TFs.
    l0 = max(3, int(round(0.08 * n)))
    l1 = max(4, int(round(0.17 * n)))
    l2 = max(6, int(round(0.25 * n)))
    l3 = max(6, int(round(0.25 * n)))
    l4 = n - (l0 + l1 + l2 + l3)
    counts = [l0, l1, l2, l3, max(4, l4)]
    # Adjust if rounding shifted total
    while sum(counts) > n:
        counts[counts.index(max(counts))] -= 1
    while sum(counts) < n:
        counts[-1] += 1

    layers: list[list[int]] = []
    cur = 0
    for c in counts:
        layers.append(list(range(cur, cur + c)))
        cur += c

    g = nx.DiGraph()
    g.add_nodes_from(range(n))

    # Connect root 0 to all other receptors and several layer-1 adaptors so root=0
    # is feasible for rooted solves while unrooted solves prefer deeper hubs.
    for r in layers[0][1:]:
        g.add_edge(0, r, weight=float(np.round(rng.uniform(1.5, 4.0), 3)))

    # Each node in layer L >= 1 receives 2..4 parents from layer L-1 (and occasional
    # skip-layer links from L-2).
    for li in range(1, len(layers)):
        prev = layers[li - 1]
        for v in layers[li]:
            deg = min(len(prev), int(rng.integers(2, 5)))
            parents = rng.choice(prev, size=deg, replace=False)
            for p in parents:
                g.add_edge(
                    int(p), v, weight=float(np.round(rng.uniform(0.5, 4.5), 3))
                )
            if li >= 2 and rng.random() < 0.35:
                skip_p = int(rng.choice(layers[li - 2]))
                if not g.has_edge(skip_p, v):
                    g.add_edge(
                        skip_p, v, weight=float(np.round(rng.uniform(1.5, 6.0), 3))
                    )

    # Guarantee every node in layers 1..4 is reachable from root 0.
    reachable = nx.descendants(g, 0) | {0}
    for li in range(1, len(layers)):
        prev_reach = [u for u in layers[li - 1] if u in reachable]
        for v in layers[li]:
            if v not in reachable:
                p = int(rng.choice(prev_reach))
                g.add_edge(p, v, weight=float(np.round(rng.uniform(0.5, 4.5), 3)))
                reachable.add(v)

    return g, layers


def _prune_graph_by_reduced_costs(
    g: nx.DiGraph, dg: DiGraph, keep_mask: np.ndarray
) -> nx.DiGraph:
    g_red = nx.DiGraph()
    g_red.add_nodes_from(g.nodes)
    assert dg.source_edge_ids is not None
    for arc_idx, keep in enumerate(keep_mask):
        if keep:
            u, v = dg.source_edge_ids[arc_idx]
            g_red.add_edge(u, v, weight=g.edges[u, v]["weight"])
    return g_red


def _verify_arborescence(
    g: nx.DiGraph,
    sol: Any,
    *,
    prizes: dict[int, float] | None,
    terminals: list[int] | None,
    root: int | None,
) -> None:
    sub = nx.DiGraph()
    sub.add_nodes_from(sol.nodes)
    for u, v, cost in sol.edges:
        assert g.has_edge(u, v), f"Selected arc ({u}, {v}) not in graph"
        assert abs(g.edges[u, v]["weight"] - cost) <= 1e-12
        sub.add_edge(u, v, weight=cost)
    if len(sub) > 1:
        assert nx.is_arborescence(sub), "SteinerX output is not a valid arborescence"
    if root is not None:
        assert sol.root == root and root in sub
    if terminals is not None:
        assert set(terminals).issubset(set(sol.nodes))
    edge_cost = sum(c for _, _, c in sol.edges)
    omitted = (
        sum(p for v, p in prizes.items() if v not in set(sol.nodes))
        if prizes is not None
        else 0.0
    )
    assert abs((edge_cost + omitted) - sol.objective) <= 1e-6


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gaps = [r["gap_pct"] for r in rows]
    sx_ms = [r["sx_ms"] for r in rows]
    mip_ms = [r["mip_ms"] for r in rows]
    speedups = [r["mip_ms"] / max(1e-9, r["sx_ms"]) for r in rows]
    exact_hits = sum(1 for r in rows if r["gap_pct"] <= 1e-4)
    summary: dict[str, Any] = {
        "count": len(rows),
        "exact_hits": exact_hits,
        "median_edges": int(statistics.median(r["edges"] for r in rows)),
        "median_gap_pct": statistics.median(gaps),
        "max_gap_pct": max(gaps),
        "median_sx_ms": statistics.median(sx_ms),
        "median_mip_ms": statistics.median(mip_ms),
        "median_speedup": statistics.median(speedups),
    }
    if "pruned_pct" in rows[0]:
        pruned = [r["pruned_pct"] for r in rows]
        red_ms = [r["red_mip_ms"] for r in rows]
        red_speedups = [r["mip_ms"] / max(1e-9, r["red_mip_ms"]) for r in rows]
        summary["median_pruned_pct"] = statistics.median(pruned)
        summary["median_red_mip_ms"] = statistics.median(red_ms)
        summary["median_red_speedup"] = statistics.median(red_speedups)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[60, 90, 120],
        help="Vertex counts to sweep (default: 60 90 120)",
    )
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=["cyclic", "layered_dag"],
        default=["cyclic", "layered_dag"],
        help="Graph topologies to benchmark",
    )
    parser.add_argument("--trials", type=int, default=5, help="Trials per (topology, n)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument(
        "--skip-unrooted",
        action="store_true",
        help="Skip unrooted HiGHS MIP runs",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary at end")
    args = parser.parse_args()

    steinerpy = _import_steinerpy()
    logging.getLogger().setLevel(logging.WARNING)
    rng = np.random.default_rng(args.seed)

    print(
        f"SteinerX vs steinerpy {getattr(steinerpy, '__version__', '')} (HiGHS exact MIP) "
        f"| sizes={args.sizes} | topologies={args.topologies} | trials={args.trials}\n"
    )

    all_summaries: list[dict[str, Any]] = []

    for topo in args.topologies:
        for n in args.sizes:
            by_mode: dict[str, list[dict[str, Any]]] = {
                "DST(rooted)": [],
                "DPCST(rooted)": [],
            }
            if not args.skip_unrooted:
                by_mode["DPCST(unrooted)"] = []

            for trial in range(args.trials):
                if topo == "cyclic":
                    g = _make_cyclic_digraph(rng, n, avg_deg=6.0)
                    terminal_pool = list(range(1, n))
                    prize_pool = list(range(1, n))
                else:
                    g, layers = _make_layered_signaling_dag(rng, n)
                    # Terminals & prizes concentrated in downstream layers (layers 3-4)
                    terminal_pool = layers[3] + layers[4]
                    prize_pool = layers[2] + layers[3] + layers[4]

                dg = DiGraph.from_networkx(g)
                solver = DiSolver(dg)
                root = 0
                num_edges = g.number_of_edges()

                # 1. Rooted Mandatory-Terminal Steiner Arborescence (k = 10)
                k = min(10, len(terminal_pool))
                terminals = sorted(
                    int(x) for x in rng.choice(terminal_pool, size=k, replace=False)
                )

                t0 = time.perf_counter()
                sx_st = solver.steiner_arborescence(terminals=terminals, root=root)
                sx_ms = (time.perf_counter() - t0) * 1e3
                _verify_arborescence(
                    g, sx_st, prizes=None, terminals=terminals, root=root
                )

                prob_st = DirectedProblem(
                    dg, prizes=None, required_terminals=terminals, root=root
                )
                dual_st = dual_ascent(prob_st)
                gap_ub = dual_st.gap_upper_bound(sx_st.objective)

                t0 = time.perf_counter()
                sp_st = steinerpy.DirectedSteinerProblem(
                    g, root=root, terminals=terminals
                ).get_solution(threads=1)
                mip_ms = (time.perf_counter() - t0) * 1e3

                g_red = _prune_graph_by_reduced_costs(
                    g, dg, dual_st.reduced_costs <= gap_ub
                )
                pruned_pct = 100.0 * (1.0 - g_red.number_of_edges() / max(1, num_edges))
                t0 = time.perf_counter()
                sp_red = steinerpy.DirectedSteinerProblem(
                    g_red, root=root, terminals=terminals
                ).get_solution(threads=1)
                red_ms = (time.perf_counter() - t0) * 1e3

                assert sp_st.gap <= 1e-10, f"DST MIP not proven optimal: gap={sp_st.gap}"
                assert sp_red.gap <= 1e-10, f"DST reduced MIP not proven optimal: gap={sp_red.gap}"
                assert sx_st.dual_bound is not None
                assert sx_st.dual_bound <= sp_st.objective + 1e-6
                assert sx_st.objective >= sp_st.objective - 1e-6
                assert abs(sp_red.objective - sp_st.objective) <= 1e-5, (
                    f"[{topo} n={n} t={trial} DST] Reduced-cost filter changed OPT: "
                    f"{sp_red.objective} vs {sp_st.objective}"
                )
                gap_pct = (
                    100.0
                    * max(0.0, sx_st.objective - sp_st.objective)
                    / max(1e-9, sp_st.objective)
                )
                by_mode["DST(rooted)"].append(
                    {
                        "edges": num_edges,
                        "gap_pct": gap_pct,
                        "sx_ms": sx_ms,
                        "mip_ms": mip_ms,
                        "pruned_pct": pruned_pct,
                        "red_mip_ms": red_ms,
                    }
                )

                # 2. Rooted Prize-Collecting Arborescence
                n_prized = min(len(prize_pool), max(10, n // 4))
                prized_nodes = rng.choice(prize_pool, size=n_prized, replace=False)
                prizes = {
                    int(v): float(np.round(rng.uniform(1.0, 5.5), 3))
                    for v in prized_nodes
                }

                t0 = time.perf_counter()
                sx_pc = solver.prize_collecting_arborescence(prizes=prizes, root=root)
                sx_ms = (time.perf_counter() - t0) * 1e3
                _verify_arborescence(
                    g, sx_pc, prizes=prizes, terminals=None, root=root
                )

                prob_pc = DirectedProblem(dg, prizes=prizes, root=root)
                dual_pc = dual_ascent(prob_pc)
                gap_ub_pc = dual_pc.gap_upper_bound(sx_pc.objective)

                t0 = time.perf_counter()
                sp_pc = steinerpy.DirectedPrizeCollectingProblem(
                    g, node_prizes=prizes, root=root
                ).get_solution(threads=1)
                mip_ms = (time.perf_counter() - t0) * 1e3

                g_red_pc = _prune_graph_by_reduced_costs(
                    g, dg, dual_pc.reduced_costs <= gap_ub_pc
                )
                pruned_pct_pc = 100.0 * (
                    1.0 - g_red_pc.number_of_edges() / max(1, num_edges)
                )
                t0 = time.perf_counter()
                sp_red_pc = steinerpy.DirectedPrizeCollectingProblem(
                    g_red_pc, node_prizes=prizes, root=root
                ).get_solution(threads=1)
                red_ms = (time.perf_counter() - t0) * 1e3

                assert sp_pc.gap <= 1e-10, f"DPCST MIP not proven optimal: gap={sp_pc.gap}"
                assert sp_red_pc.gap <= 1e-10, f"DPCST reduced MIP not proven optimal: gap={sp_red_pc.gap}"
                assert sx_pc.dual_bound is not None
                assert sx_pc.dual_bound <= sp_pc.objective + 1e-6
                assert sx_pc.objective >= sp_pc.objective - 1e-6
                assert abs(sp_red_pc.objective - sp_pc.objective) <= 1e-5, (
                    f"[{topo} n={n} t={trial} DPCST] Reduced-cost filter changed OPT: "
                    f"{sp_red_pc.objective} vs {sp_pc.objective}"
                )
                gap_pct_pc = (
                    100.0
                    * max(0.0, sx_pc.objective - sp_pc.objective)
                    / max(1e-9, sp_pc.objective)
                )
                by_mode["DPCST(rooted)"].append(
                    {
                        "edges": num_edges,
                        "gap_pct": gap_pct_pc,
                        "sx_ms": sx_ms,
                        "mip_ms": mip_ms,
                        "pruned_pct": pruned_pct_pc,
                        "red_mip_ms": red_ms,
                    }
                )

                # 3. Unrooted Single-Tree Prize-Collecting Arborescence
                if not args.skip_unrooted:
                    t0 = time.perf_counter()
                    sx_unr = solver.prize_collecting_arborescence(
                        prizes=prizes, root=None
                    )
                    sx_ms = (time.perf_counter() - t0) * 1e3
                    _verify_arborescence(
                        g, sx_unr, prizes=prizes, terminals=None, root=None
                    )

                    t0 = time.perf_counter()
                    sp_unr = steinerpy.DirectedPrizeCollectingProblem(
                        g, node_prizes=prizes, root=None
                    ).get_solution(threads=1)
                    mip_ms = (time.perf_counter() - t0) * 1e3

                    if sx_unr.objective < sp_unr.objective - 1e-5:
                        print(
                            f"  [note] {topo} n={n} t={trial} unrooted: valid SteinerX "
                            f"arborescence ({sx_unr.objective:.3f}) beat steinerpy "
                            f"({sp_unr.objective:.3f}, gap={sp_unr.gap:.4f})",
                            file=sys.stderr,
                        )
                    gap_pct_unr = (
                        100.0
                        * max(0.0, sx_unr.objective - sp_unr.objective)
                        / max(1e-9, sp_unr.objective)
                    )
                    by_mode["DPCST(unrooted)"].append(
                        {
                            "edges": num_edges,
                            "gap_pct": gap_pct_unr,
                            "sx_ms": sx_ms,
                            "mip_ms": mip_ms,
                        }
                    )

            for mode, rows in by_mode.items():
                s = _summarize_group(rows)
                s["topology"] = topo
                s["n"] = n
                s["mode"] = mode
                all_summaries.append(s)

    header = (
        f"{'Topology':<12} {'n':>4} {'m':>5} {'Mode':<16} {'Exact':>6} "
        f"{'MedGap':>7} {'MaxGap':>7} {'SX ms':>7} {'MIP ms':>8} "
        f"{'Speedup':>8} {'Pruned':>7} {'RedMIP':>8} {'MIPGain':>8}"
    )
    print(header)
    print("-" * len(header))
    for s in all_summaries:
        exact_str = f"{s['exact_hits']}/{s['count']}"
        if "median_pruned_pct" in s:
            pruned_str = f"{s['median_pruned_pct']:>6.1f}%"
            red_str = f"{s['median_red_mip_ms']:>8.2f}"
            gain_str = f"{s['median_red_speedup']:>7.2f}x"
        else:
            pruned_str = "      -"
            red_str = "       -"
            gain_str = "       -"
        print(
            f"{s['topology']:<12} {s['n']:>4} {s['median_edges']:>5} {s['mode']:<16} "
            f"{exact_str:>6} {s['median_gap_pct']:>6.2f}% {s['max_gap_pct']:>6.2f}% "
            f"{s['median_sx_ms']:>7.3f} {s['median_mip_ms']:>8.2f} "
            f"{s['median_speedup']:>7.0f}x {pruned_str} {red_str} {gain_str}"
        )

    if args.json:
        print("\n" + json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
