"""Comprehensive directed Steiner arborescence benchmark suite on biological PKNs
and adversarial directed graph families.

Suites (selectable via ``--suites``):
  - ``vs_steinerpy_exact``: SteinerX ``DiSolver`` vs ``steinerpy`` HiGHS exact
    MIP (``exact=True, threads=1``) + certified reduced-cost MIP arc pruning
    across biological and adversarial topologies (continuous & tiered weights).
  - ``vs_steinerpy_heur``: SteinerX Rust dual ascent vs ``steinerpy`` Python
    dual-ascent heuristic (``exact=False``) on medium-to-large graphs (n=300..2k).
  - ``scalability``: Biological PKN scaling from 1k to 25k nodes (~150k+ arcs),
    measuring ``DiGraph`` build time, warm ``DiSolver`` latency (rooted out/in,
    candidate-root, unrooted), dual gap %, and certified arc pruning %.
  - ``extractors``: ``reverse_sph`` vs ``edmonds`` vs ``shortest_path`` quality
    and speed across biological PKNs, grids, shared-hub traps, and tiered/zero
    weight regimes.
  - ``batch``: ``DiBatchSolver`` multi-core scaling (1/2/4/8 workers) on 64
    sparse perturbation queries over a 10k-node biological bowtie PKN.

Usage:
    # Run Rust/Python scaling, extractors & batch (no steinerpy needed):
    pixi run python benchmarks/bench_directed.py --suites scalability,extractors,batch

    # Run everything including steinerpy exact MIP & heuristic comparisons:
    pixi run -e bench-exact python benchmarks/bench_directed.py --suites all --preset quick
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Allow running directly via `python benchmarks/bench_directed.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.generators import (
    DIRECTED_TOPOLOGIES,
    DirectedBenchmarkGraph,
    _build_adj_lists,
    arrays_to_nx_digraph,
    gen_directed_graph,
    gen_directed_query,
    make_rng,
)
from steinerx import DiBatchSolver, DiGraph, DiSolver
from steinerx.experimental import DirectedProblem, dual_ascent


def _import_steinerpy() -> Any:
    try:
        import steinerpy
    except ImportError:
        print(
            "steinerpy is not installed. Run inside the optional bench-exact "
            "environment:\n  pixi install -e bench-exact\n  "
            "pixi run -e bench-exact python benchmarks/bench_directed.py --suites all",
            file=sys.stderr,
        )
        sys.exit(1)
    logging.getLogger().setLevel(logging.WARNING)
    return steinerpy


def _largest_scc_fraction(num_nodes: int, endpoints: np.ndarray) -> float:
    """Iterative Tarjan SCC size ratio for structural PKN diagnostics."""
    adj = _build_adj_lists(num_nodes, endpoints)
    index_counter = 0
    indices = [-1] * num_nodes
    lowlink = [0] * num_nodes
    on_stack = [False] * num_nodes
    tarjan_stack: list[int] = []
    max_scc = 0

    for start in range(num_nodes):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True

        while call_stack:
            u, ni = call_stack[-1]
            nbrs = adj[u]
            if ni < len(nbrs):
                call_stack[-1] = (u, ni + 1)
                w = nbrs[ni]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[u]:
                        lowlink[u] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == indices[u]:
                    size = 0
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        size += 1
                        if w == u:
                            break
                    if size > max_scc:
                        max_scc = size

    return max_scc / max(1, num_nodes)


def _bidirectional_arc_fraction(num_nodes: int, endpoints: np.ndarray) -> float:
    if len(endpoints) == 0:
        return 0.0
    u = endpoints[:, 0].astype(np.int64)
    v = endpoints[:, 1].astype(np.int64)
    fwd = set((u * num_nodes + v).tolist())
    rev = (v * num_nodes + u).tolist()
    bi = sum(1 for k in rev if k in fwd)
    return bi / len(endpoints)


def print_structural_profiles(seed: int) -> list[dict[str, Any]]:
    """Print structural diagnostics of generated biological & adversarial graphs."""
    print("=== Structural Profile of Directed Benchmark Families (n ~ 2,000) ===")
    header = (
        f"{'Topology':<24} {'n':>5} {'m':>6} {'AvgOut':>7} {'MaxOut':>7} "
        f"{'MaxIn':>6} {'Bidir%':>7} {'MaxSCC%':>8}"
    )
    print(header)
    print("-" * len(header))
    rows: list[dict[str, Any]] = []
    rng = make_rng(seed + 9001)
    for topo in DIRECTED_TOPOLOGIES:
        bg = gen_directed_graph(topo, 2000, rng)
        out_deg = Counter(bg.endpoints[:, 0].tolist())
        in_deg = Counter(bg.endpoints[:, 1].tolist())
        avg_out = len(bg.endpoints) / bg.num_nodes
        max_out = max(out_deg.values(), default=0)
        max_in = max(in_deg.values(), default=0)
        bidir_pct = 100.0 * _bidirectional_arc_fraction(bg.num_nodes, bg.endpoints)
        scc_pct = 100.0 * _largest_scc_fraction(bg.num_nodes, bg.endpoints)
        print(
            f"{topo:<24} {bg.num_nodes:>5} {len(bg.endpoints):>6} {avg_out:>7.2f} "
            f"{max_out:>7} {max_in:>6} {bidir_pct:>6.1f}% {scc_pct:>7.1f}%"
        )
        rows.append(
            {
                "topology": topo,
                "n": bg.num_nodes,
                "m": len(bg.endpoints),
                "avg_out": round(avg_out, 2),
                "max_out": max_out,
                "max_in": max_in,
                "bidir_pct": round(bidir_pct, 1),
                "max_scc_pct": round(scc_pct, 1),
            }
        )
    print()
    return rows


def _prune_nx_digraph(
    bg: DirectedBenchmarkGraph, keep_mask: np.ndarray
) -> Any:
    kept_ep = bg.endpoints[keep_mask]
    kept_c = bg.costs[keep_mask]
    return arrays_to_nx_digraph(bg.num_nodes, kept_ep, kept_c)


def suite_vs_steinerpy_exact(preset: str, seed: int) -> list[dict[str, Any]]:
    steinerpy = _import_steinerpy()
    rng = make_rng(seed + 100)
    n = 90 if preset == "quick" else 120
    trials = 3 if preset == "quick" else 5

    configs = [
        ("bio_bowtie_pkn", "continuous"),
        ("bio_bowtie_pkn", "tiered"),
        ("bio_signaling_modules", "continuous"),
        ("bio_hybrid_ppi_grn", "continuous"),
        ("directed_grid", "continuous"),
        ("shared_hub_trap", "continuous"),
    ]

    print(
        f"=== Suite 1: SteinerX DiSolver vs steinerpy {getattr(steinerpy, '__version__', '')} "
        f"Exact HiGHS MIP (n={n}, trials={trials}, single-threaded) ==="
    )
    header = (
        f"{'Topology (weights)':<31} {'n':>4} {'Mode':<6} {'Exact':>5} {'MedGap':>7} "
        f"{'MaxGap':>7} {'SX ms':>7} {'MIP ms':>8} {'Speedup':>8} "
        f"{'Cone%':>6} {'RC%':>6} {'TotPr%':>7} {'RedMIP':>8} {'E2EGain':>8}"
    )
    print(header)
    print("-" * len(header))

    summaries: list[dict[str, Any]] = []
    gaps_by_mode: dict[str, list[float]] = {"DPCST": [], "DST": []}
    for topo, regime in configs:
        for mode in ("DPCST", "DST"):
            rows: list[dict[str, float]] = []
            for trial in range(trials):
                bg = gen_directed_graph(topo, n, rng, weight_regime=regime)
                q = gen_directed_query(bg, rng, num_prizes=max(18, n // 4), num_terminals=10)
                dg = DiGraph.from_arrays(bg.endpoints, edge_costs=bg.costs, num_nodes=bg.num_nodes)
                solver = DiSolver(dg)
                g_nx = arrays_to_nx_digraph(bg.num_nodes, bg.endpoints, bg.costs)
                root = q["root"]

                if mode == "DPCST":
                    prizes = q["prizes"]
                    t0 = time.perf_counter()
                    sx = solver.prize_collecting_arborescence(prizes=prizes, root=root)
                    sx_ms = (time.perf_counter() - t0) * 1e3

                    t0 = time.perf_counter()
                    prob = DirectedProblem(dg, prizes=prizes, root=root)
                    dual = dual_ascent(prob)
                    gap_ub = dual.gap_upper_bound(sx.objective)
                    keep = dual.reduced_costs <= gap_ub
                    g_red = _prune_nx_digraph(bg, keep)
                    filter_build_ms = (time.perf_counter() - t0) * 1e3

                    t0 = time.perf_counter()
                    sp = steinerpy.DirectedPrizeCollectingProblem(
                        g_nx, node_prizes=prizes, root=root
                    ).get_solution(threads=1)
                    mip_ms = (time.perf_counter() - t0) * 1e3

                    t0 = time.perf_counter()
                    sp_red = steinerpy.DirectedPrizeCollectingProblem(
                        g_red, node_prizes=prizes, root=root
                    ).get_solution(threads=1)
                    red_ms = (time.perf_counter() - t0) * 1e3
                else:
                    terms = q["terminals"]
                    t0 = time.perf_counter()
                    sx = solver.steiner_arborescence(terminals=terms, root=root)
                    sx_ms = (time.perf_counter() - t0) * 1e3

                    t0 = time.perf_counter()
                    prob = DirectedProblem(dg, prizes=None, required_terminals=terms, root=root)
                    dual = dual_ascent(prob)
                    gap_ub = dual.gap_upper_bound(sx.objective)
                    keep = dual.reduced_costs <= gap_ub
                    g_red = _prune_nx_digraph(bg, keep)
                    filter_build_ms = (time.perf_counter() - t0) * 1e3

                    t0 = time.perf_counter()
                    sp = steinerpy.DirectedSteinerProblem(
                        g_nx, root=root, terminals=terms
                    ).get_solution(threads=1)
                    mip_ms = (time.perf_counter() - t0) * 1e3

                    t0 = time.perf_counter()
                    sp_red = steinerpy.DirectedSteinerProblem(
                        g_red, root=root, terminals=terms
                    ).get_solution(threads=1)
                    red_ms = (time.perf_counter() - t0) * 1e3

                assert sp.gap <= 1e-10, (
                    f"[{topo}/{regime} {mode} t={trial}] steinerpy original MIP not proven optimal: gap={sp.gap}"
                )
                assert sp_red.gap <= 1e-10, (
                    f"[{topo}/{regime} {mode} t={trial}] steinerpy reduced MIP not proven optimal: gap={sp_red.gap}"
                )
                assert sx.dual_bound is not None
                assert sx.dual_bound <= sp.objective + 1e-5
                assert sx.objective >= sp.objective - 1e-5
                assert abs(sp_red.objective - sp.objective) <= 1e-4, (
                    f"[{topo}/{regime} {mode} t={trial}] Reduced-cost pruning changed OPT: "
                    f"{sp_red.objective} vs {sp.objective}"
                )
                total_arcs = max(1, len(bg.costs))
                in_cone = int(np.isfinite(dual.reduced_costs).sum())
                kept_arcs = int(keep.sum())
                cone_pruned_pct = 100.0 * (1.0 - in_cone / total_arcs)
                rc_pruned_pct = (
                    100.0 * (1.0 - kept_arcs / in_cone) if in_cone > 0 else 0.0
                )
                pruned_pct = 100.0 * (1.0 - kept_arcs / total_arcs)
                e2e_red_ms = sx_ms + filter_build_ms + red_ms
                gap_pct = (
                    100.0
                    * max(0.0, sx.objective - sp.objective)
                    / max(1e-9, sp.objective)
                )
                rows.append(
                    {
                        "actual_n": float(bg.num_nodes),
                        "gap_pct": gap_pct,
                        "sx_ms": sx_ms,
                        "mip_ms": mip_ms,
                        "speedup": mip_ms / max(1e-9, sx_ms),
                        "cone_pruned_pct": cone_pruned_pct,
                        "rc_pruned_pct": rc_pruned_pct,
                        "pruned_pct": pruned_pct,
                        "red_ms": red_ms,
                        "e2e_red_ms": e2e_red_ms,
                        "mip_gain": mip_ms / max(1e-9, red_ms),
                        "e2e_gain": mip_ms / max(1e-9, e2e_red_ms),
                    }
                )

            label = f"{topo} ({regime})"
            gaps_by_mode[mode].extend(r["gap_pct"] for r in rows)
            exact_hits = sum(1 for r in rows if r["gap_pct"] <= 1e-4)
            actual_n = int(rows[0]["actual_n"])
            s = {
                "label": label,
                "topology": topo,
                "weight_regime": regime,
                "actual_n": actual_n,
                "mode": mode,
                "exact_hits": exact_hits,
                "trials": trials,
                "med_gap_pct": statistics.median(r["gap_pct"] for r in rows),
                "max_gap_pct": max(r["gap_pct"] for r in rows),
                "med_sx_ms": statistics.median(r["sx_ms"] for r in rows),
                "med_mip_ms": statistics.median(r["mip_ms"] for r in rows),
                "med_speedup": statistics.median(r["speedup"] for r in rows),
                "med_cone_pruned_pct": statistics.median(r["cone_pruned_pct"] for r in rows),
                "med_rc_pruned_pct": statistics.median(r["rc_pruned_pct"] for r in rows),
                "med_pruned_pct": statistics.median(r["pruned_pct"] for r in rows),
                "med_red_ms": statistics.median(r["red_ms"] for r in rows),
                "med_e2e_red_ms": statistics.median(r["e2e_red_ms"] for r in rows),
                "med_mip_gain": statistics.median(r["mip_gain"] for r in rows),
                "med_e2e_gain": statistics.median(r["e2e_gain"] for r in rows),
            }
            summaries.append(s)
            print(
                f"{label:<31} {actual_n:>4} {mode:<6} {exact_hits:>2}/{trials:<2} "
                f"{s['med_gap_pct']:>6.2f}% {s['max_gap_pct']:>6.2f}% "
                f"{s['med_sx_ms']:>7.3f} {s['med_mip_ms']:>8.2f} "
                f"{s['med_speedup']:>7.0f}x {s['med_cone_pruned_pct']:>5.1f}% "
                f"{s['med_rc_pruned_pct']:>5.1f}% {s['med_pruned_pct']:>6.1f}% "
                f"{s['med_red_ms']:>8.2f} {s['med_e2e_gain']:>7.2f}x"
            )
    # Pool per-instance gaps before rounding, including across graph families.
    pooled = gaps_by_mode["DPCST"] + gaps_by_mode["DST"]
    for mode, gaps in [*gaps_by_mode.items(), ("All", pooled)]:
        hits = sum(gap <= 1e-4 for gap in gaps)
        print(
            f"{mode}: {hits}/{len(gaps)} matched, "
            f"median gap {statistics.median(gaps):.2f}%, worst gap {max(gaps):.2f}%"
        )
    print()
    return summaries


def suite_vs_steinerpy_heur(preset: str, seed: int) -> list[dict[str, Any]]:
    steinerpy = _import_steinerpy()
    rng = make_rng(seed + 200)
    sizes = [300, 1000] if preset == "quick" else [300, 1000, 2000]
    trials = 3 if preset == "quick" else 4
    topos = ["bio_bowtie_pkn", "bio_signaling_modules", "bio_hybrid_ppi_grn", "directed_grid", "shared_hub_trap"]

    print(
        f"=== Suite 2: SteinerX Rust Dual Ascent vs steinerpy Python Heuristic (exact=False, trials={trials}) ==="
    )
    header = (
        f"{'Topology':<23} {'n':>5} {'m':>6} {'Mode':<6} {'SX ms':>7} "
        f"{'SP ms':>9} {'Speedup':>8} {'SX/SP Obj':>10} {'SX GapLB':>9}"
    )
    print(header)
    print("-" * len(header))

    summaries: list[dict[str, Any]] = []
    for topo in topos:
        for n in sizes:
            for mode in ("DPCST", "DST"):
                rows: list[dict[str, float]] = []
                for _ in range(trials):
                    bg = gen_directed_graph(topo, n, rng, weight_regime="continuous")
                    q = gen_directed_query(
                        bg, rng, num_prizes=min(60, max(25, n // 15)), num_terminals=15
                    )
                    dg = DiGraph.from_arrays(bg.endpoints, edge_costs=bg.costs, num_nodes=bg.num_nodes)
                    solver = DiSolver(dg)
                    g_nx = arrays_to_nx_digraph(bg.num_nodes, bg.endpoints, bg.costs)
                    root = q["root"]

                    if mode == "DPCST":
                        t0 = time.perf_counter()
                        sx = solver.prize_collecting_arborescence(prizes=q["prizes"], root=root)
                        sx_ms = (time.perf_counter() - t0) * 1e3

                        t0 = time.perf_counter()
                        sp = steinerpy.DirectedPrizeCollectingProblem(
                            g_nx, node_prizes=q["prizes"], root=root
                        ).get_solution(exact=False)
                        sp_ms = (time.perf_counter() - t0) * 1e3
                    else:
                        t0 = time.perf_counter()
                        sx = solver.steiner_arborescence(terminals=q["terminals"], root=root)
                        sx_ms = (time.perf_counter() - t0) * 1e3

                        t0 = time.perf_counter()
                        sp = steinerpy.DirectedSteinerProblem(
                            g_nx, root=root, terminals=q["terminals"]
                        ).get_solution(exact=False)
                        sp_ms = (time.perf_counter() - t0) * 1e3

                    assert sx.dual_bound is not None
                    lb_gap_pct = (
                        100.0
                        * max(0.0, sx.objective - sx.dual_bound)
                        / max(1e-9, sx.objective)
                    )
                    rows.append(
                        {
                            "actual_n": float(bg.num_nodes),
                            "m": float(len(bg.costs)),
                            "sx_ms": sx_ms,
                            "sp_ms": sp_ms,
                            "speedup": sp_ms / max(1e-9, sx_ms),
                            "obj_ratio": sx.objective / max(1e-9, sp.objective),
                            "lb_gap_pct": lb_gap_pct,
                        }
                    )

                actual_n = int(rows[0]["actual_n"])
                s = {
                    "topology": topo,
                    "n": actual_n,
                    "med_m": int(statistics.median(r["m"] for r in rows)),
                    "mode": mode,
                    "med_sx_ms": statistics.median(r["sx_ms"] for r in rows),
                    "med_sp_ms": statistics.median(r["sp_ms"] for r in rows),
                    "med_speedup": statistics.median(r["speedup"] for r in rows),
                    "med_obj_ratio": statistics.median(r["obj_ratio"] for r in rows),
                    "med_lb_gap_pct": statistics.median(r["lb_gap_pct"] for r in rows),
                }
                summaries.append(s)
                print(
                    f"{topo:<23} {actual_n:>5} {s['med_m']:>6} {mode:<6} "
                    f"{s['med_sx_ms']:>7.3f} {s['med_sp_ms']:>9.2f} "
                    f"{s['med_speedup']:>7.0f}x {s['med_obj_ratio']:>10.4f} "
                    f"{s['med_lb_gap_pct']:>8.2f}%"
                )
    print()
    return summaries


def suite_scalability(preset: str, seed: int) -> list[dict[str, Any]]:
    rng = make_rng(seed + 300)
    n_queries = 5 if preset == "quick" else 9
    topo_sizes: list[tuple[str, list[int]]] = (
        [
            ("bio_bowtie_pkn", [1_000, 5_000, 15_000]),
            ("bio_signaling_modules", [1_000, 5_000, 15_000]),
            ("bio_hybrid_ppi_grn", [1_000, 5_000]),
        ]
        if preset == "quick"
        else [
            ("bio_bowtie_pkn", [1_000, 5_000, 15_000, 25_000]),
            ("bio_signaling_modules", [1_000, 5_000, 15_000, 25_000]),
            ("bio_hybrid_ppi_grn", [1_000, 5_000, 15_000]),
        ]
    )

    print(
        f"=== Suite 3: Biological PKN Scalability (DiGraph prep & warm DiSolver, {n_queries} queries) ==="
    )
    header = (
        f"{'Topology':<23} {'n':>6} {'m':>7} {'Prep ms':>8} "
        f"{'DPCST med/max':>15} {'DST ms':>8} {'In-Arb':>8} "
        f"{'Cand8 ms':>9} {'Any16 ms':>9} {'GapLB':>7} {'Cone%':>6} {'RC%':>6}"
    )
    print(header)
    print("-" * len(header))

    summaries: list[dict[str, Any]] = []
    for topo, sizes in topo_sizes:
        for n in sizes:
            bg = gen_directed_graph(topo, n, rng, weight_regime="continuous")
            adj_out = _build_adj_lists(bg.num_nodes, bg.endpoints)
            adj_in = _build_adj_lists(bg.num_nodes, bg.endpoints, reverse=True)

            t0 = time.perf_counter()
            dg = DiGraph.from_arrays(bg.endpoints, edge_costs=bg.costs, num_nodes=bg.num_nodes)
            solver = DiSolver(dg, top_k_roots=16)
            # Warm lazy CSR (out + in) once as part of setup.
            _ = solver.multi_source_distances(sources=[0], targets=[0], orientation="out")
            _ = solver.multi_source_distances(sources=[0], targets=[0], orientation="in")
            prep_ms = (time.perf_counter() - t0) * 1e3

            queries = [
                gen_directed_query(bg, rng, num_prizes=50, num_terminals=20, num_candidate_roots=8, adj_out=adj_out)
                for _ in range(n_queries)
            ]

            # Build orientation="in" upstream-driver convergence queries (fan-in to TF sink).
            in_queries: list[tuple[int, dict[int, float]]] = []
            for _ in range(n_queries):
                sink = int(rng.choice(bg.sink_pool))
                anc = [v for v in _build_adj_lists_reach(adj_in, sink) if v != sink]
                if len(anc) < 5:
                    anc = [v for v in range(bg.num_nodes) if v != sink]
                k_up = min(len(anc), 30)
                chosen = rng.choice(anc, size=k_up, replace=False)
                p_in = {int(v): round(float(np.clip(rng.lognormal(1.2, 0.6), 0.5, 20.0)), 3) for v in chosen}
                in_queries.append((sink, p_in))

            # Warmup 1 call before timing.
            _ = solver.prize_collecting_arborescence(prizes=queries[0]["prizes"], root=queries[0]["root"])

            dpcst_times, dst_times, in_times, cand_times, any_times = [], [], [], [], []
            gap_lbs, cone_pruned_pcts, rc_pruned_pcts = [], [], []

            for qi, (q, (sink, p_in)) in enumerate(zip(queries, in_queries)):
                t0 = time.perf_counter()
                sol_pc = solver.prize_collecting_arborescence(prizes=q["prizes"], root=q["root"])
                dpcst_times.append((time.perf_counter() - t0) * 1e3)
                assert sol_pc.dual_bound is not None
                gap_lbs.append(
                    100.0 * max(0.0, sol_pc.objective - sol_pc.dual_bound) / max(1e-9, sol_pc.objective)
                )

                t0 = time.perf_counter()
                _ = solver.steiner_arborescence(terminals=q["terminals"], root=q["root"])
                dst_times.append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                _ = solver.prize_collecting_arborescence(prizes=p_in, root=sink, orientation="in")
                in_times.append((time.perf_counter() - t0) * 1e3)

                if qi < 3:
                    t0 = time.perf_counter()
                    _ = solver.prize_collecting_arborescence(
                        prizes=q["prizes"], candidate_roots=q["candidate_roots"]
                    )
                    cand_times.append((time.perf_counter() - t0) * 1e3)

                if qi < 3:
                    t0 = time.perf_counter()
                    _ = solver.prize_collecting_arborescence(prizes=q["prizes"], root=None)
                    any_times.append((time.perf_counter() - t0) * 1e3)

            # Measure structural (cone) vs reduced-cost pruning rates on first 3 queries.
            total_arcs = max(1, len(bg.costs))
            for q in queries[:3]:
                sol_pc = solver.prize_collecting_arborescence(prizes=q["prizes"], root=q["root"])
                dual = dual_ascent(DirectedProblem(dg, prizes=q["prizes"], root=q["root"]))
                in_cone = int(np.isfinite(dual.reduced_costs).sum())
                kept = int((dual.reduced_costs <= dual.gap_upper_bound(sol_pc.objective)).sum())
                cone_pruned_pcts.append(100.0 * (1.0 - in_cone / total_arcs))
                rc_pruned_pcts.append(100.0 * (1.0 - kept / in_cone) if in_cone > 0 else 0.0)

            med_dpcst = statistics.median(dpcst_times)
            p90_dpcst = float(np.percentile(dpcst_times, 90))
            max_dpcst = max(dpcst_times)
            s = {
                "topology": topo,
                "n": bg.num_nodes,
                "m": len(bg.costs),
                "prep_ms": prep_ms,
                "med_dpcst_ms": med_dpcst,
                "p90_dpcst_ms": p90_dpcst,
                "max_dpcst_ms": max_dpcst,
                "dpcst_samples_ms": [round(x, 3) for x in dpcst_times],
                "med_dst_ms": statistics.median(dst_times),
                "med_in_ms": statistics.median(in_times),
                "med_cand8_ms": statistics.median(cand_times),
                "med_any16_ms": statistics.median(any_times),
                "med_gap_lb_pct": statistics.median(gap_lbs),
                "med_cone_pruned_pct": statistics.median(cone_pruned_pcts),
                "med_rc_pruned_pct": statistics.median(rc_pruned_pcts),
            }
            summaries.append(s)
            dpcst_str = f"{med_dpcst:.2f}/{max_dpcst:.1f}"
            print(
                f"{topo:<23} {s['n']:>6} {s['m']:>7} {s['prep_ms']:>8.2f} "
                f"{dpcst_str:>15} {s['med_dst_ms']:>8.3f} "
                f"{s['med_in_ms']:>8.3f} {s['med_cand8_ms']:>9.2f} "
                f"{s['med_any16_ms']:>9.2f} {s['med_gap_lb_pct']:>6.2f}% "
                f"{s['med_cone_pruned_pct']:>5.1f}% {s['med_rc_pruned_pct']:>5.1f}%"
            )
    print()
    return summaries


def _build_adj_lists_reach(adj: list[list[int]], start: int) -> list[int]:
    from benchmarks.generators import _bfs_reachable

    return _bfs_reachable(adj, start)


def suite_extractors(preset: str, seed: int) -> list[dict[str, Any]]:
    rng = make_rng(seed + 400)
    n = 1000 if preset == "quick" else 2000
    trials = 4 if preset == "quick" else 6

    configs = [
        ("bio_bowtie_pkn", "continuous"),
        ("bio_bowtie_pkn", "tiered"),
        ("bio_bowtie_pkn", "zero_mixed"),
        ("bio_signaling_modules", "continuous"),
        ("bio_hybrid_ppi_grn", "continuous"),
        ("directed_grid", "continuous"),
        ("directed_grid", "tiered"),
        ("shared_hub_trap", "continuous"),
    ]

    print(
        f"=== Suite 4: Extractor Quality & Speed (reverse_sph vs edmonds vs best vs shortest_path, n={n}, trials={trials}) ==="
    )
    header = (
        f"{'Topology (weights)':<31} {'RevSPH ms':>10} {'Edm ms':>8} {'Best ms':>8} "
        f"{'Edm/Rev':>8} {'Best/Rev':>9} {'SP/Rev':>8} {'BestGapLB':>10}"
    )
    print(header)
    print("-" * len(header))

    summaries: list[dict[str, Any]] = []
    for topo, regime in configs:
        rev_ms_l, edm_ms_l, best_ms_l, sp_ms_l = [], [], [], []
        edm_ratio_l, best_ratio_l, sp_ratio_l, gap_l = [], [], [], []

        for _ in range(trials):
            bg = gen_directed_graph(topo, n, rng, weight_regime=regime)
            q = gen_directed_query(bg, rng, num_prizes=50, num_terminals=25)
            dg = DiGraph.from_arrays(bg.endpoints, edge_costs=bg.costs, num_nodes=bg.num_nodes)
            s_rev = DiSolver(dg, extractor="reverse_sph")
            s_edm = DiSolver(dg, extractor="edmonds")
            s_best = DiSolver(dg, extractor="best")
            s_sp = DiSolver(dg, extractor="shortest_path")

            # Use DST on shared_hub_trap to spotlight shared-hub extraction directly; DPCST elsewhere.
            if topo == "shared_hub_trap":
                t0 = time.perf_counter()
                r_rev = s_rev.steiner_arborescence(terminals=q["terminals"], root=q["root"])
                rev_ms_l.append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                r_edm = s_edm.steiner_arborescence(terminals=q["terminals"], root=q["root"])
                edm_ms_l.append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                r_best = s_best.steiner_arborescence(terminals=q["terminals"], root=q["root"])
                best_ms_l.append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                r_sp = s_sp.steiner_arborescence(terminals=q["terminals"], root=q["root"])
                sp_ms_l.append((time.perf_counter() - t0) * 1e3)
            else:
                t0 = time.perf_counter()
                r_rev = s_rev.prize_collecting_arborescence(prizes=q["prizes"], root=q["root"])
                rev_ms_l.append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                r_edm = s_edm.prize_collecting_arborescence(prizes=q["prizes"], root=q["root"])
                edm_ms_l.append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                r_best = s_best.prize_collecting_arborescence(prizes=q["prizes"], root=q["root"])
                best_ms_l.append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                r_sp = s_sp.prize_collecting_arborescence(prizes=q["prizes"], root=q["root"])
                sp_ms_l.append((time.perf_counter() - t0) * 1e3)

            assert r_best.dual_bound is not None
            assert r_best.objective <= min(r_rev.objective, r_edm.objective) + 1e-12
            edm_ratio_l.append(r_edm.objective / max(1e-9, r_rev.objective))
            best_ratio_l.append(r_best.objective / max(1e-9, r_rev.objective))
            sp_ratio_l.append(r_sp.objective / max(1e-9, r_rev.objective))
            gap_l.append(
                100.0 * max(0.0, r_best.objective - r_best.dual_bound) / max(1e-9, r_best.objective)
            )

        label = f"{topo} ({regime})"
        s = {
            "label": label,
            "med_rev_ms": statistics.median(rev_ms_l),
            "med_edm_ms": statistics.median(edm_ms_l),
            "med_best_ms": statistics.median(best_ms_l),
            "med_sp_ms": statistics.median(sp_ms_l),
            "med_edm_ratio": statistics.median(edm_ratio_l),
            "med_best_ratio": statistics.median(best_ratio_l),
            "med_sp_ratio": statistics.median(sp_ratio_l),
            "med_best_gap_lb_pct": statistics.median(gap_l),
        }
        summaries.append(s)
        print(
            f"{label:<31} {s['med_rev_ms']:>10.3f} {s['med_edm_ms']:>8.3f} "
            f"{s['med_best_ms']:>8.3f} {s['med_edm_ratio']:>8.4f} "
            f"{s['med_best_ratio']:>9.4f} {s['med_sp_ratio']:>8.4f} "
            f"{s['med_best_gap_lb_pct']:>9.2f}%"
        )
    print()
    return summaries


def suite_batch(preset: str, seed: int) -> list[dict[str, Any]]:
    rng = make_rng(seed + 500)
    n = 5_000 if preset == "quick" else 10_000
    n_rooted = 64 if preset == "quick" else 128
    n_cand = 16 if preset == "quick" else 32
    max_cpus = os.cpu_count() or 4
    worker_counts = [w for w in (1, 2, 4, 8) if w <= max_cpus]

    bg = gen_directed_graph("bio_bowtie_pkn", n, rng, weight_regime="continuous")
    adj_out = _build_adj_lists(bg.num_nodes, bg.endpoints)
    dg = DiGraph.from_arrays(bg.endpoints, edge_costs=bg.costs, num_nodes=bg.num_nodes)

    base_q = gen_directed_query(bg, rng, num_prizes=50, num_terminals=15, num_candidate_roots=8, adj_out=adj_out)
    # Generate independent sparse perturbation prize dicts sharing the biological PKN.
    queries = [
        gen_directed_query(bg, rng, num_prizes=50, num_terminals=15, num_candidate_roots=8, adj_out=adj_out)["prizes"]
        for _ in range(n_rooted)
    ]

    print(
        f"=== Suite 5: DiBatchSolver Multi-Core Scaling (bio_bowtie_pkn n={n}, m={len(bg.costs)}) ==="
    )
    header = (
        f"{'Workload':<28} {'Workers':>7} {'Wall ms':>9} {'QPS':>9} {'Speedup':>8}"
    )
    print(header)
    print("-" * len(header))

    summaries: list[dict[str, Any]] = []
    workloads = [
        (
            f"Rooted DPCST (Q={n_rooted})",
            queries[:n_rooted],
            {"root": base_q["root"], "candidate_roots": None, "return_solution": False},
        ),
        (
            f"Cand(8) DPCST (Q={n_cand})",
            queries[:n_cand],
            {"root": None, "candidate_roots": base_q["candidate_roots"], "return_solution": False},
        ),
    ]
    for wname, w_queries, kwargs in workloads:
        baseline_ms: float | None = None
        ref_objs: np.ndarray | None = None
        for workers in worker_counts:
            batch = DiBatchSolver(dg, workers=workers)
            # Warmup
            _ = batch.prize_collecting_arborescence(prizes=w_queries[:2], **kwargs)

            runs = []
            out = None
            for _ in range(3):
                t0 = time.perf_counter()
                out = batch.prize_collecting_arborescence(prizes=w_queries, **kwargs)
                runs.append((time.perf_counter() - t0) * 1e3)
            wall_ms = statistics.median(runs)
            if baseline_ms is None:
                baseline_ms = wall_ms
                ref_objs = out.objectives.copy()
            else:
                assert ref_objs is not None
                assert np.array_equal(out.objectives, ref_objs), (
                    f"Determinism mismatch at workers={workers} on {wname}"
                )
            qps = len(w_queries) / (wall_ms / 1e3)
            speedup = baseline_ms / max(1e-9, wall_ms)
            s = {
                "workload": wname,
                "workers": workers,
                "wall_ms": wall_ms,
                "qps": qps,
                "speedup": speedup,
            }
            summaries.append(s)
            print(
                f"{wname:<28} {workers:>7} {wall_ms:>9.2f} {qps:>9.1f} {speedup:>7.2f}x"
            )
    print()
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suites",
        default="all",
        help=(
            "Comma-separated suites to run: "
            "vs_steinerpy_exact,vs_steinerpy_heur,scalability,extractors,batch,all"
        ),
    )
    parser.add_argument(
        "--preset",
        choices=["quick", "full"],
        default="quick",
        help="Benchmark size/trial preset (default: quick)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base PCG64 random seed")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary at end")
    args = parser.parse_args()

    all_suites = [
        "vs_steinerpy_exact",
        "vs_steinerpy_heur",
        "scalability",
        "extractors",
        "batch",
    ]
    selected = (
        all_suites
        if args.suites.strip().lower() == "all"
        else [s.strip() for s in args.suites.split(",") if s.strip()]
    )
    for s in selected:
        if s not in all_suites:
            parser.error(f"Unknown suite {s!r}; expected one of {all_suites}")

    results: dict[str, Any] = {
        "preset": args.preset,
        "seed": args.seed,
        "profiles": print_structural_profiles(args.seed),
    }

    if "vs_steinerpy_exact" in selected:
        results["vs_steinerpy_exact"] = suite_vs_steinerpy_exact(args.preset, args.seed)
    if "vs_steinerpy_heur" in selected:
        results["vs_steinerpy_heur"] = suite_vs_steinerpy_heur(args.preset, args.seed)
    if "scalability" in selected:
        results["scalability"] = suite_scalability(args.preset, args.seed)
    if "extractors" in selected:
        results["extractors"] = suite_extractors(args.preset, args.seed)
    if "batch" in selected:
        results["batch"] = suite_batch(args.preset, args.seed)

    if args.json:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
