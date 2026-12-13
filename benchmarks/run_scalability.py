"""Reproducible scalability benchmark suite comparing SteinerX and pcst_fast.

Measures both native (Rust vs pinned C++ pcst_fast) and Python API
(steinerx NumPy/labeled paths, plus optional pcst_fast Python binding if
installed) across five orthogonal sweeps:

1. ``size``     - Asymptotic runtime & memory scaling across 4 graph topologies
2. ``density``  - Edge-density (average degree) scaling on Erdos-Renyi graphs
3. ``sparsity`` - Terminal sparsity sweep (GraphRAG sparse -> dense), strong vs gw
4. ``modes``    - Problem constraints (unrooted, rooted, k-forest) x pruning modes
5. ``repeated``     - Repeated-query amortization (Arc<Graph> reuse vs per-call rebuild)
6. ``large_sparse`` - 262k-node sparse-terminal & localized queries (BA, Grid, ER)

Outputs a self-contained run directory containing:
- ``metadata.json`` (commits, compilers, hardware, preset, seeds, versions)
- ``results.jsonl`` (raw per-run measurements for every backend and case)
- ``summary.json``  (aggregated medians, IQRs, speedups, peak RSS, parity checks)

Render publication figures from any run directory with:
    python benchmarks/plot_scalability.py <output_dir>
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from compare_full_solve import PROJECT_DIR, build_cpp, build_rust
from generators import (
    gen_graph,
    gen_prizes,
    make_rng,
    read_binary_fixture,
    write_binary_fixture,
)
from run_reference import COMPILER_FLAGS, REFERENCE_COMMIT, checked_reference

EXACT_REL_TOL = 1e-9
ALL_SUITES = ("size", "density", "sparsity", "modes", "repeated", "large_sparse")
csv.field_size_limit(min(sys.maxsize, 10_000_000))


def _format_sorted_ids(ids: Any) -> str:
    return ";".join(str(int(x)) for x in sorted(int(v) for v in ids))


def _format_multi_query_ids(all_ids: list[Any]) -> str:
    return "|".join(_format_sorted_ids(ids) for ids in all_ids)


def _peak_rss_kb() -> int:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(raw // 1024)
    return int(raw)


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _warmups_and_samples(num_nodes: int, preset: str) -> tuple[int, int]:
    if preset == "quick":
        if num_nodes <= 1024:
            return 2, 11
        if num_nodes <= 4096:
            return 2, 7
        if num_nodes <= 16384:
            return 1, 5
        return 1, 3
    # full preset
    if num_nodes <= 1024:
        return 3, 15
    if num_nodes <= 4096:
        return 2, 11
    if num_nodes <= 16384:
        return 2, 7
    if num_nodes <= 65536:
        return 1, 5
    return 1, 3


def _git_head_info(repo: Path) -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo), "status", "--porcelain"], text=True
            ).strip()
        )
        return {"commit": sha, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def _cpu_model() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _solve_steinerx_py(
    steinerx: Any, graph: Any, prizes: Any, req_node: Any, num_trees: int, pruning: str
):
    if req_node is not None:
        sol = steinerx.prize_collecting_tree(
            graph, prizes=prizes, required_node=req_node, pruning=pruning
        )
    elif num_trees == 1:
        sol = steinerx.prize_collecting_tree(
            graph, prizes=prizes, required_node=None, pruning=pruning
        )
    else:
        sol = steinerx.prize_collecting_forest(
            graph, prizes=prizes, num_trees=num_trees, pruning=pruning
        )
    return sol.forest, float(sol.objective)


def _count_components(verts: Any, sel_edges: Any, edge_arr: np.ndarray) -> int:
    parent = {int(v): int(v) for v in verts}
    if not parent:
        return 0

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    components = len(parent)
    for e in sel_edges:
        u = int(edge_arr[int(e), 0])
        v = int(edge_arr[int(e), 1])
        if u in parent and v in parent:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
                components -= 1
    return components


def _run_python_worker(fixture_path: Path, backend: str, measure_prep: bool) -> dict[str, Any]:
    """Isolated Python API worker operating on a single SXBENCH1 binary fixture."""
    cases = read_binary_fixture(fixture_path)
    if len(cases) != 1:
        raise RuntimeError(f"Expected 1 case in {fixture_path}, got {len(cases)}")
    case = cases[0]
    num_nodes = case["num_nodes"]
    endpoints_u32 = case["endpoints"]
    costs = case["costs"]
    prizes = case["prizes"]
    num_queries = case["num_queries"]
    warmups = case["warmups"]
    samples = case["samples"]
    root = case["root"]
    num_trees = case["num_trees"]
    pruning = case["pruning"]

    if backend == "steinerx_py_numpy":
        import steinerx

        edge_arr = endpoints_u32.astype(np.int64, copy=False)
        del endpoints_u32
        prize_arrs = [np.ascontiguousarray(prizes[q], dtype=np.float64) for q in range(num_queries)]
        del prizes

        req_node = root if root >= 0 else None
        prep_ns = 0.0
        first_solve_ns = 0.0
        cold_ns = 0.0
        batch_end_to_end_ns = 0.0
        if measure_prep:
            prep_samples = 3
            prep_times = []
            first_times = []
            cold_times = []
            for _ in range(prep_samples):
                t0 = time.perf_counter_ns()
                g = steinerx.Graph.from_arrays(edge_arr, edge_costs=costs, num_nodes=num_nodes)
                t_prep = time.perf_counter_ns() - t0
                t1 = time.perf_counter_ns()
                f, _ = _solve_steinerx_py(steinerx, g, prize_arrs[0], req_node, num_trees, pruning)
                t_first = time.perf_counter_ns() - t1
                del f, g
                t_cold = time.perf_counter_ns() - t0
                prep_times.append(t_prep)
                first_times.append(t_first)
                cold_times.append(t_cold)
            prep_ns = float(statistics.median(prep_times))
            first_solve_ns = float(statistics.median(first_times))
            cold_ns = float(statistics.median(cold_times))

            t_batch = time.perf_counter_ns()
            g_batch = steinerx.Graph.from_arrays(edge_arr, edge_costs=costs, num_nodes=num_nodes)
            for i in range(samples):
                f_b, _ = _solve_steinerx_py(
                    steinerx, g_batch, prize_arrs[i % num_queries], req_node, num_trees, pruning
                )
                del f_b
            del g_batch
            batch_end_to_end_ns = float(time.perf_counter_ns() - t_batch)

        graph = steinerx.Graph.from_arrays(edge_arr, edge_costs=costs, num_nodes=num_nodes)
        timings: list[int] = []
        total_ns = 0
        q0_info = None
        all_nodes: list[Any] = [None] * num_queries
        all_edges: list[Any] = [None] * num_queries
        for i in range(warmups + samples):
            q = i % num_queries
            t0 = time.perf_counter_ns()
            forest, obj = _solve_steinerx_py(
                steinerx, graph, prize_arrs[q], req_node, num_trees, pruning
            )
            elapsed = time.perf_counter_ns() - t0
            if i >= warmups:
                timings.append(elapsed)
                total_ns += elapsed
                if all_nodes[q] is None:
                    all_nodes[q] = forest.node_indices.copy()
                    all_edges[q] = forest.edge_indices.copy()
                if q == 0 and q0_info is None:
                    node_idx = forest.node_indices
                    has_req = True if root < 0 else bool(np.any(node_idx == root))
                    q0_info = {
                        "node_count": int(len(node_idx)),
                        "edge_count": int(len(forest.edge_indices)),
                        "component_count": int(forest.num_components),
                        "has_required_node": has_req,
                        "objective": float(obj),
                    }
            del forest

        for q in range(num_queries):
            if all_nodes[q] is None:
                forest, obj = _solve_steinerx_py(
                    steinerx, graph, prize_arrs[q], req_node, num_trees, pruning
                )
                all_nodes[q] = forest.node_indices.copy()
                all_edges[q] = forest.edge_indices.copy()
                if q == 0 and q0_info is None:
                    node_idx = forest.node_indices
                    q0_info = {
                        "node_count": int(len(node_idx)),
                        "edge_count": int(len(forest.edge_indices)),
                        "component_count": int(forest.num_components),
                        "has_required_node": True if root < 0 else bool(np.any(node_idx == root)),
                        "objective": float(obj),
                    }
                del forest

        assert q0_info is not None
        q0_info["node_ids"] = _format_multi_query_ids(all_nodes)
        q0_info["edge_ids"] = _format_multi_query_ids(all_edges)

        return {
            "graph_prep_ns": prep_ns,
            "first_solve_ns": first_solve_ns,
            "cold_median_ns": cold_ns,
            "batch_end_to_end_ns": batch_end_to_end_ns,
            "median_ns": float(statistics.median(timings)),
            "p95_ns": _percentile(timings, 95.0),
            "total_solve_ns": float(total_ns),
            "repeated_throughput_qps": (samples * 1e9 / total_ns) if total_ns > 0 else 0.0,
            "peak_rss_kb": _peak_rss_kb(),
            **q0_info,
        }

    if backend == "steinerx_py_labeled":
        import steinerx

        labels = [f"v{i}" for i in range(num_nodes)]
        u_list = endpoints_u32[:, 0].tolist()
        v_list = endpoints_u32[:, 1].tolist()
        c_list = costs.tolist()
        labeled_edges = [(labels[u], labels[v], c) for u, v, c in zip(u_list, v_list, c_list)]
        del endpoints_u32, costs, u_list, v_list, c_list
        req_label = labels[root] if root >= 0 else None
        prize_dicts = []
        for q in range(num_queries):
            nz = np.flatnonzero(prizes[q] > 0.0)
            vals = prizes[q, nz].tolist()
            prize_dicts.append({labels[int(idx)]: val for idx, val in zip(nz.tolist(), vals)})
        del prizes

        prep_ns = 0.0
        first_solve_ns = 0.0
        cold_ns = 0.0
        batch_end_to_end_ns = 0.0
        if measure_prep:
            prep_samples = 3
            prep_times = []
            first_times = []
            cold_times = []
            for _ in range(prep_samples):
                t0 = time.perf_counter_ns()
                g = steinerx.Graph.from_edges(labeled_edges, nodes=labels)
                t_prep = time.perf_counter_ns() - t0
                t1 = time.perf_counter_ns()
                f, _ = _solve_steinerx_py(
                    steinerx, g, prize_dicts[0], req_label, num_trees, pruning
                )
                t_first = time.perf_counter_ns() - t1
                del f, g
                t_cold = time.perf_counter_ns() - t0
                prep_times.append(t_prep)
                first_times.append(t_first)
                cold_times.append(t_cold)
            prep_ns = float(statistics.median(prep_times))
            first_solve_ns = float(statistics.median(first_times))
            cold_ns = float(statistics.median(cold_times))

            t_batch = time.perf_counter_ns()
            g_batch = steinerx.Graph.from_edges(labeled_edges, nodes=labels)
            for i in range(samples):
                f_b, _ = _solve_steinerx_py(
                    steinerx, g_batch, prize_dicts[i % num_queries], req_label, num_trees, pruning
                )
                del f_b
            del g_batch
            batch_end_to_end_ns = float(time.perf_counter_ns() - t_batch)

        graph = steinerx.Graph.from_edges(labeled_edges, nodes=labels)
        timings = []
        total_ns = 0
        q0_info = None
        all_nodes = [None] * num_queries
        all_edges = [None] * num_queries
        for i in range(warmups + samples):
            q = i % num_queries
            t0 = time.perf_counter_ns()
            forest, obj = _solve_steinerx_py(
                steinerx, graph, prize_dicts[q], req_label, num_trees, pruning
            )
            elapsed = time.perf_counter_ns() - t0
            if i >= warmups:
                timings.append(elapsed)
                total_ns += elapsed
                if all_nodes[q] is None:
                    all_nodes[q] = forest.node_indices.copy()
                    all_edges[q] = forest.edge_indices.copy()
                if q == 0 and q0_info is None:
                    nodes_set = set(forest.nodes)
                    q0_info = {
                        "node_count": len(nodes_set),
                        "edge_count": int(len(forest.edge_indices)),
                        "component_count": int(forest.num_components),
                        "has_required_node": True if req_label is None else (req_label in nodes_set),
                        "objective": float(obj),
                    }
            del forest

        for q in range(num_queries):
            if all_nodes[q] is None:
                forest, obj = _solve_steinerx_py(
                    steinerx, graph, prize_dicts[q], req_label, num_trees, pruning
                )
                all_nodes[q] = forest.node_indices.copy()
                all_edges[q] = forest.edge_indices.copy()
                if q == 0 and q0_info is None:
                    nodes_set = set(forest.nodes)
                    q0_info = {
                        "node_count": len(nodes_set),
                        "edge_count": int(len(forest.edge_indices)),
                        "component_count": int(forest.num_components),
                        "has_required_node": True if req_label is None else (req_label in nodes_set),
                        "objective": float(obj),
                    }
                del forest

        assert q0_info is not None
        q0_info["node_ids"] = _format_multi_query_ids(all_nodes)
        q0_info["edge_ids"] = _format_multi_query_ids(all_edges)

        return {
            "graph_prep_ns": prep_ns,
            "first_solve_ns": first_solve_ns,
            "cold_median_ns": cold_ns,
            "batch_end_to_end_ns": batch_end_to_end_ns,
            "median_ns": float(statistics.median(timings)),
            "p95_ns": _percentile(timings, 95.0),
            "total_solve_ns": float(total_ns),
            "repeated_throughput_qps": (samples * 1e9 / total_ns) if total_ns > 0 else 0.0,
            "peak_rss_kb": _peak_rss_kb(),
            **q0_info,
        }

    if backend == "pcst_fast_py":
        import pcst_fast as pcst_fast_py

        edge_arr = endpoints_u32.astype(np.int64, copy=False)
        del endpoints_u32
        prize_arrs = [np.ascontiguousarray(prizes[q], dtype=np.float64) for q in range(num_queries)]
        del prizes
        pcst_clusters = 1 if root >= 0 else num_trees

        timings = []
        total_ns = 0
        q0_info = None
        all_nodes = [None] * num_queries
        all_edges = [None] * num_queries
        for i in range(warmups + samples):
            q = i % num_queries
            t0 = time.perf_counter_ns()
            verts, sel_edges = pcst_fast_py.pcst_fast(
                edge_arr, prize_arrs[q], costs, root, pcst_clusters, pruning, 0
            )
            elapsed = time.perf_counter_ns() - t0
            if i >= warmups:
                timings.append(elapsed)
                total_ns += elapsed
                if all_nodes[q] is None:
                    all_nodes[q] = verts.copy()
                    all_edges[q] = sel_edges.copy()
                if q == 0 and q0_info is None:
                    in_mask = np.zeros(num_nodes, dtype=bool)
                    in_mask[verts] = True
                    edge_cost = float(costs[sel_edges].sum()) if len(sel_edges) else 0.0
                    missed = float(prize_arrs[0][~in_mask].sum())
                    q0_info = {
                        "node_count": int(len(verts)),
                        "edge_count": int(len(sel_edges)),
                        "component_count": _count_components(verts, sel_edges, edge_arr),
                        "has_required_node": True if root < 0 else bool(in_mask[root]),
                        "objective": edge_cost + missed,
                    }

        for q in range(num_queries):
            if all_nodes[q] is None:
                verts, sel_edges = pcst_fast_py.pcst_fast(
                    edge_arr, prize_arrs[q], costs, root, pcst_clusters, pruning, 0
                )
                all_nodes[q] = verts.copy()
                all_edges[q] = sel_edges.copy()
                if q == 0 and q0_info is None:
                    in_mask = np.zeros(num_nodes, dtype=bool)
                    in_mask[verts] = True
                    edge_cost = float(costs[sel_edges].sum()) if len(sel_edges) else 0.0
                    missed = float(prize_arrs[0][~in_mask].sum())
                    q0_info = {
                        "node_count": int(len(verts)),
                        "edge_count": int(len(sel_edges)),
                        "component_count": _count_components(verts, sel_edges, edge_arr),
                        "has_required_node": True if root < 0 else bool(in_mask[root]),
                        "objective": edge_cost + missed,
                    }

        assert q0_info is not None
        q0_info["node_ids"] = _format_multi_query_ids(all_nodes)
        q0_info["edge_ids"] = _format_multi_query_ids(all_edges)
        med = float(statistics.median(timings))
        return {
            "graph_prep_ns": 0.0,
            "first_solve_ns": med,
            "cold_median_ns": med,
            "batch_end_to_end_ns": float(total_ns),
            "median_ns": med,
            "p95_ns": _percentile(timings, 95.0),
            "total_solve_ns": float(total_ns),
            "repeated_throughput_qps": (samples * 1e9 / total_ns) if total_ns > 0 else 0.0,
            "peak_rss_kb": _peak_rss_kb(),
            **q0_info,
        }

    raise ValueError(f"Unsupported Python worker backend: {backend}")


def build_suite_cases(
    suites: list[str],
    preset: str,
    base_seed: int,
) -> list[dict[str, Any]]:
    """Construct all deterministic benchmark case specifications."""
    cases: list[dict[str, Any]] = []

    if "size" in suites:
        sizes = (
            [256, 1024, 4096, 16384, 65536]
            if preset == "quick"
            else [256, 1024, 4096, 16384, 65536, 131072]
        )
        topologies = ("grid", "ba", "er", "geometric")
        for t_idx, topo in enumerate(topologies):
            for s_idx, target_n in enumerate(sizes):
                seed = base_seed + 1000 + t_idx * 100 + s_idx
                rng = make_rng(seed)
                n, endpoints, costs = gen_graph(
                    topo, target_n, rng, avg_degree=6.0, attach=2, knn_k=6
                )
                prizes = gen_prizes(n, 1, rng, mode="dense", density=0.15)
                warmups, samples = _warmups_and_samples(n, preset)
                cases.append({
                    "suite": "size",
                    "name": f"size_{topo}_n{n}",
                    "topology": topo,
                    "param_name": "num_nodes",
                    "param_value": n,
                    "num_nodes": n,
                    "endpoints": endpoints,
                    "costs": costs,
                    "prizes": prizes,
                    "root": -1,
                    "num_trees": 1,
                    "pruning": "strong",
                    "warmups": warmups,
                    "samples": samples,
                    "seed": seed,
                    "measure_prep": False,
                    "py_backends": ("steinerx_py_numpy",),
                })

    if "density" in suites:
        target_n = 8192 if preset == "quick" else 16384
        degrees = [3.0, 6.0, 12.0, 24.0, 48.0]
        for d_idx, deg in enumerate(degrees):
            seed = base_seed + 2000 + d_idx
            rng = make_rng(seed)
            n, endpoints, costs = gen_graph("er", target_n, rng, avg_degree=deg)
            prizes = gen_prizes(n, 1, rng, mode="dense", density=0.15)
            warmups, samples = _warmups_and_samples(n, preset)
            cases.append({
                "suite": "density",
                "name": f"density_er_n{n}_d{int(deg)}",
                "topology": "er",
                "param_name": "avg_degree",
                "param_value": deg,
                "num_nodes": n,
                "endpoints": endpoints,
                "costs": costs,
                "prizes": prizes,
                "root": -1,
                "num_trees": 1,
                "pruning": "strong",
                "warmups": warmups,
                "samples": samples,
                "seed": seed,
                "measure_prep": False,
                "py_backends": ("steinerx_py_numpy",),
            })

    if "sparsity" in suites:
        target_n = 16384 if preset == "quick" else 32768
        term_counts = (
            [5, 20, 100, 500, 2000, 4096]
            if preset == "quick"
            else [5, 20, 100, 500, 2000, 8192]
        )
        for t_idx, topo in enumerate(("ba", "grid")):
            # Reuse the same base graph across terminal counts for clean isolation
            graph_seed = base_seed + 3000 + t_idx * 100
            graph_rng = make_rng(graph_seed)
            n, endpoints, costs = gen_graph(topo, target_n, graph_rng, attach=2)
            warmups, samples = _warmups_and_samples(n, preset)
            for k_idx, k_terms in enumerate(term_counts):
                p_seed = graph_seed + 10 + k_idx
                p_rng = make_rng(p_seed)
                prizes = gen_prizes(n, 1, p_rng, mode="sparse", terminal_count=k_terms)
                for pruning in ("strong", "gw"):
                    cases.append({
                        "suite": "sparsity",
                        "name": f"sparsity_{topo}_k{k_terms}_{pruning}",
                        "topology": topo,
                        "param_name": "terminal_count",
                        "param_value": k_terms,
                        "num_nodes": n,
                        "endpoints": endpoints,
                        "costs": costs,
                        "prizes": prizes,
                        "root": -1,
                        "num_trees": 1,
                        "pruning": pruning,
                        "warmups": warmups,
                        "samples": samples,
                        "seed": p_seed,
                        "measure_prep": False,
                        "py_backends": ("steinerx_py_numpy",),
                    })

    if "modes" in suites:
        target_n = 16384 if preset == "quick" else 32768
        mode_defs = [
            ("unrooted", -1, 1),
            ("rooted", 0, 1),
            ("forest_4", -1, 4),
            ("forest_16", -1, 16),
        ]
        for t_idx, topo in enumerate(("grid", "ba")):
            seed = base_seed + 4000 + t_idx * 100
            rng = make_rng(seed)
            n, endpoints, costs = gen_graph(topo, target_n, rng, attach=2)
            prizes = gen_prizes(n, 1, rng, mode="dense", density=0.15)
            warmups, samples = _warmups_and_samples(n, preset)
            for mode_name, root, num_trees in mode_defs:
                for pruning in ("strong", "gw"):
                    cases.append({
                        "suite": "modes",
                        "name": f"modes_{topo}_{mode_name}_{pruning}",
                        "topology": topo,
                        "param_name": "mode",
                        "param_value": mode_name,
                        "num_nodes": n,
                        "endpoints": endpoints,
                        "costs": costs,
                        "prizes": prizes,
                        "root": root,
                        "num_trees": num_trees,
                        "pruning": pruning,
                        "warmups": warmups,
                        "samples": samples,
                        "seed": seed,
                        "measure_prep": False,
                        "py_backends": ("steinerx_py_numpy",),
                    })

    if "repeated" in suites:
        target_n = 16384 if preset == "quick" else 32768
        q_counts = [1, 2, 4, 8, 16, 32] if preset == "quick" else [1, 2, 4, 8, 16, 32, 64]
        max_q = max(q_counts)
        for t_idx, topo in enumerate(("ba", "grid")):
            seed = base_seed + 5000 + t_idx * 100
            rng = make_rng(seed)
            n, endpoints, costs = gen_graph(topo, target_n, rng, attach=2)
            all_prizes = gen_prizes(n, max_q, rng, mode="sparse", terminal_count=20)
            for q_count in q_counts:
                cases.append({
                    "suite": "repeated",
                    "name": f"repeated_{topo}_q{q_count}",
                    "topology": topo,
                    "param_name": "num_queries",
                    "param_value": q_count,
                    "num_nodes": n,
                    "endpoints": endpoints,
                    "costs": costs,
                    "prizes": all_prizes[:q_count],
                    "root": -1,
                    "num_trees": 1,
                    "pruning": "strong",
                    "warmups": 1,
                    "samples": q_count,
                    "seed": seed,
                    "measure_prep": True,
                    "py_backends": ("steinerx_py_numpy", "steinerx_py_labeled"),
                })

    if "large_sparse" in suites:
        target_n = 262144
        num_queries = 8
        warmups, samples = (1, 8) if preset == "quick" else (2, 8)
        for t_idx, topo in enumerate(("ba", "grid", "er")):
            seed = base_seed + 6000 + t_idx * 100
            rng = make_rng(seed)
            n, endpoints, costs = gen_graph(topo, target_n, rng, avg_degree=6.0, attach=2)
            base_prizes = gen_prizes(n, num_queries, rng, mode="sparse", terminal_count=5)
            for regime, scale in (("standard", 1.0), ("localized", 0.01)):
                cases.append({
                    "suite": "large_sparse",
                    "name": f"large_sparse_{topo}_{regime}",
                    "topology": topo,
                    "param_name": "regime",
                    "param_value": regime,
                    "num_nodes": n,
                    "endpoints": endpoints,
                    "costs": costs,
                    "prizes": base_prizes * scale,
                    "root": -1,
                    "num_trees": 1,
                    "pruning": "strong",
                    "warmups": warmups,
                    "samples": samples,
                    "seed": seed,
                    "measure_prep": True,
                    "py_backends": ("steinerx_py_numpy",),
                })

    return cases


def _run_cpp_case(cpp_bin: Path, fixture_path: Path, pruning: str) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            str(cpp_bin),
            "--pruning",
            pruning,
            "--format",
            "csv",
            "--input-bin",
            str(fixture_path),
            "--emit-ids",
        ],
        text=True,
    )
    rows = list(csv.DictReader(out.splitlines()))
    if len(rows) != 1:
        raise RuntimeError(f"Expected 1 row from C++ driver, got {len(rows)}")
    r = rows[0]
    samples = int(r["samples"])
    qps = float(r["repeated_throughput_qps"])
    total_solve_ns = (samples * 1e9 / qps) if qps > 0.0 else 0.0
    return {
        "graph_prep_ns": 0.0,
        "first_solve_ns": float(r["median_ns"]),
        "cold_median_ns": float(r["median_ns"]),
        "batch_end_to_end_ns": total_solve_ns,
        "median_ns": float(r["median_ns"]),
        "p95_ns": float(r["p95_ns"]),
        "total_solve_ns": total_solve_ns,
        "repeated_throughput_qps": qps,
        "peak_rss_kb": int(r["peak_rss_kb"]),
        "node_count": int(r["node_count"]),
        "edge_count": int(r["edge_count"]),
        "component_count": int(r["component_count"]),
        "has_required_node": r["has_required_node"] == "true",
        "objective": float(r["objective"]),
        "node_ids": r["node_ids"],
        "edge_ids": r["edge_ids"],
    }


def _run_rust_case(
    rust_bin: Path,
    fixture_path: Path,
    pruning: str,
    cold_samples: int,
    use_solver: bool = False,
) -> dict[str, Any]:
    cmd = [
        str(rust_bin),
        "--bench",
        "--pruning",
        pruning,
        "--input-bin",
        str(fixture_path),
        "--cold-samples",
        str(cold_samples),
        "--emit-ids",
    ]
    if use_solver:
        cmd.append("--solver")
    out = subprocess.check_output(cmd, text=True)
    rows = list(csv.DictReader(out.splitlines()))
    if len(rows) != 1:
        raise RuntimeError(f"Expected 1 row from Rust driver, got {len(rows)}")
    r = rows[0]
    samples = int(r["samples"])
    qps = float(r["repeated_throughput_qps"])
    total_solve_ns = (samples * 1e9 / qps) if qps > 0.0 else 0.0
    return {
        "graph_prep_ns": float(r["graph_prep_ns"]),
        "first_solve_ns": float(r["first_solve_ns"]),
        "cold_median_ns": float(r["cold_median_ns"]),
        "batch_end_to_end_ns": float(r["batch_end_to_end_ns"]),
        "median_ns": float(r["median_ns"]),
        "p95_ns": float(r["p95_ns"]),
        "total_solve_ns": total_solve_ns,
        "repeated_throughput_qps": qps,
        "peak_rss_kb": int(r["peak_rss_kb"]),
        "node_count": int(r["node_count"]),
        "edge_count": int(r["edge_count"]),
        "component_count": int(r["component_count"]),
        "has_required_node": r["has_required_node"] == "true",
        "objective": float(r["objective"]),
        "node_ids": r["node_ids"],
        "edge_ids": r["edge_ids"],
    }


def _run_python_subprocess(
    fixture_path: Path, backend: str, measure_prep: bool
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--python-worker",
        "--fixture",
        str(fixture_path),
        "--backend",
        backend,
    ]
    if measure_prep:
        cmd.append("--measure-prep")
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def _check_parity(
    case_name: str,
    case: dict[str, Any],
    ref: dict[str, Any],
    cand: dict[str, Any],
    backend: str,
) -> tuple[bool, float, str | None]:
    expected_cc = 1 if case["root"] >= 0 else case["num_trees"]
    for label, row in (("pcst_fast_cpp", ref), (backend, cand)):
        if row["component_count"] != expected_cc:
            return (
                False,
                float("nan"),
                f"{case_name} [{label}]: component_count={row['component_count']} != {expected_cc}",
            )
        if not row["has_required_node"]:
            return (
                False,
                float("nan"),
                f"{case_name} [{label}]: missing required node {case['root']}",
            )
        if row["edge_count"] != row["node_count"] - row["component_count"]:
            return (
                False,
                float("nan"),
                f"{case_name} [{label}]: forest identity violated "
                f"({row['node_count']}n/{row['edge_count']}e/{row['component_count']}c)",
            )

    rel_diff = abs(cand["objective"] - ref["objective"]) / max(abs(ref["objective"]), 1.0)
    if rel_diff > EXACT_REL_TOL:
        return (
            False,
            rel_diff,
            f"{case_name} [{backend}]: objective mismatch ref={ref['objective']:.12g} "
            f"vs {cand['objective']:.12g} (rel={rel_diff:.3e})",
        )
    if cand["node_count"] != ref["node_count"] or cand["edge_count"] != ref["edge_count"]:
        return (
            False,
            rel_diff,
            f"{case_name} [{backend}]: count mismatch "
            f"ref={ref['node_count']}n/{ref['edge_count']}e "
            f"vs {cand['node_count']}n/{cand['edge_count']}e",
        )
    if "node_ids" in ref and "node_ids" in cand:
        ref_nq = ref["node_ids"].split("|")
        cand_nq = cand["node_ids"].split("|")
        ref_eq = ref["edge_ids"].split("|")
        cand_eq = cand["edge_ids"].split("|")
        if len(ref_nq) != len(cand_nq) or len(ref_eq) != len(cand_eq):
            return (
                False,
                rel_diff,
                f"{case_name} [{backend}]: query ID count mismatch "
                f"ref={len(ref_nq)} vs cand={len(cand_nq)}",
            )
        for q_idx, (rn, cn, re, ce) in enumerate(zip(ref_nq, cand_nq, ref_eq, cand_eq)):
            if cn != rn or ce != re:
                return (
                    False,
                    rel_diff,
                    f"{case_name} [{backend}]: query {q_idx} selected node/edge IDs differ from pcst_fast",
                )
    return True, rel_diff, None


def _aggregate_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault((rec["name"], rec["backend"]), []).append(rec)

    summary_rows: list[dict[str, Any]] = []
    # Map (case_name -> pcst_fast_cpp median_ns) for speedup calculation
    ref_medians: dict[str, tuple[float, float]] = {}
    for (name, backend), items in grouped.items():
        if backend == "pcst_fast_cpp":
            med = float(statistics.median(x["median_ns"] for x in items))
            tot = float(statistics.median(x["cumulative_ns"] for x in items))
            ref_medians[name] = (med, tot)

    for (name, backend), items in sorted(grouped.items()):
        sample = items[0]
        med_list = [x["median_ns"] for x in items]
        cum_list = [x["cumulative_ns"] for x in items]
        prep_list = [x["graph_prep_ns"] for x in items]
        first_list = [x["first_solve_ns"] for x in items]
        cold_list = [x["cold_median_ns"] for x in items]
        batch_list = [x["batch_end_to_end_ns"] for x in items]
        rss_list = [x["peak_rss_kb"] for x in items]

        med_ns = float(statistics.median(med_list))
        cum_ns = float(statistics.median(cum_list))
        ref_med_ns, ref_cum_ns = ref_medians.get(name, (float("nan"), float("nan")))

        summary_rows.append({
            "suite": sample["suite"],
            "name": name,
            "topology": sample["topology"],
            "param_name": sample["param_name"],
            "param_value": sample["param_value"],
            "nodes": sample["nodes"],
            "edges": sample["edges"],
            "prize_vectors": sample["prize_vectors"],
            "root": sample["root"],
            "num_trees": sample["num_trees"],
            "pruning": sample["pruning"],
            "backend": backend,
            "runs": len(items),
            "median_ns": med_ns,
            "q25_ns": _percentile(med_list, 25.0),
            "q75_ns": _percentile(med_list, 75.0),
            "graph_prep_median_ns": float(statistics.median(prep_list)),
            "first_solve_median_ns": float(statistics.median(first_list)),
            "cold_median_ns": float(statistics.median(cold_list)),
            "batch_end_to_end_median_ns": float(statistics.median(batch_list)),
            "cumulative_median_ns": cum_ns,
            "cumulative_q25_ns": _percentile(cum_list, 25.0),
            "cumulative_q75_ns": _percentile(cum_list, 75.0),
            "peak_rss_kb_median": float(statistics.median(rss_list)),
            "peak_rss_kb_max": max(rss_list),
            "speedup_vs_cpp": (ref_med_ns / med_ns) if med_ns > 0 and math.isfinite(ref_med_ns) else None,
            "cumulative_speedup_vs_cpp": (ref_cum_ns / cum_ns) if cum_ns > 0 and math.isfinite(ref_cum_ns) else None,
            "parity_ok": all(x["parity_ok"] for x in items),
            "max_rel_obj_diff": max(x["rel_obj_diff"] for x in items),
            "objective": sample["objective"],
        })
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=("quick", "full"),
        default="quick",
        help="Benchmark size/depth preset (default: quick)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Alternating runs per case (default: 3 for quick, 5 for full)",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default="all",
        help=f"Comma-separated subset of {','.join(ALL_SUITES)} or 'all'",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260401,
        help="Base PCG64 seed for deterministic graph generation",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=PROJECT_DIR.parent / "pcst_fast",
        help="Path to pinned pcst_fast checkout",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write metadata.json, results.jsonl, and summary.json",
    )
    parser.add_argument(
        "--no-python",
        action="store_true",
        help="Skip Python API benchmarks and measure native C++ vs Rust only",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Automatically invoke plot_scalability.py after measurement finishes",
    )
    # Hidden subprocess worker arguments
    parser.add_argument("--python-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fixture", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--backend", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--measure-prep", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.python_worker:
        assert args.fixture is not None and args.backend is not None
        res = _run_python_worker(args.fixture, args.backend, args.measure_prep)
        print(json.dumps(res))
        return

    try:
        reference = checked_reference(args.reference)
    except ValueError as err:
        parser.error(str(err))

    suites = list(ALL_SUITES) if args.suites == "all" else [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s not in ALL_SUITES:
            parser.error(f"Unknown suite {s!r}; choose from {ALL_SUITES}")

    runs = args.runs if args.runs is not None else (3 if args.preset == "quick" else 5)
    if runs < 1:
        parser.error("--runs must be >= 1")

    steinerx_py_avail = (not args.no_python) and (importlib.util.find_spec("steinerx") is not None)
    pcst_fast_py_avail = (not args.no_python) and (importlib.util.find_spec("pcst_fast") is not None)
    if not args.no_python and not steinerx_py_avail:
        print(
            "Note: Python module 'steinerx' is not installed in the active environment; "
            "running native C++ vs Rust only (run `pixi run -e bench develop` to include Python API).",
            file=sys.stderr,
        )

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (PROJECT_DIR / "benchmarks" / "results" / f"{args.preset}_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    compiler = os.environ.get("CXX", "c++")
    t_start = time.perf_counter()
    print(f"Generating deterministic cases for preset={args.preset}, suites={suites}, runs={runs}...")
    cases = build_suite_cases(suites, args.preset, args.seed)
    print(f"Prepared {len(cases)} cases in {time.perf_counter() - t_start:.2f}s.")

    records: list[dict[str, Any]] = []
    parity_failures: list[str] = []
    seen_parity_failures: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="steinerx-scalability-") as temp_dir:
        tmp = Path(temp_dir)
        print("Building pinned C++ pcst_fast driver and Rust full_solve benchmark...")
        cpp_bin = build_cpp(reference, tmp, compiler)
        rust_bin = Path(build_rust(tmp / "target"))

        fixture_path = tmp / "case.sxbin"
        total_cases = len(cases)

        for idx, case in enumerate(cases, start=1):
            write_binary_fixture(fixture_path, [case])
            case_backends = ["pcst_fast_cpp", "steinerx_rust"]
            if case["suite"] in ("repeated", "large_sparse"):
                case_backends.append("steinerx_rust_solver")
            if steinerx_py_avail:
                case_backends.extend(case["py_backends"])
            if pcst_fast_py_avail:
                case_backends.append("pcst_fast_py")

            cold_samples = 3 if case["measure_prep"] else 0
            n_nodes = case["num_nodes"]
            n_edges = int(len(case["endpoints"]))
            q_count = int(case["prizes"].shape[0])

            for run_idx in range(runs):
                order = case_backends if run_idx % 2 == 0 else list(reversed(case_backends))
                run_results: dict[str, dict[str, Any]] = {}
                for backend in order:
                    if backend == "pcst_fast_cpp":
                        run_results[backend] = _run_cpp_case(cpp_bin, fixture_path, case["pruning"])
                    elif backend == "steinerx_rust":
                        run_results[backend] = _run_rust_case(
                            rust_bin, fixture_path, case["pruning"], cold_samples, use_solver=False
                        )
                    elif backend == "steinerx_rust_solver":
                        run_results[backend] = _run_rust_case(
                            rust_bin, fixture_path, case["pruning"], cold_samples, use_solver=True
                        )
                    else:
                        run_results[backend] = _run_python_subprocess(
                            fixture_path, backend, case["measure_prep"]
                        )

                ref = run_results["pcst_fast_cpp"]
                for backend in case_backends:
                    res = run_results[backend]
                    if backend == "pcst_fast_cpp":
                        parity_ok, rel_diff, err_msg = True, 0.0, None
                    else:
                        parity_ok, rel_diff, err_msg = _check_parity(
                            case["name"], case, ref, res, backend
                        )
                        if err_msg is not None and err_msg not in seen_parity_failures:
                            seen_parity_failures.add(err_msg)
                            parity_failures.append(err_msg)

                    # Actual end-to-end batch latency (includes Graph::new + lazy CSR
                    # on query 0 + all remaining queries) when measured, else total solve ns.
                    cumulative_ns = (
                        res["batch_end_to_end_ns"]
                        if res["batch_end_to_end_ns"] > 0.0
                        else res["graph_prep_ns"] + res["total_solve_ns"]
                    )
                    res_compact = {
                        k: v for k, v in res.items() if k not in ("node_ids", "edge_ids")
                    }
                    records.append({
                        "suite": case["suite"],
                        "name": case["name"],
                        "topology": case["topology"],
                        "param_name": case["param_name"],
                        "param_value": case["param_value"],
                        "nodes": n_nodes,
                        "edges": n_edges,
                        "prize_vectors": q_count,
                        "root": case["root"],
                        "num_trees": case["num_trees"],
                        "pruning": case["pruning"],
                        "warmups": case["warmups"],
                        "samples": case["samples"],
                        "seed": case["seed"],
                        "backend": backend,
                        "run": run_idx,
                        "parity_ok": parity_ok,
                        "rel_obj_diff": rel_diff,
                        "cumulative_ns": cumulative_ns,
                        **res_compact,
                    })

            rs_med = statistics.median(
                r["median_ns"] for r in records if r["name"] == case["name"] and r["backend"] == "steinerx_rust"
            )
            cpp_med = statistics.median(
                r["median_ns"] for r in records if r["name"] == case["name"] and r["backend"] == "pcst_fast_cpp"
            )
            speedup = cpp_med / rs_med if rs_med > 0 else float("nan")
            print(
                f"[{idx:02d}/{total_cases:02d}] {case['name']:34s} "
                f"n={n_nodes:6d} m={n_edges:7d} | "
                f"cpp={cpp_med / 1e6:7.2f}ms  rs={rs_med / 1e6:7.2f}ms  "
                f"speedup={speedup:5.2f}x"
            )

    summary = _aggregate_summary(records)

    scipy_ver = None
    try:
        import scipy
        scipy_ver = scipy.__version__
    except ImportError:
        pass
    mpl_ver = None
    try:
        mpl_ver = importlib.metadata.version("matplotlib")
    except Exception:
        pass

    metadata = {
        "schema_version": 1,
        "timestamp_utc": timestamp,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "preset": args.preset,
        "suites": suites,
        "runs": runs,
        "base_seed": args.seed,
        "steinerx_git": _git_head_info(PROJECT_DIR),
        "pcst_fast_commit": REFERENCE_COMMIT,
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
        "rustc_short": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "cxx": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "cxx_flags": COMPILER_FLAGS,
        "host": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy_ver,
        "matplotlib": mpl_ver,
        "steinerx_python_measured": steinerx_py_avail,
        "pcst_fast_python_measured": pcst_fast_py_avail,
        "total_cases": len(cases),
        "total_records": len(records),
        "parity_failures": parity_failures,
        "all_parity_passed": len(parity_failures) == 0,
    }

    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with open(out_dir / "results.jsonl", "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nSaved benchmark artifacts to {out_dir}")
    print(f"  - metadata.json ({metadata['elapsed_seconds']}s total)")
    print(f"  - results.jsonl ({len(records)} rows)")
    print(f"  - summary.json  ({len(summary)} aggregated rows)")

    if parity_failures:
        print(f"\nPARITY FAILED ({len(parity_failures)} mismatches):", file=sys.stderr)
        for msg in parity_failures[:20]:
            print(f"  - {msg}", file=sys.stderr)
        raise SystemExit(1)

    print("Exact parity verified across 100% of measured cases and backends.")

    if args.plot:
        from plot_scalability import render_all

        render_all(out_dir)


if __name__ == "__main__":
    main()
