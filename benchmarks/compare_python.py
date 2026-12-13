"""Benchmark SteinerX Python API (NumPy vs labeled paths) against pcst_fast."""

import argparse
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

from compare_full_solve import (
    PROJECT_DIR,
    WORKLOAD_SPECS,
    build_cpp,
    build_grid,
    build_prizes,
    format_workload,
    run_driver,
)
from run_reference import COMPILER_FLAGS, REFERENCE_COMMIT, checked_reference


def peak_rss_kb():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(raw // 1024)
    return int(raw)


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def solve_steinerx(steinerx, exp, graph, prizes, required_node, num_trees, pruning):
    if pruning == "strong":
        if required_node is not None:
            sol = steinerx.prize_collecting_tree(
                graph, prizes=prizes, required_node=required_node
            )
        elif num_trees == 1:
            sol = steinerx.prize_collecting_tree(graph, prizes=prizes, required_node=None)
        else:
            sol = steinerx.prize_collecting_forest(graph, prizes=prizes, num_trees=num_trees)
        return sol.forest, float(sol.objective)

    if required_node is not None:
        problem = exp.PrizeCollectingProblem.tree(
            graph, prizes=prizes, required_node=required_node
        )
    elif num_trees == 1:
        problem = exp.PrizeCollectingProblem.tree(graph, prizes=prizes, required_node=None)
    else:
        problem = exp.PrizeCollectingProblem.forest(graph, prizes=prizes, num_trees=num_trees)
    growth = exp.grow_moats(problem)
    forest = exp.gw_prune(growth)
    objective = float(exp.score(forest, problem=problem))
    return forest, objective


def bench_numpy_path(steinerx, exp, np, spec, pruning):
    name, side, queries, warmups, samples, root, num_trees, prize_mode = spec
    num_nodes, edges = build_grid(side)
    prize_lists = build_prizes(num_nodes, queries, prize_mode)

    edge_arr = np.asarray([(u, v) for u, v, _ in edges], dtype=np.int64)
    cost_arr = np.asarray([c for _, _, c in edges], dtype=np.float64)
    prize_arrs = [np.asarray(p, dtype=np.float64) for p in prize_lists]

    prep_times = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        g = steinerx.Graph.from_arrays(edge_arr, edge_costs=cost_arr, num_nodes=num_nodes)
        prep_times.append(time.perf_counter_ns() - t0)
        del g

    req_node = root if root >= 0 else None

    cold_times = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        g = steinerx.Graph.from_arrays(edge_arr, edge_costs=cost_arr, num_nodes=num_nodes)
        forest, obj = solve_steinerx(steinerx, exp, g, prize_arrs[0], req_node, num_trees, pruning)
        cold_times.append(time.perf_counter_ns() - t0)
        del forest, g

    graph = steinerx.Graph.from_arrays(edge_arr, edge_costs=cost_arr, num_nodes=num_nodes)
    timings = []
    total_ns = 0
    q0_info = None
    for i in range(warmups + samples):
        q = i % queries
        t0 = time.perf_counter_ns()
        forest, obj = solve_steinerx(
            steinerx, exp, graph, prize_arrs[q], req_node, num_trees, pruning
        )
        elapsed = time.perf_counter_ns() - t0
        if i >= warmups:
            timings.append(elapsed)
            total_ns += elapsed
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

    return {
        "graph_prep_median_ns": statistics.median(prep_times),
        "cold_median_ns": statistics.median(cold_times),
        "median_ns": statistics.median(timings),
        "p95_ns": p95(timings),
        "repeated_throughput_qps": (samples * 1e9 / total_ns) if total_ns > 0 else 0.0,
        "peak_rss_kb": peak_rss_kb(),
        **q0_info,
    }


def bench_labeled_path(steinerx, exp, spec, pruning):
    name, side, queries, warmups, samples, root, num_trees, prize_mode = spec
    num_nodes, edges = build_grid(side)
    prize_lists = build_prizes(num_nodes, queries, prize_mode)

    labels = [f"v{i}" for i in range(num_nodes)]
    labeled_edges = [(labels[u], labels[v], float(c)) for u, v, c in edges]
    req_label = labels[root] if root >= 0 else None
    prize_dicts = [
        {labels[i]: p for i, p in enumerate(plist) if p > 0.0}
        for plist in prize_lists
    ]

    prep_times = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        g = steinerx.Graph.from_edges(labeled_edges, nodes=labels)
        prep_times.append(time.perf_counter_ns() - t0)
        del g

    cold_times = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        g = steinerx.Graph.from_edges(labeled_edges, nodes=labels)
        forest, obj = solve_steinerx(
            steinerx, exp, g, prize_dicts[0], req_label, num_trees, pruning
        )
        cold_times.append(time.perf_counter_ns() - t0)
        del forest, g

    graph = steinerx.Graph.from_edges(labeled_edges, nodes=labels)
    timings = []
    total_ns = 0
    q0_info = None
    for i in range(warmups + samples):
        q = i % queries
        t0 = time.perf_counter_ns()
        forest, obj = solve_steinerx(
            steinerx, exp, graph, prize_dicts[q], req_label, num_trees, pruning
        )
        elapsed = time.perf_counter_ns() - t0
        if i >= warmups:
            timings.append(elapsed)
            total_ns += elapsed
            if q == 0 and q0_info is None:
                nodes = set(forest.nodes)
                q0_info = {
                    "node_count": len(nodes),
                    "edge_count": int(len(forest.edge_indices)),
                    "component_count": int(forest.num_components),
                    "has_required_node": True if req_label is None else (req_label in nodes),
                    "objective": float(obj),
                }
        del forest

    return {
        "graph_prep_median_ns": statistics.median(prep_times),
        "cold_median_ns": statistics.median(cold_times),
        "median_ns": statistics.median(timings),
        "p95_ns": p95(timings),
        "repeated_throughput_qps": (samples * 1e9 / total_ns) if total_ns > 0 else 0.0,
        "peak_rss_kb": peak_rss_kb(),
        **q0_info,
    }


def count_components(verts, sel_edges, edge_arr):
    parent = {int(v): int(v) for v in verts}
    if not parent:
        return 0

    def find(x):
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


def bench_pcst_fast_python(pcst_fast, np, spec, pruning):
    name, side, queries, warmups, samples, root, num_trees, prize_mode = spec
    num_nodes, edges = build_grid(side)
    prize_lists = build_prizes(num_nodes, queries, prize_mode)
    edge_arr = np.asarray([(u, v) for u, v, _ in edges], dtype=np.int64)
    cost_arr = np.asarray([c for _, _, c in edges], dtype=np.float64)
    prize_arrs = [np.asarray(p, dtype=np.float64) for p in prize_lists]
    pcst_pruning = "strong" if pruning == "strong" else "gw"
    pcst_num_clusters = 1 if root >= 0 else num_trees

    timings = []
    total_ns = 0
    q0_info = None
    for i in range(warmups + samples):
        q = i % queries
        t0 = time.perf_counter_ns()
        verts, sel_edges = pcst_fast.pcst_fast(
            edge_arr, prize_arrs[q], cost_arr, root, pcst_num_clusters, pcst_pruning, 0
        )
        elapsed = time.perf_counter_ns() - t0
        if i >= warmups:
            timings.append(elapsed)
            total_ns += elapsed
            if q == 0 and q0_info is None:
                vset = set(int(v) for v in verts)
                edge_cost = sum(float(cost_arr[int(e)]) for e in sel_edges)
                missed_prize = sum(
                    float(prize_arrs[0][v]) for v in range(num_nodes) if v not in vset
                )
                q0_info = {
                    "node_count": len(verts),
                    "edge_count": len(sel_edges),
                    "component_count": count_components(verts, sel_edges, edge_arr),
                    "has_required_node": True if root < 0 else (root in vset),
                    "objective": edge_cost + missed_prize,
                }

    return {
        "median_ns": statistics.median(timings),
        "p95_ns": p95(timings),
        "repeated_throughput_qps": (samples * 1e9 / total_ns) if total_ns > 0 else 0.0,
        "peak_rss_kb": peak_rss_kb(),
        **q0_info,
    }


def run_worker(workload_name, pruning, backend):
    output = subprocess.check_output(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-json",
            "--worker-workload",
            workload_name,
            "--worker-backend",
            backend,
            "--pruning",
            pruning,
        ],
        text=True,
    )
    return json.loads(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=PROJECT_DIR.parent / "pcst_fast")
    parser.add_argument("--pruning", choices=("strong", "gw", "both"), default="strong")
    parser.add_argument("--worker-json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-workload", type=str, help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-backend",
        choices=("numpy", "labeled", "pcst_fast"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.worker_json:
        if args.pruning not in ("strong", "gw"):
            raise SystemExit("--worker-json requires --pruning to be 'strong' or 'gw'")
        spec = next((s for s in WORKLOAD_SPECS if s[0] == args.worker_workload), None)
        if spec is None:
            raise SystemExit(f"Unknown workload: {args.worker_workload}")
        if args.worker_backend == "numpy":
            import numpy as np
            import steinerx
            from steinerx import experimental as exp

            result = bench_numpy_path(steinerx, exp, np, spec, args.pruning)
        elif args.worker_backend == "labeled":
            import steinerx
            from steinerx import experimental as exp

            result = bench_labeled_path(steinerx, exp, spec, args.pruning)
        elif args.worker_backend == "pcst_fast":
            import numpy as np
            import pcst_fast as pcst_fast_py

            result = bench_pcst_fast_python(pcst_fast_py, np, spec, args.pruning)
        else:
            raise SystemExit(f"Unknown backend: {args.worker_backend}")
        print(json.dumps(result))
        return

    try:
        import numpy as np
        import steinerx  # noqa: F401
        from steinerx import experimental as exp  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"Missing required Python package ({exc}). "
            "Install steinerx wheel and numpy before running compare_python.py."
        )

    try:
        import pcst_fast as pcst_fast_py  # noqa: F401
        comparison_mode = "python_binding"
        fallback_reason = None
    except ImportError as exc:
        pcst_fast_py = None
        comparison_mode = "native_cpp_fallback"
        fallback_reason = f"pcst_fast Python binding not importable ({exc}); using native C++ driver"

    compiler = os.environ.get("CXX", "c++")
    metadata = {
        "python": sys.version.splitlines()[0],
        "numpy": np.__version__,
        "host": platform.platform(),
        "comparison_mode": comparison_mode,
        "pcst_fast_commit": REFERENCE_COMMIT,
    }
    if fallback_reason is not None:
        metadata["fallback_reason"] = fallback_reason
        metadata["cxx"] = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        metadata["cxx_flags"] = COMPILER_FLAGS

    modes = ["strong", "gw"] if args.pruning == "both" else [args.pruning]

    def run_all(cpp_bin):
        for pruning in modes:
            for spec in WORKLOAD_SPECS:
                name = spec[0]
                np_res = run_worker(name, pruning, "numpy")
                lbl_res = run_worker(name, pruning, "labeled")
                if pcst_fast_py is not None:
                    ref_res = run_worker(name, pruning, "pcst_fast")
                else:
                    wl = format_workload(spec, pruning)
                    row = run_driver([str(cpp_bin), "--pruning", pruning, "--format", "csv"], wl["payload"])
                    ref_res = {
                        "median_ns": int(row["median_ns"]),
                        "p95_ns": int(row["p95_ns"]),
                        "repeated_throughput_qps": float(row["repeated_throughput_qps"]),
                        "peak_rss_kb": int(row["peak_rss_kb"]),
                        "node_count": int(row["node_count"]),
                        "edge_count": int(row["edge_count"]),
                        "component_count": int(row["component_count"]),
                        "has_required_node": row["has_required_node"] == "true",
                        "objective": float(row["objective"]),
                    }
                print(json.dumps({
                    **metadata,
                    "workload": name,
                    "pruning": pruning,
                    "steinerx_numpy": np_res,
                    "steinerx_labeled": lbl_res,
                    "pcst_fast_ref": ref_res,
                    "speedup_numpy_vs_ref": ref_res["median_ns"] / np_res["median_ns"],
                    "speedup_labeled_vs_ref": ref_res["median_ns"] / lbl_res["median_ns"],
                    "labeled_vs_numpy_overhead": lbl_res["median_ns"] / np_res["median_ns"],
                    "objective_diff_numpy": np_res["objective"] - ref_res["objective"],
                    "objective_diff_labeled": lbl_res["objective"] - ref_res["objective"],
                }))

    if pcst_fast_py is not None:
        run_all(None)
    else:
        reference = checked_reference(args.reference)
        with tempfile.TemporaryDirectory(prefix="steinerx-py-bench-") as temp_dir:
            cpp_bin = build_cpp(reference, Path(temp_dir), compiler)
            run_all(cpp_bin)


if __name__ == "__main__":
    main()
