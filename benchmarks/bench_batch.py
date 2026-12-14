"""Permanent Stage C1 + C2 batch throughput and isolated memory benchmark.

Measures `steinerx.BatchSolver` across configurable worker counts on sparse
nontrivial and localized permutation batches in clean isolated child processes,
separating parity verification into its own process so peak RSS is never
contaminated by reference solvers.

Reports per (workload, workers):
  - Python permutation + CSR generation time (separate from native solve time)
  - Median batch solve latency, throughput (queries/sec), and speedup vs w=1
  - Phase-by-phase RSS milestones (MiB):
      * graph_rss_mib: resident memory after Graph construction + input prep
      * init_rss_mib / init_delta_mib: resident memory right after BatchSolver init
      * first_rss_mib: resident memory right after the first query (includes CSR)
      * peak_rss_mib / peak_delta_mib: peak RSS (ru_maxrss) across all solves
  - Structural nontriviality (mean selected nodes, % singleton solutions)
  - Exact selected node/edge ID and objective parity (verified in a separate process)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import ctypes.util
import json
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np

from generators import gen_graph, make_rng

import steinerx as sx


DEFAULT_WORKLOADS: dict[str, dict[str, Any]] = {
    "er_65k_nontrivial": {
        "topo": "er",
        "n": 65536,
        "k": 20,
        "scale": 0.5,
        "q": 200,
        "seed": 101,
    },
    "ba_65k_nontrivial": {
        "topo": "ba",
        "n": 65536,
        "k": 20,
        "scale": 0.5,
        "q": 200,
        "seed": 102,
    },
    "er_65k_localized": {
        "topo": "er",
        "n": 65536,
        "k": 5,
        "scale": 0.01,
        "q": 2000,
        "seed": 103,
    },
    "er_262k_standard": {
        "topo": "er",
        "n": 262144,
        "k": 5,
        "scale": 1.0,
        "q": 200,
        "seed": 104,
    },
    "er_262k_localized": {
        "topo": "er",
        "n": 262144,
        "k": 5,
        "scale": 0.01,
        "q": 2000,
        "seed": 105,
    },
    "er_262k_scattered_10k": {
        "topo": "er",
        "n": 262144,
        "k": 5,
        "scale": 0.01,
        "q": 10000,
        "seed": 106,
    },
}


def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _current_rss_mib() -> float:
    if sys.platform == "darwin":
        class _MachTaskBasicInfo(ctypes.Structure):
            _fields_ = [
                ("virtual_size", ctypes.c_uint64),
                ("resident_size", ctypes.c_uint64),
                ("resident_size_max", ctypes.c_uint64),
                ("user_time", ctypes.c_uint64),
                ("system_time", ctypes.c_uint64),
                ("policy", ctypes.c_int32),
                ("suspend_count", ctypes.c_int32),
            ]

        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        info = _MachTaskBasicInfo()
        count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
        libc.mach_task_self.restype = ctypes.c_uint32
        ret = libc.task_info(
            libc.mach_task_self(), 20, ctypes.byref(info), ctypes.byref(count)
        )
        if ret == 0:
            return info.resident_size / (1024.0 * 1024.0)
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", "r", encoding="utf-8") as fh:
                rss_pages = int(fh.read().split()[1])
            return (rss_pages * resource.getpagesize()) / (1024.0 * 1024.0)
        except OSError:
            pass
    return _peak_rss_mib()


def _generate_batch(
    topo: str,
    target_n: int,
    k: int,
    scale: float,
    q: int,
    seed: int,
    *,
    build_dicts: bool = False,
) -> tuple[
    sx.Graph,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[int, float]],
    float,
]:
    rng = make_rng(seed)
    n, endpoints, costs = gen_graph(topo, target_n, rng, avg_degree=6.0, attach=2, knn_k=6)
    num_edges = len(endpoints)
    graph = sx.Graph.from_arrays(endpoints, edge_costs=costs, num_nodes=n)
    # Release raw generation arrays before snapshotting graph_rss_mib.
    del endpoints, costs

    base_prizes = rng.uniform(25.0, 120.0, size=k) * scale
    t_gen0 = time.perf_counter()
    offsets = np.arange(0, (q + 1) * k, k, dtype=np.int64)
    nodes = np.empty(q * k, dtype=np.int64)
    values = np.tile(base_prizes, q)
    dicts: list[dict[int, float]] = []
    for i in range(q):
        chosen = rng.choice(n, size=k, replace=False)
        nodes[i * k : (i + 1) * k] = chosen
        if build_dicts:
            dicts.append(
                {int(u): float(p) for u, p in zip(chosen.tolist(), base_prizes.tolist())}
            )
    gen_ms = (time.perf_counter() - t_gen0) * 1000.0
    return graph, n, num_edges, offsets, nodes, values, dicts, gen_ms


def _run_bench_child(
    *,
    workload_name: str,
    topo: str,
    target_n: int,
    k: int,
    scale: float,
    q: int,
    seed: int,
    mode: str,
    workers: int,
    rounds: int,
) -> dict[str, Any]:
    need_dicts = mode == "py_threads"
    graph, n, m, offsets, nodes, values, dicts, gen_ms = _generate_batch(
        topo, target_n, k, scale, q, seed, build_dicts=need_dicts
    )
    graph_rss = _current_rss_mib()

    times_ms: list[float] = []
    mean_nodes = 0.0
    singleton_pct = 0.0

    if mode == "batch_csr":
        bs = sx.BatchSolver(graph, workers=workers)
        init_rss = _current_rss_mib()

        # First single query (builds lazy CSR once).
        summary = bs.prize_collecting_tree_sparse(
            offsets=offsets[:2], nodes=nodes[:k], prizes=values[:k], return_solution=False
        )
        first_rss = _current_rss_mib()

        for _ in range(rounds):
            t0 = time.perf_counter()
            summary = bs.prize_collecting_tree_sparse(
                offsets=offsets, nodes=nodes, prizes=values, return_solution=False
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_nodes = float(np.mean(summary.node_counts))
        singleton_pct = float(np.mean(summary.node_counts <= 1) * 100.0)
    elif mode == "py_threads":
        solvers = [sx.Solver(graph) for _ in range(workers)]
        init_rss = _current_rss_mib()

        _ = solvers[0].prize_collecting_tree(prizes=dicts[0], pruning="strong")
        first_rss = _current_rss_mib()

        chunk_bounds = np.linspace(0, q, workers + 1, dtype=int)

        def _worker(idx: int) -> list[int]:
            s = solvers[idx]
            lo, hi = int(chunk_bounds[idx]), int(chunk_bounds[idx + 1])
            return [
                len(s.prize_collecting_tree(prizes=dicts[j], pruning="strong").node_indices)
                for j in range(lo, hi)
            ]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            last_counts: list[int] = []
            for _ in range(rounds):
                t0 = time.perf_counter()
                futs = [pool.submit(_worker, w) for w in range(workers)]
                last_counts = [c for f in futs for c in f.result()]
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr_counts = np.asarray(last_counts, dtype=np.int64)
        mean_nodes = float(np.mean(arr_counts))
        singleton_pct = float(np.mean(arr_counts <= 1) * 100.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    steady_rss = _current_rss_mib()
    peak_rss = _peak_rss_mib()
    median_ms = float(np.median(times_ms))
    return {
        "workload": workload_name,
        "mode": mode,
        "workers": workers,
        "n": n,
        "m": m,
        "q": q,
        "k": k,
        "scale": scale,
        "gen_ms": round(gen_ms, 3),
        "solve_median_ms": round(median_ms, 3),
        "solve_qps": round(q / (median_ms / 1000.0), 1),
        "graph_rss_mib": round(graph_rss, 1),
        "init_rss_mib": round(init_rss, 1),
        "init_delta_mib": round(max(0.0, init_rss - graph_rss), 1),
        "first_rss_mib": round(first_rss, 1),
        "steady_rss_mib": round(steady_rss, 1),
        "peak_rss_mib": round(peak_rss, 1),
        "peak_delta_mib": round(max(0.0, peak_rss - graph_rss), 1),
        "mean_nodes": round(mean_nodes, 2),
        "singleton_pct": round(singleton_pct, 1),
    }


def _run_verify_child(
    *,
    topo: str,
    target_n: int,
    k: int,
    scale: float,
    q: int,
    seed: int,
    workers_list: list[int],
    verify_count: int,
) -> dict[str, Any]:
    v_n = min(verify_count, q)
    if v_n <= 0:
        return {"exact_parity": True, "checked": 0}
    graph, _, _, offsets, nodes, values, dicts, _ = _generate_batch(
        topo, target_n, k, scale, q, seed, build_dicts=True
    )
    seq = sx.Solver(graph)
    refs = [seq.prize_collecting_tree(prizes=dicts[i], pruning="strong") for i in range(v_n)]
    for w in workers_list:
        bs = sx.BatchSolver(graph, workers=w)
        sols = bs.prize_collecting_tree_sparse(
            offsets=offsets[: v_n + 1],
            nodes=nodes[: v_n * k],
            prizes=values[: v_n * k],
            return_solution=True,
        )
        summary = bs.prize_collecting_tree_sparse(
            offsets=offsets[: v_n + 1],
            nodes=nodes[: v_n * k],
            prizes=values[: v_n * k],
            return_solution=False,
        )
        for i, ref in enumerate(refs):
            if (
                sols[i].objective != ref.objective
                or not np.array_equal(sols[i].node_indices, ref.node_indices)
                or not np.array_equal(sols[i].edge_indices, ref.edge_indices)
                or summary.objectives[i] != ref.objective
                or int(summary.node_counts[i]) != len(ref.node_indices)
                or int(summary.edge_counts[i]) != len(ref.edge_indices)
            ):
                return {"exact_parity": False, "failed_workers": w, "failed_query": i}
    return {"exact_parity": True, "checked": v_n}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark BatchSolver throughput and uncontaminated phase-by-phase RSS."
    )
    parser.add_argument(
        "--workloads",
        default="er_65k_nontrivial,er_65k_localized,er_262k_standard,er_262k_localized",
        help="Comma-separated workload names (or 'all').",
    )
    parser.add_argument(
        "--workers", default="1,2,4,8", help="Comma-separated BatchSolver worker counts."
    )
    parser.add_argument("--rounds", type=int, default=3, help="Timed rounds per configuration.")
    parser.add_argument(
        "--verify",
        type=int,
        default=16,
        help="Leading queries verified for exact ID parity in a separate process.",
    )
    parser.add_argument(
        "--include-threads",
        action="store_true",
        help="Also benchmark Python ThreadPoolExecutor(4).",
    )
    parser.add_argument("--out", default="", help="Optional path to write JSON results.")
    parser.add_argument("--child-json", default="", help=argparse.SUPPRESS)
    parser.add_argument("--verify-child-json", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child_json:
        print(json.dumps(_run_bench_child(**json.loads(args.child_json))))
        return
    if args.verify_child_json:
        print(json.dumps(_run_verify_child(**json.loads(args.verify_child_json))))
        return

    workload_names = (
        list(DEFAULT_WORKLOADS.keys())
        if args.workloads.strip() == "all"
        else [w.strip() for w in args.workloads.split(",") if w.strip()]
    )
    worker_list = [int(w.strip()) for w in args.workers.split(",") if w.strip()]

    all_rows: list[dict[str, Any]] = []
    for name in workload_names:
        if name not in DEFAULT_WORKLOADS:
            raise SystemExit(
                f"Unknown workload {name!r}; available: {', '.join(DEFAULT_WORKLOADS)}"
            )
        spec = DEFAULT_WORKLOADS[name]

        # Run exact parity verification in its own separate process.
        verify_payload = {
            "topo": spec["topo"],
            "target_n": spec["n"],
            "k": spec["k"],
            "scale": spec["scale"],
            "q": spec["q"],
            "seed": spec["seed"],
            "workers_list": worker_list,
            "verify_count": args.verify,
        }
        verify_res = json.loads(
            subprocess.check_output(
                [sys.executable, __file__, "--verify-child-json", json.dumps(verify_payload)],
                text=True,
            ).strip()
        )
        exact_parity = bool(verify_res["exact_parity"])

        w_rows: list[dict[str, Any]] = []
        jobs: list[tuple[str, int]] = [("batch_csr", w) for w in worker_list]
        if args.include_threads:
            jobs.append(("py_threads", 4))

        for mode, w in jobs:
            payload = {
                "workload_name": name,
                "topo": spec["topo"],
                "target_n": spec["n"],
                "k": spec["k"],
                "scale": spec["scale"],
                "q": spec["q"],
                "seed": spec["seed"],
                "mode": mode,
                "workers": w,
                "rounds": args.rounds,
            }
            out = subprocess.check_output(
                [sys.executable, __file__, "--child-json", json.dumps(payload)],
                text=True,
            ).strip()
            row = json.loads(out)
            row["exact_parity"] = exact_parity
            w_rows.append(row)

        base_ms = next(
            (r["solve_median_ms"] for r in w_rows if r["mode"] == "batch_csr" and r["workers"] == 1),
            None,
        )
        for r in w_rows:
            r["speedup_vs_w1"] = round(base_ms / r["solve_median_ms"], 2) if base_ms else None
            all_rows.append(r)

        print(
            f"\n=== {name} (n={w_rows[0]['n']:,}, m={w_rows[0]['m']:,}, Q={spec['q']}, k={spec['k']}, scale={spec['scale']}) ==="
        )
        print(
            f"{'Mode':<11} {'W':>2} {'Gen':>6} {'Solve':>8} {'q/s':>9} {'vs1':>6} "
            f"{'Graph':>6} {'+Init':>6} {'1stQ':>6} {'Peak':>6} {'+Peak':>6} {'Nodes':>6} {'Par':>4}"
        )
        for r in w_rows:
            sp = f"{r['speedup_vs_w1']:.2f}x" if r["speedup_vs_w1"] is not None else "-"
            par = "OK" if r["exact_parity"] else "FAIL"
            print(
                f"{r['mode']:<11} {r['workers']:>2} {r['gen_ms']:>6.2f} {r['solve_median_ms']:>8.2f} "
                f"{r['solve_qps']:>9.1f} {sp:>6} {r['graph_rss_mib']:>6.1f} {r['init_delta_mib']:>6.1f} "
                f"{r['first_rss_mib']:>6.1f} {r['peak_rss_mib']:>6.1f} {r['peak_delta_mib']:>6.1f} "
                f"{r['mean_nodes']:>6.1f} {par:>4}"
            )

    if any(not r["exact_parity"] for r in all_rows):
        raise SystemExit("ERROR: exact selected-ID parity failure detected!")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(all_rows, fh, indent=2)
        print(f"\nWrote {len(all_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
