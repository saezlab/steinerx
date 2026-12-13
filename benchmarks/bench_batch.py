"""Permanent Stage C1 + C2 batch throughput and isolated memory benchmark.

Measures `steinerx.BatchSolver` across configurable worker counts on sparse
nontrivial and localized permutation batches, reporting:
  - Python permutation + CSR generation time (separate from native solve time)
  - Median batch solve latency, throughput (queries/sec), and speedup vs w=1
  - Isolated subprocess peak RSS (MiB) per worker count
  - Structural nontriviality (mean selected nodes, % singleton solutions)
  - Exact selected node/edge ID and objective parity against sequential `Solver`

Optionally compares against Python `ThreadPoolExecutor` (`--include-threads`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
}


def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _generate_batch(
    topo: str,
    target_n: int,
    k: int,
    scale: float,
    q: int,
    seed: int,
) -> tuple[sx.Graph, int, int, np.ndarray, np.ndarray, np.ndarray, list[dict[int, float]], float]:
    rng = make_rng(seed)
    n, endpoints, costs = gen_graph(topo, target_n, rng, avg_degree=6.0, attach=2, knn_k=6)
    graph = sx.Graph.from_arrays(endpoints, edge_costs=costs, num_nodes=n)

    base_prizes = rng.uniform(25.0, 120.0, size=k) * scale
    t_gen0 = time.perf_counter()
    offsets = np.arange(0, (q + 1) * k, k, dtype=np.int64)
    nodes = np.empty(q * k, dtype=np.int64)
    values = np.tile(base_prizes, q)
    dicts: list[dict[int, float]] = []
    for i in range(q):
        chosen = rng.choice(n, size=k, replace=False)
        nodes[i * k : (i + 1) * k] = chosen
        dicts.append({int(u): float(p) for u, p in zip(chosen.tolist(), base_prizes.tolist())})
    gen_ms = (time.perf_counter() - t_gen0) * 1000.0
    return graph, n, len(endpoints), offsets, nodes, values, dicts, gen_ms


def _run_child(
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
    verify_count: int,
) -> dict[str, Any]:
    graph, n, m, offsets, nodes, values, dicts, gen_ms = _generate_batch(
        topo, target_n, k, scale, q, seed
    )

    times_ms: list[float] = []
    mean_nodes = 0.0
    singleton_pct = 0.0
    exact_parity = True

    if mode == "batch_csr":
        bs = sx.BatchSolver(graph, workers=workers)
        # Warmup once so lazy CSR is built before steady-state timing.
        summary = bs.prize_collecting_tree_sparse(
            offsets=offsets[:2], nodes=nodes[:k], prizes=values[:k], return_solution=False
        )
        for _ in range(rounds):
            t0 = time.perf_counter()
            summary = bs.prize_collecting_tree_sparse(
                offsets=offsets, nodes=nodes, prizes=values, return_solution=False
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_nodes = float(np.mean(summary.node_counts))
        singleton_pct = float(np.mean(summary.node_counts <= 1) * 100.0)

        if verify_count > 0:
            v_n = min(verify_count, q)
            sols = bs.prize_collecting_tree_sparse(
                offsets=offsets[: v_n + 1],
                nodes=nodes[: v_n * k],
                prizes=values[: v_n * k],
                return_solution=True,
            )
            seq = sx.Solver(graph)
            for i in range(v_n):
                ref = seq.prize_collecting_tree(prizes=dicts[i], pruning="strong")
                if (
                    sols[i].objective != ref.objective
                    or not np.array_equal(sols[i].node_indices, ref.node_indices)
                    or not np.array_equal(sols[i].edge_indices, ref.edge_indices)
                    or summary.objectives[i] != ref.objective
                    or int(summary.node_counts[i]) != len(ref.node_indices)
                    or int(summary.edge_counts[i]) != len(ref.edge_indices)
                ):
                    exact_parity = False
                    break
    elif mode == "py_threads":
        solvers = [sx.Solver(graph) for _ in range(workers)]
        # Warmup lazy CSR once.
        _ = solvers[0].prize_collecting_tree(prizes=dicts[0], pruning="strong")
        chunk_bounds = np.linspace(0, q, workers + 1, dtype=int)

        def _worker(idx: int) -> list[int]:
            s = solvers[idx]
            lo, hi = int(chunk_bounds[idx]), int(chunk_bounds[idx + 1])
            return [len(s.prize_collecting_tree(prizes=dicts[j], pruning="strong").node_indices) for j in range(lo, hi)]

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
        "peak_rss_mib": round(_peak_rss_mib(), 1),
        "mean_nodes": round(mean_nodes, 2),
        "singleton_pct": round(singleton_pct, 1),
        "exact_parity": exact_parity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BatchSolver throughput and isolated peak RSS.")
    parser.add_argument(
        "--workloads",
        default="er_65k_nontrivial,er_65k_localized,er_262k_standard,er_262k_localized",
        help="Comma-separated workload names (or 'all').",
    )
    parser.add_argument("--workers", default="1,2,4,8", help="Comma-separated BatchSolver worker counts.")
    parser.add_argument("--rounds", type=int, default=3, help="Timed rounds per configuration.")
    parser.add_argument("--verify", type=int, default=16, help="Leading queries verified for exact ID parity.")
    parser.add_argument("--include-threads", action="store_true", help="Also benchmark Python ThreadPoolExecutor(4).")
    parser.add_argument("--out", default="", help="Optional path to write JSON results.")
    parser.add_argument("--child-json", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child_json:
        cfg = json.loads(args.child_json)
        print(json.dumps(_run_child(**cfg)))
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
            raise SystemExit(f"Unknown workload {name!r}; available: {', '.join(DEFAULT_WORKLOADS)}")
        spec = DEFAULT_WORKLOADS[name]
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
                "verify_count": args.verify,
            }
            out = subprocess.check_output(
                [sys.executable, __file__, "--child-json", json.dumps(payload)],
                text=True,
            ).strip()
            row = json.loads(out)
            w_rows.append(row)

        base_ms = next((r["solve_median_ms"] for r in w_rows if r["mode"] == "batch_csr" and r["workers"] == 1), None)
        for r in w_rows:
            r["speedup_vs_w1"] = round(base_ms / r["solve_median_ms"], 2) if base_ms else None
            all_rows.append(r)

        print(
            f"\n=== {name} (n={w_rows[0]['n']:,}, m={w_rows[0]['m']:,}, Q={spec['q']}, k={spec['k']}, scale={spec['scale']}) ==="
        )
        print(
            f"{'Mode':<12} {'W':>2} {'Gen(ms)':>8} {'Solve(ms)':>10} {'q/s':>10} {'vs w=1':>7} {'RSS(MiB)':>9} {'Nodes':>7} {'Sing%':>6} {'Parity':>6}"
        )
        for r in w_rows:
            sp = f"{r['speedup_vs_w1']:.2f}x" if r["speedup_vs_w1"] is not None else "-"
            par = "OK" if r["exact_parity"] else "FAIL"
            print(
                f"{r['mode']:<12} {r['workers']:>2} {r['gen_ms']:>8.2f} {r['solve_median_ms']:>10.2f} "
                f"{r['solve_qps']:>10.1f} {sp:>7} {r['peak_rss_mib']:>9.1f} {r['mean_nodes']:>7.2f} {r['singleton_pct']:>6.1f} {par:>6}"
            )

    if any(not r["exact_parity"] for r in all_rows):
        raise SystemExit("ERROR: exact selected-ID parity failure detected!")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(all_rows, fh, indent=2)
        print(f"\nWrote {len(all_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
