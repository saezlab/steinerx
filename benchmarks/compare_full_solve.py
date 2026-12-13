"""Compare full SteinerX and pcst_fast solves on identical deterministic workloads."""

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

from run_reference import BENCHMARK_DIR, COMPILER_FLAGS, REFERENCE_COMMIT, checked_reference


PROJECT_DIR = BENCHMARK_DIR.parent
DEFAULT_RUNS = 7

# (name, side, queries, warmups, samples, root, num_trees, prize_mode)
WORKLOAD_SPECS = [
    ("small_grid", 16, 1, 5, 31, -1, 1, "dense"),
    ("large_grid", 128, 1, 3, 15, -1, 1, "dense"),
    ("repeated_queries", 48, 8, 8, 32, -1, 1, "dense"),
    ("sparse_prizes", 128, 8, 8, 32, -1, 1, "sparse"),
    ("rooted_grid", 64, 1, 5, 21, 0, 1, "dense"),
    ("forest_grid", 64, 1, 5, 21, -1, 4, "dense"),
]


def build_grid(side):
    """Build a deterministic weighted grid graph matching run_reference.py."""
    num_nodes = side * side
    edges = []
    for node in range(num_nodes):
        if node % side != side - 1:
            edges.append((node, node + 1, 1 + node % 7))
        if node + side < num_nodes:
            edges.append((node, node + side, 1 + (3 * node) % 7))
    return num_nodes, edges


def build_prizes(num_nodes, queries, prize_mode):
    """Build deterministic prize vectors for dense or sparse terminal regimes."""
    vectors = []
    if prize_mode == "dense":
        for query in range(queries):
            vectors.append([
                float(15 + (node + query) % 13) if (node + 19 * query) % 29 == 0 else 0.0
                for node in range(num_nodes)
            ])
    elif prize_mode == "sparse":
        stride = max(1, num_nodes // 10)
        for query in range(queries):
            prizes = [0.0] * num_nodes
            for k in range(10):
                node = (query * 1571 + k * stride + 37 * k * k) % num_nodes
                prizes[node] = float(50 + (k * 17 + query * 13) % 50)
            vectors.append(prizes)
    else:
        raise ValueError(f"Unknown prize mode: {prize_mode}")
    return vectors


def format_workload(spec, pruning):
    """Format a single workload case in the portable text protocol."""
    name, side, queries, warmups, samples, root, num_trees, prize_mode = spec
    num_nodes, edges = build_grid(side)
    prize_vectors = build_prizes(num_nodes, queries, prize_mode)
    lines = [
        "1",
        f"{name} {num_nodes} {len(edges)} {queries} {warmups} {samples} {root} {num_trees} {pruning}",
    ]
    lines.extend(f"{u} {v} {cost}" for u, v, cost in edges)
    for prizes in prize_vectors:
        lines.append(" ".join(str(int(p)) if p.is_integer() else repr(p) for p in prizes))
    nonzero = sum(1 for p in prize_vectors[0] if p > 0.0)
    return {
        "name": name,
        "nodes": num_nodes,
        "edges": len(edges),
        "prize_vectors": queries,
        "nonzero_prizes_q0": nonzero,
        "root": root,
        "num_trees": num_trees,
        "warmups": warmups,
        "samples": samples,
        "payload": "\n".join(lines) + "\n",
    }


def build_cpp(reference, directory, compiler):
    binary = directory / "full_solve_cpp_driver"
    subprocess.run(
        [
            compiler,
            *COMPILER_FLAGS,
            "-I", str(reference / "src"),
            str(BENCHMARK_DIR / "full_solve_cpp_driver.cc"),
            str(reference / "src" / "pcst_fast.cc"),
            "-o", str(binary),
        ],
        check=True,
    )
    return binary


def build_rust(target_dir):
    messages = subprocess.check_output(
        [
            "cargo", "bench", "--locked", "--no-run", "--bench", "full_solve",
            "--target-dir", str(target_dir), "--message-format=json",
        ],
        cwd=PROJECT_DIR,
        text=True,
    )
    for line in messages.splitlines():
        message = json.loads(line)
        if message.get("reason") == "compiler-artifact":
            if message["target"]["name"] == "full_solve" and message["executable"]:
                return message["executable"]
    raise RuntimeError("Cargo did not report the full_solve benchmark executable")


def run_driver(command, payload):
    output = subprocess.check_output(command, input=payload, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    if len(rows) != 1:
        raise RuntimeError(f"Expected 1 row from {command[0]}, got {len(rows)}")
    return rows[0]


def summarize_backend(runs, is_rust=False):
    medians = [int(r["median_ns"]) for r in runs]
    p95s = [int(r["p95_ns"]) for r in runs]
    qps = [float(r["repeated_throughput_qps"]) for r in runs]
    rss = [int(r["peak_rss_kb"]) for r in runs]
    first = runs[0]
    summary = {
        "median_ns": statistics.median(medians),
        "median_p95_ns": statistics.median(p95s),
        "median_throughput_qps": statistics.median(qps),
        "max_peak_rss_kb": max(rss),
        "node_count": int(first["node_count"]),
        "edge_count": int(first["edge_count"]),
        "component_count": int(first["component_count"]),
        "has_required_node": first["has_required_node"] == "true",
        "objective": float(first["objective"]),
        "run_medians_ns": medians,
    }
    if is_rust and "graph_prep_ns" in first:
        summary["graph_prep_median_ns"] = statistics.median(int(r["graph_prep_ns"]) for r in runs)
    if is_rust and "cold_median_ns" in first:
        summary["cold_median_ns"] = statistics.median(int(r["cold_median_ns"]) for r in runs)
    return summary


def run_mode(pruning, cpp_bin, rust_bin, runs, metadata):
    workloads = [format_workload(spec, pruning) for spec in WORKLOAD_SPECS]
    results = []
    for wl in workloads:
        name = wl["name"]
        payload = wl["payload"]
        backends = {"pcst_fast": [str(cpp_bin), "--pruning", pruning, "--format", "csv"]}
        if rust_bin is not None:
            backends["steinerx"] = [str(rust_bin), "--bench", "--pruning", pruning]

        measurements = {backend: [] for backend in backends}
        order_base = list(backends.keys())
        for iteration in range(runs):
            order = order_base if iteration % 2 == 0 else list(reversed(order_base))
            for backend in order:
                row = run_driver(backends[backend], payload)
                if row["workload"] != name:
                    raise RuntimeError(f"{backend} returned workload {row['workload']}, expected {name}")
                measurements[backend].append(row)

        entry = {
            **metadata,
            "workload": name,
            "pruning": pruning,
            "nodes": wl["nodes"],
            "edges": wl["edges"],
            "prize_vectors": wl["prize_vectors"],
            "nonzero_prizes_q0": wl["nonzero_prizes_q0"],
            "root": wl["root"],
            "num_trees": wl["num_trees"],
            "warmups": wl["warmups"],
            "samples": wl["samples"],
            "runs": runs,
        }
        for backend, backend_runs in measurements.items():
            entry[backend] = summarize_backend(backend_runs, is_rust=(backend == "steinerx"))

        if rust_bin is not None:
            cpp_obj = entry["pcst_fast"]["objective"]
            rs_obj = entry["steinerx"]["objective"]
            entry["objective_diff"] = rs_obj - cpp_obj
            entry["objective_exact_match"] = rs_obj == cpp_obj
            entry["speedup"] = entry["pcst_fast"]["median_ns"] / entry["steinerx"]["median_ns"]
            if "cold_median_ns" in entry["steinerx"]:
                entry["cold_speedup"] = (
                    entry["pcst_fast"]["median_ns"] / entry["steinerx"]["cold_median_ns"]
                )
        results.append(entry)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=PROJECT_DIR.parent / "pcst_fast")
    parser.add_argument("--pruning", choices=("strong", "gw", "both"), default="both")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--cpp-only", action="store_true", help="Benchmark only the C++ reference")
    args = parser.parse_args()

    try:
        reference = checked_reference(args.reference)
    except ValueError as error:
        parser.error(str(error))

    compiler = os.environ.get("CXX", "c++")
    metadata = {
        "pcst_fast_commit": REFERENCE_COMMIT,
        "cxx": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "cxx_flags": COMPILER_FLAGS,
        "host": platform.platform(),
    }
    if not args.cpp_only:
        metadata["rustc"] = subprocess.check_output(["rustc", "--version"], text=True).strip()

    modes = ["strong", "gw"] if args.pruning == "both" else [args.pruning]
    with tempfile.TemporaryDirectory(prefix="steinerx-full-bench-") as temp_dir:
        directory = Path(temp_dir)
        cpp_bin = build_cpp(reference, directory, compiler)
        rust_bin = None if args.cpp_only else build_rust(directory / "target")
        for mode in modes:
            for entry in run_mode(mode, cpp_bin, rust_bin, args.runs, metadata):
                print(json.dumps(entry))


if __name__ == "__main__":
    main()
