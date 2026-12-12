"""Build and measure the pinned pcst_fast solver on deterministic inputs."""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path


REFERENCE_COMMIT = "25ab31a245b2278848b5a8814924cdb3039b4279"
BENCHMARK_DIR = Path(__file__).resolve().parent
COMPILER_FLAGS = ["-std=c++11", "-O3", "-DNDEBUG"]


def grid_input(side, queries, warmups, samples):
    """Return the solver dimensions and a portable text input for native drivers."""
    num_nodes = side * side
    edges = []
    for node in range(num_nodes):
        if node % side != side - 1:
            edges.append((node, node + 1, 1 + node % 7))
        if node + side < num_nodes:
            edges.append((node, node + side, 1 + (3 * node) % 7))

    lines = [f"{num_nodes} {len(edges)} {queries} {warmups} {samples}"]
    lines.extend(f"{u} {v} {cost}" for u, v, cost in edges)
    for query in range(queries):
        prizes = (
            str(15 + (node + query) % 13) if (node + 19 * query) % 29 == 0 else "0"
            for node in range(num_nodes)
        )
        lines.append(" ".join(prizes))
    return num_nodes, len(edges), "\n".join(lines) + "\n"


def checked_reference(path):
    reference = path.resolve()

    def reference_git(*command):
        return subprocess.check_output(
            ["git", "-C", str(reference), *command], text=True
        ).strip()

    if not (reference / "src" / "pcst_fast.cc").is_file():
        raise ValueError(f"pcst_fast source checkout not found at {reference}")
    if reference_git("rev-parse", "HEAD") != REFERENCE_COMMIT:
        raise ValueError(f"the reference checkout must be at {REFERENCE_COMMIT}")
    if reference_git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("the reference checkout has changes to tracked files")
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=BENCHMARK_DIR.parent.parent / "pcst_fast"
    )
    args = parser.parse_args()
    try:
        reference = checked_reference(args.reference)
    except ValueError as error:
        parser.error(str(error))

    compiler = os.environ.get("CXX", "c++")
    compiler_version = subprocess.check_output([compiler, "--version"], text=True)
    metadata = {
        "backend": "pcst_fast",
        "commit": REFERENCE_COMMIT,
        "compiler": compiler_version.splitlines()[0],
        "compiler_flags": COMPILER_FLAGS,
        "host": platform.platform(),
        "pruning": "gw",
        "num_trees": 1,
    }
    workloads = [
        ("small_grid", 16, 1, 4, 25),
        ("large_grid", 128, 1, 3, 15),
        ("repeated_queries", 48, 8, 8, 32),
    ]
    with tempfile.TemporaryDirectory(prefix="steinerx-bench-") as temp_dir:
        binary = Path(temp_dir) / "pcst_fast_bench"
        subprocess.run(
            [
                compiler,
                *COMPILER_FLAGS,
                "-I", str(reference / "src"),
                str(BENCHMARK_DIR / "pcst_fast_driver.cc"),
                str(reference / "src" / "pcst_fast.cc"),
                "-o", str(binary),
            ],
            check=True,
        )
        for name, side, queries, warmups, samples in workloads:
            num_nodes, num_edges, workload = grid_input(side, queries, warmups, samples)
            output = subprocess.check_output([str(binary)], input=workload, text=True)
            times = [int(line) for line in output.splitlines()]
            if len(times) != samples:
                raise RuntimeError(f"{name} returned {len(times)} timings, expected {samples}")
            print(json.dumps({
                **metadata,
                "workload": name,
                "nodes": num_nodes,
                "edges": num_edges,
                "prize_vectors": queries,
                "warmups": warmups,
                "median_ns": statistics.median(times),
                "p95_ns": sorted(times)[math.ceil(0.95 * len(times)) - 1],
                "samples_ns": times,
            }))


if __name__ == "__main__":
    main()
