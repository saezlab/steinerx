"""Validate SteinerX solution quality and parity against pinned pcst_fast.

Runs batched comparisons across:
1. Continuous-weight graphs (perturbed benchmark grids, Erdos-Renyi,
   Barabasi-Albert hubs, 2D grids, DIMACS-style geometric and clustered-bridge
   graphs, and sparse-terminal GraphRAG regimes) where event times are
   distinct and SteinerX is checked for exact node/edge/objective parity with
   pcst_fast.
2. Discrete integer-weight graphs with heavy exact ties (unperturbed benchmark
   grids, integer BA hubs, rounded geometric graphs) where feasibility,
   strong <= gw dominance, and unbiased mean relative objective quality are
   checked.
3. Structural edge cases (disconnected graphs, parallel edges, zero-cost edges,
   all-zero prizes, singleton forests, single-vertex graphs).
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 10_000_000))

from compare_full_solve import (
    PROJECT_DIR,
    WORKLOAD_SPECS,
    build_cpp,
    build_grid,
    build_prizes,
    build_rust,
)
from run_reference import COMPILER_FLAGS, REFERENCE_COMMIT, checked_reference

EXACT_REL_TOL = 1e-9
TIED_MEAN_REL_LIMIT = 0.01  # 1.0% max mean relative drift on heavily tied integer suites
TIED_MAX_REGRESSION_LIMIT = 0.08  # 8.0% max single-case relative regression on tied suites


def format_batch(cases, pruning):
    """Format a list of graph cases in the portable multi-case text protocol."""
    lines = [str(len(cases))]
    for case in cases:
        n = case["num_nodes"]
        edges = case["edges"]
        prizes = case["prizes"]
        root = case["root"]
        num_trees = case["num_trees"]
        lines.append(
            f"{case['name']} {n} {len(edges)} 1 0 1 {root} {num_trees} {pruning}"
        )
        lines.extend(f"{u} {v} {c!r}" for u, v, c in edges)
        lines.append(" ".join(repr(p) for p in prizes))
    return "\n".join(lines) + "\n"


def run_batch(command, payload, expected_count):
    output = subprocess.check_output(command, input=payload, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    if len(rows) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} rows from {command[0]}, got {len(rows)}"
        )
    return {row["workload"]: row for row in rows}


def choose_constraint(rng, n, idx):
    mode = idx % 3
    if mode == 0:
        return -1, 1
    if mode == 1:
        return rng.randrange(n), 1
    return -1, rng.randint(2, min(6, n))


def gen_perturbed_benchmarks():
    cases = []
    for idx, spec in enumerate(WORKLOAD_SPECS):
        name, side, _, _, _, root, num_trees, prize_mode = spec
        n, edges = build_grid(side)
        pz = build_prizes(n, 1, prize_mode)[0]
        rng = random.Random(10_000 + idx)
        p_edges = [(u, v, float(c) + rng.uniform(1e-3, 5e-2)) for u, v, c in edges]
        p_pz = [
            (p + rng.uniform(1e-3, 5e-2)) if p > 0.0 else 0.0 for p in pz
        ]
        cases.append({
            "family": "perturbed_benchmarks",
            "name": f"perturbed_{name}",
            "num_nodes": n,
            "edges": p_edges,
            "prizes": p_pz,
            "root": root,
            "num_trees": num_trees,
            "exact": True,
        })
    return cases


def gen_erdos_renyi(count=30):
    rng = random.Random(20_000)
    cases = []
    for i in range(count):
        n = rng.randint(60, 360)
        avg_deg = rng.uniform(2.5, 7.5)
        m = int(n * avg_deg / 2)
        edges = []
        for _ in range(m):
            u = rng.randrange(n)
            v = rng.randrange(n)
            if u != v:
                edges.append((u, v, rng.uniform(0.5, 12.0)))
        density = rng.uniform(0.10, 0.40)
        prizes = [
            rng.uniform(0.5, 25.0) if rng.random() < density else 0.0
            for _ in range(n)
        ]
        root, num_trees = choose_constraint(rng, n, i)
        cases.append({
            "family": "erdos_renyi",
            "name": f"er_{i:02d}",
            "num_nodes": n,
            "edges": edges,
            "prizes": prizes,
            "root": root,
            "num_trees": num_trees,
            "exact": True,
        })
    return cases


def build_ba_edges(rng, n, attach, integer_weights=False):
    m0 = max(attach + 1, 3)
    edges = []
    deg_pool = []
    for u in range(m0):
        for v in range(u + 1, m0):
            w = float(rng.randint(1, 5)) if integer_weights else rng.uniform(0.5, 10.0)
            edges.append((u, v, w))
            deg_pool.extend([u, v])
    for u in range(m0, n):
        chosen = set()
        while len(chosen) < attach:
            chosen.add(rng.choice(deg_pool))
        for v in chosen:
            w = float(rng.randint(1, 5)) if integer_weights else rng.uniform(0.5, 10.0)
            edges.append((u, v, w))
            deg_pool.extend([u, v])
    return edges


def gen_barabasi_albert(count=30, integer_weights=False):
    seed = 31_000 if integer_weights else 30_000
    family = "tied_barabasi_albert" if integer_weights else "barabasi_albert"
    prefix = "ba_tied" if integer_weights else "ba"
    rng = random.Random(seed)
    cases = []
    for i in range(count):
        n = rng.randint(80, 450)
        attach = 2 if i % 2 == 0 else 3
        edges = build_ba_edges(rng, n, attach, integer_weights=integer_weights)
        density = rng.uniform(0.08, 0.35)
        if integer_weights:
            prizes = [
                float(rng.randint(1, 15)) if rng.random() < density else 0.0
                for _ in range(n)
            ]
        else:
            prizes = [
                rng.uniform(0.5, 30.0) if rng.random() < density else 0.0
                for _ in range(n)
            ]
        root, num_trees = choose_constraint(rng, n, i)
        cases.append({
            "family": family,
            "name": f"{prefix}_{i:02d}",
            "num_nodes": n,
            "edges": edges,
            "prizes": prizes,
            "root": root,
            "num_trees": num_trees,
            "exact": not integer_weights,
        })
    return cases


def gen_grid_continuous(count=24):
    rng = random.Random(40_000)
    sides = [8, 12, 16, 20, 24, 32]
    cases = []
    for i in range(count):
        side = sides[i % len(sides)]
        n = side * side
        edges = []
        for node in range(n):
            if node % side != side - 1:
                edges.append((node, node + 1, rng.uniform(0.5, 10.0)))
            if node + side < n:
                edges.append((node, node + side, rng.uniform(0.5, 10.0)))
        sparse = (i // len(sides)) % 2 == 1
        if sparse:
            prizes = [0.0] * n
            for node in rng.sample(range(n), min(12, n)):
                prizes[node] = rng.uniform(25.0, 90.0)
        else:
            prizes = [
                rng.uniform(1.0, 28.0) if rng.random() < 0.15 else 0.0
                for _ in range(n)
            ]
        root, num_trees = choose_constraint(rng, n, i)
        cases.append({
            "family": "grid_continuous",
            "name": f"grid_cont_{i:02d}",
            "num_nodes": n,
            "edges": edges,
            "prizes": prizes,
            "root": root,
            "num_trees": num_trees,
            "exact": True,
        })
    return cases


def gen_dimacs_geometric(count=24, integer_weights=False):
    """DIMACS JMP/Hand-like 2D Euclidean k-NN graphs with sparse Steiner terminals."""
    seed = 51_000 if integer_weights else 50_000
    family = "tied_dimacs_geometric" if integer_weights else "dimacs_geometric"
    prefix = "geom_tied" if integer_weights else "dimacs_geom"
    rng = random.Random(seed)
    cases = []
    for i in range(count):
        n = rng.randint(80, 320)
        k = rng.randint(4, 7)
        coords = [(rng.uniform(0.0, 100.0), rng.uniform(0.0, 100.0)) for _ in range(n)]
        seen = set()
        edges = []
        for u in range(n):
            ux, uy = coords[u]
            dists = []
            for v in range(n):
                if v == u:
                    continue
                vx, vy = coords[v]
                dists.append((math.hypot(ux - vx, uy - vy), v))
            dists.sort()
            for dist, v in dists[:k]:
                key = (u, v) if u < v else (v, u)
                if key not in seen:
                    seen.add(key)
                    w = float(max(1, round(dist / 5.0))) if integer_weights else max(0.05, dist)
                    edges.append((key[0], key[1], w))
        num_terminals = max(3, int(n * rng.uniform(0.06, 0.22)))
        prizes = [0.0] * n
        for node in rng.sample(range(n), num_terminals):
            prizes[node] = (
                float(rng.randint(2, 20))
                if integer_weights
                else rng.uniform(10.0, 120.0)
            )
        root, num_trees = choose_constraint(rng, n, i)
        cases.append({
            "family": family,
            "name": f"{prefix}_{i:02d}",
            "num_nodes": n,
            "edges": edges,
            "prizes": prizes,
            "root": root,
            "num_trees": num_trees,
            "exact": not integer_weights,
        })
    return cases


def gen_dimacs_clustered_bridges(count=24):
    """DIMACS C/D/K-like multi-community graphs with cheap clusters and costly bridges."""
    rng = random.Random(60_000)
    cases = []
    for i in range(count):
        num_clusters = rng.randint(4, 9)
        cluster_size = rng.randint(15, 45)
        n = num_clusters * cluster_size
        edges = []
        for c in range(num_clusters):
            base = c * cluster_size
            # Spanning path + random intra-cluster chords (cheap)
            for offset in range(cluster_size - 1):
                edges.append((base + offset, base + offset + 1, rng.uniform(0.5, 4.0)))
            for _ in range(cluster_size * 2):
                u = base + rng.randrange(cluster_size)
                v = base + rng.randrange(cluster_size)
                if u != v:
                    edges.append((u, v, rng.uniform(0.5, 5.0)))
        # Sparse expensive bridges between communities
        for c in range(num_clusters):
            nxt = (c + 1) % num_clusters
            for _ in range(2):
                u = c * cluster_size + rng.randrange(cluster_size)
                v = nxt * cluster_size + rng.randrange(cluster_size)
                edges.append((u, v, rng.uniform(15.0, 50.0)))
        for _ in range(num_clusters):
            c1, c2 = rng.sample(range(num_clusters), 2)
            u = c1 * cluster_size + rng.randrange(cluster_size)
            v = c2 * cluster_size + rng.randrange(cluster_size)
            edges.append((u, v, rng.uniform(20.0, 65.0)))

        prizes = [0.0] * n
        for c in range(num_clusters):
            # Vary cluster richness so some communities are pruned and others bridged
            rich = rng.random() < 0.55
            scale = rng.uniform(15.0, 55.0) if rich else rng.uniform(0.5, 6.0)
            for offset in range(cluster_size):
                if rng.random() < 0.25:
                    prizes[c * cluster_size + offset] = rng.uniform(0.3 * scale, scale)
        root, num_trees = choose_constraint(rng, n, i)
        cases.append({
            "family": "dimacs_clustered_bridges",
            "name": f"dimacs_bridge_{i:02d}",
            "num_nodes": n,
            "edges": edges,
            "prizes": prizes,
            "root": root,
            "num_trees": num_trees,
            "exact": True,
        })
    return cases


def gen_sparse_graphrag(count=12):
    """Large sparse scale-free graphs with 5-15 high-prize terminals."""
    rng = random.Random(70_000)
    cases = []
    for i in range(count):
        n = rng.choice([1000, 1500, 2000])
        edges = build_ba_edges(rng, n, attach=2, integer_weights=False)
        prizes = [0.0] * n
        k_terms = rng.randint(5, 15)
        for node in rng.sample(range(n), k_terms):
            prizes[node] = rng.uniform(20.0, 120.0)
        root, num_trees = choose_constraint(rng, n, i)
        cases.append({
            "family": "dimacs_sparse_graphrag",
            "name": f"sparse_rag_{i:02d}",
            "num_nodes": n,
            "edges": edges,
            "prizes": prizes,
            "root": root,
            "num_trees": num_trees,
            "exact": True,
        })
    return cases


def gen_edge_cases():
    """Structural edge cases: disconnected, parallel edges, zero costs, singletons."""
    return [
        {
            "family": "edge_cases",
            "name": "edge_single_node_unrooted",
            "num_nodes": 1,
            "edges": [],
            "prizes": [3.5],
            "root": -1,
            "num_trees": 1,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_single_node_rooted",
            "num_nodes": 1,
            "edges": [],
            "prizes": [0.0],
            "root": 0,
            "num_trees": 1,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_all_zero_prizes_unrooted",
            "num_nodes": 5,
            "edges": [(0, 1, 1.3), (1, 2, 2.7), (2, 3, 0.9), (3, 4, 4.1)],
            "prizes": [0.0, 0.0, 0.0, 0.0, 0.0],
            "root": -1,
            "num_trees": 1,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_all_zero_prizes_rooted",
            "num_nodes": 5,
            "edges": [(0, 1, 1.3), (1, 2, 2.7), (2, 3, 0.9), (3, 4, 4.1)],
            "prizes": [0.0, 0.0, 0.0, 0.0, 0.0],
            "root": 3,
            "num_trees": 1,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_singleton_forest",
            "num_nodes": 6,
            "edges": [(0, 1, 1.2), (1, 2, 2.3), (3, 4, 0.8)],
            "prizes": [4.1, 2.2, 5.3, 1.4, 3.5, 6.6],
            "root": -1,
            "num_trees": 6,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_disconnected_forest",
            "num_nodes": 8,
            "edges": [(0, 1, 1.15), (1, 2, 2.35), (3, 4, 0.85), (4, 5, 1.95), (6, 7, 3.05)],
            "prizes": [4.2, 0.0, 5.1, 3.7, 0.0, 4.9, 1.2, 6.4],
            "root": -1,
            "num_trees": 3,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_disconnected_rooted_isolated",
            "num_nodes": 5,
            "edges": [(1, 2, 1.25), (2, 3, 0.75), (3, 4, 2.15)],
            "prizes": [0.0, 5.4, 1.1, 6.2, 4.8],
            "root": 0,
            "num_trees": 1,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_parallel_distinct_costs",
            "num_nodes": 4,
            "edges": [
                (0, 1, 5.12),
                (0, 1, 1.37),
                (1, 2, 4.88),
                (1, 2, 0.91),
                (2, 3, 2.43),
            ],
            "prizes": [6.1, 0.2, 3.4, 7.8],
            "root": -1,
            "num_trees": 1,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_zero_cost_mixed",
            "num_nodes": 6,
            "edges": [
                (0, 1, 0.0),
                (1, 2, 2.31),
                (2, 3, 0.0),
                (3, 4, 4.77),
                (4, 5, 1.19),
                (0, 5, 6.53),
            ],
            "prizes": [3.11, 0.0, 4.22, 0.55, 2.89, 5.14],
            "root": -1,
            "num_trees": 1,
            "exact": True,
        },
        {
            "family": "edge_cases",
            "name": "edge_self_loops",
            "num_nodes": 5,
            "edges": [
                (0, 0, 0.5),
                (1, 1, 0.0),
                (0, 1, 1.73),
                (1, 2, 2.41),
                (2, 2, 3.1),
                (2, 3, 0.89),
                (3, 4, 4.12),
            ],
            "prizes": [4.3, 0.0, 5.1, 2.7, 6.2],
            "root": -1,
            "num_trees": 1,
            "exact": True,
        },
    ]


def gen_tied_benchmarks():
    cases = []
    for spec in WORKLOAD_SPECS:
        name, side, _, _, _, root, num_trees, prize_mode = spec
        n, edges = build_grid(side)
        pz = build_prizes(n, 1, prize_mode)[0]
        cases.append({
            "family": "tied_benchmarks",
            "name": f"tied_{name}",
            "num_nodes": n,
            "edges": [(u, v, float(c)) for u, v, c in edges],
            "prizes": pz,
            "root": root,
            "num_trees": num_trees,
            "exact": False,
        })
    return cases


def build_all_cases():
    return (
        gen_perturbed_benchmarks()
        + gen_erdos_renyi()
        + gen_barabasi_albert(integer_weights=False)
        + gen_grid_continuous()
        + gen_dimacs_geometric(integer_weights=False)
        + gen_dimacs_clustered_bridges()
        + gen_sparse_graphrag()
        + gen_edge_cases()
        + gen_tied_benchmarks()
        + gen_barabasi_albert(integer_weights=True)
        + gen_dimacs_geometric(integer_weights=True)
    )


def _parse_id_list(raw):
    text = raw.strip()
    if not text:
        return []
    return [int(tok) for tok in text.split(";")]


def check_feasibility(row, case, backend, pruning):
    nc = int(row["node_count"])
    ec = int(row["edge_count"])
    cc = int(row["component_count"])
    has_req = row["has_required_node"] == "true"
    obj = float(row["objective"])
    expected_cc = 1 if case["root"] >= 0 else case["num_trees"]
    if not math.isfinite(obj) or obj < 0.0:
        return f"{backend} {case['name']} ({pruning}): invalid objective {obj}"
    if cc != expected_cc:
        return (
            f"{backend} {case['name']} ({pruning}): "
            f"component_count={cc}, expected {expected_cc}"
        )
    if not has_req:
        return f"{backend} {case['name']} ({pruning}): missing required node {case['root']}"

    # Independently reconstruct the selected subgraph from emitted node/edge IDs.
    try:
        nodes = _parse_id_list(row["node_ids"])
        edges = _parse_id_list(row["edge_ids"])
    except (KeyError, ValueError) as exc:
        return f"{backend} {case['name']} ({pruning}): malformed emitted IDs ({exc})"

    if len(nodes) != nc or len(edges) != ec:
        return (
            f"{backend} {case['name']} ({pruning}): "
            f"emitted ID counts ({len(nodes)}n/{len(edges)}e) != reported ({nc}n/{ec}e)"
        )

    num_nodes = case["num_nodes"]
    graph_edges = case["edges"]
    num_edges = len(graph_edges)

    node_set = set()
    for node in nodes:
        if node < 0 or node >= num_nodes:
            return f"{backend} {case['name']} ({pruning}): out-of-range node ID {node}"
        if node in node_set:
            return f"{backend} {case['name']} ({pruning}): duplicate node ID {node}"
        node_set.add(node)

    if case["root"] >= 0 and case["root"] not in node_set:
        return (
            f"{backend} {case['name']} ({pruning}): "
            f"required node {case['root']} absent from emitted node_ids"
        )

    edge_set = set()
    parent = {node: node for node in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    actual_components = len(nodes)
    selected_edge_costs = []
    for edge_id in edges:
        if edge_id < 0 or edge_id >= num_edges:
            return f"{backend} {case['name']} ({pruning}): out-of-range edge ID {edge_id}"
        if edge_id in edge_set:
            return f"{backend} {case['name']} ({pruning}): duplicate edge ID {edge_id}"
        edge_set.add(edge_id)

        u, v, cost = graph_edges[edge_id]
        if u not in node_set or v not in node_set:
            return (
                f"{backend} {case['name']} ({pruning}): "
                f"edge {edge_id} endpoints ({u}, {v}) not in emitted node_ids"
            )
        ru = find(u)
        rv = find(v)
        if ru == rv:
            return (
                f"{backend} {case['name']} ({pruning}): "
                f"cycle detected at edge {edge_id} ({u}, {v})"
            )
        parent[ru] = rv
        actual_components -= 1
        selected_edge_costs.append(cost)

    if actual_components != expected_cc:
        return (
            f"{backend} {case['name']} ({pruning}): "
            f"reconstructed component count={actual_components}, expected {expected_cc}"
        )

    omitted_prizes = [
        prize for idx, prize in enumerate(case["prizes"]) if idx not in node_set
    ]
    recomputed_obj = math.fsum(selected_edge_costs) + math.fsum(omitted_prizes)
    obj_tol = EXACT_REL_TOL * max(abs(recomputed_obj), 1.0)
    if abs(obj - recomputed_obj) > obj_tol:
        return (
            f"{backend} {case['name']} ({pruning}): "
            f"reported objective {obj:.12g} != recomputed {recomputed_obj:.12g}"
        )

    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=PROJECT_DIR.parent / "pcst_fast")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    args = parser.parse_args()

    try:
        reference = checked_reference(args.reference)
    except ValueError as error:
        parser.error(str(error))

    compiler = os.environ.get("CXX", "c++")
    cases = build_all_cases()

    with tempfile.TemporaryDirectory(prefix="steinerx-parity-") as temp_dir:
        directory = Path(temp_dir)
        cpp_bin = build_cpp(reference, directory, compiler)
        rust_bin = build_rust(directory / "target")

        results_by_mode = {}
        for pruning in ("strong", "gw"):
            payload = format_batch(cases, pruning)
            cpp_rows = run_batch(
                [str(cpp_bin), "--pruning", pruning, "--format", "csv", "--emit-ids"],
                payload,
                len(cases),
            )
            rs_rows = run_batch(
                [str(rust_bin), "--bench", "--pruning", pruning, "--emit-ids"],
                payload,
                len(cases),
            )
            solver_rows = run_batch(
                [str(rust_bin), "--bench", "--pruning", pruning, "--emit-ids", "--solver"],
                payload,
                len(cases),
            )
            results_by_mode[pruning] = (cpp_rows, rs_rows, solver_rows)

    failures = []
    family_stats = {}

    for case in cases:
        fam = case["family"]
        stats = family_stats.setdefault(
            fam,
            {
                "exact_regime": case["exact"],
                "cases": 0,
                "exact_matches": 0,
                "obj_matches": 0,
                "steinerx_better": 0,
                "pcst_fast_better": 0,
                "rel_diffs": [],
            },
        )
        name = case["name"]

        # Verify strong <= gw dominance for SteinerX on every instance
        rs_strong_obj = float(results_by_mode["strong"][1][name]["objective"])
        rs_gw_obj = float(results_by_mode["gw"][1][name]["objective"])
        if rs_strong_obj > rs_gw_obj + EXACT_REL_TOL * max(abs(rs_gw_obj), 1.0):
            failures.append(
                f"{name}: SteinerX strong ({rs_strong_obj}) > gw ({rs_gw_obj})"
            )

        for pruning in ("strong", "gw"):
            cpp_row = results_by_mode[pruning][0][name]
            rs_row = results_by_mode[pruning][1][name]
            solver_row = results_by_mode[pruning][2][name]

            for backend, row in (
                ("pcst_fast", cpp_row),
                ("steinerx", rs_row),
                ("steinerx_solver", solver_row),
            ):
                err = check_feasibility(row, case, backend, pruning)
                if err is not None:
                    failures.append(err)

            # Assert reusable Solver matches stateless SteinerX identically on EVERY case (440/440).
            if (
                solver_row["node_ids"] != rs_row["node_ids"]
                or solver_row["edge_ids"] != rs_row["edge_ids"]
                or solver_row["objective"] != rs_row["objective"]
            ):
                failures.append(
                    f"SOLVER MISMATCH {name} ({pruning}): "
                    f"stateless={rs_row['objective']} ({rs_row['node_count']}n/{rs_row['edge_count']}e) "
                    f"vs solver={solver_row['objective']} ({solver_row['node_count']}n/{solver_row['edge_count']}e)"
                )

            c_obj = float(cpp_row["objective"])
            r_obj = float(rs_row["objective"])
            tol = EXACT_REL_TOL * max(abs(c_obj), 1.0)
            same_obj = abs(r_obj - c_obj) <= tol
            same_counts = (
                cpp_row["node_count"] == rs_row["node_count"]
                and cpp_row["edge_count"] == rs_row["edge_count"]
            )
            same_ids = (
                cpp_row["node_ids"] == rs_row["node_ids"]
                and cpp_row["edge_ids"] == rs_row["edge_ids"]
            )
            rel_diff = (r_obj - c_obj) / max(abs(c_obj), 1.0)

            stats["cases"] += 1
            stats["rel_diffs"].append(rel_diff)
            if same_obj:
                stats["obj_matches"] += 1
            elif r_obj < c_obj:
                stats["steinerx_better"] += 1
            else:
                stats["pcst_fast_better"] += 1

            if same_obj and same_counts and same_ids:
                stats["exact_matches"] += 1
            elif case["exact"]:
                id_note = "" if same_ids else " [selected node/edge IDs differ]"
                failures.append(
                    f"EXACT MISMATCH {name} ({pruning}): "
                    f"pcst_fast={c_obj:.12g} ({cpp_row['node_count']}n/{cpp_row['edge_count']}e) "
                    f"vs steinerx={r_obj:.12g} ({rs_row['node_count']}n/{rs_row['edge_count']}e), "
                    f"diff={r_obj - c_obj:+.3e}{id_note}"
                )

    summary_rows = []
    for fam, stats in family_stats.items():
        mean_rel = statistics.mean(stats["rel_diffs"])
        max_abs_rel = max(abs(x) for x in stats["rel_diffs"])
        max_pos_rel = max(0.0, max(stats["rel_diffs"]))
        if not stats["exact_regime"]:
            if abs(mean_rel) > TIED_MEAN_REL_LIMIT:
                failures.append(
                    f"TIED QUALITY DRIFT in {fam}: mean_rel_diff={mean_rel * 100:+.4f}% "
                    f"exceeds ±{TIED_MEAN_REL_LIMIT * 100:.2f}%"
                )
            if max_pos_rel > TIED_MAX_REGRESSION_LIMIT:
                failures.append(
                    f"TIED CASE REGRESSION in {fam}: max_pos_rel_diff={max_pos_rel * 100:+.4f}% "
                    f"exceeds +{TIED_MAX_REGRESSION_LIMIT * 100:.2f}%"
                )
        mean_pct = round(mean_rel * 100.0, 6) + 0.0
        max_abs_pct = round(max_abs_rel * 100.0, 6) + 0.0
        max_pos_pct = round(max_pos_rel * 100.0, 6) + 0.0
        summary_rows.append({
            "family": fam,
            "regime": "exact" if stats["exact_regime"] else "tied",
            "cases": stats["cases"],
            "exact_matches": stats["exact_matches"],
            "obj_matches": stats["obj_matches"],
            "steinerx_better": stats["steinerx_better"],
            "pcst_fast_better": stats["pcst_fast_better"],
            "mean_rel_diff_pct": mean_pct,
            "max_abs_rel_diff_pct": max_abs_pct,
            "max_pos_rel_diff_pct": max_pos_pct,
        })

    report = {
        "pcst_fast_commit": REFERENCE_COMMIT,
        "cxx": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        "cxx_flags": COMPILER_FLAGS,
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "host": platform.platform(),
        "total_cases": sum(r["cases"] for r in summary_rows),
        "exact_cases": sum(r["cases"] for r in summary_rows if r["regime"] == "exact"),
        "exact_matches": sum(r["exact_matches"] for r in summary_rows if r["regime"] == "exact"),
        "tied_cases": sum(r["cases"] for r in summary_rows if r["regime"] == "tied"),
        "families": summary_rows,
        "failures": failures,
        "passed": len(failures) == 0,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Parity validation vs pcst_fast {REFERENCE_COMMIT[:8]} "
            f"({report['total_cases']} total cases = "
            f"{report['exact_cases']} exact + {report['tied_cases']} tied)"
        )
        print(
            f"{'Family':26s} {'Regime':6s} {'Exact':9s} {'ObjTie':9s} {'SX<Ref':7s} {'Ref<SX':7s} "
            f"{'MeanDiff':10s} {'Max+Diff':10s} {'Max|Diff|':10s}"
        )
        print("-" * 103)
        for r in summary_rows:
            exact_str = f"{r['exact_matches']}/{r['cases']}"
            obj_str = f"{r['obj_matches']}/{r['cases']}"
            print(
                f"{r['family']:26s} {r['regime']:6s} {exact_str:9s} {obj_str:9s} "
                f"{r['steinerx_better']:7d} {r['pcst_fast_better']:7d} "
                f"{r['mean_rel_diff_pct']:+9.4f}% {r['max_pos_rel_diff_pct']:+9.4f}% "
                f"{r['max_abs_rel_diff_pct']:9.4f}%"
            )
        if failures:
            print(f"\nFAILED ({len(failures)} issues):")
            for err in failures[:20]:
                print(f"  - {err}")
        else:
            print(
                f"\nPASSED: {report['exact_matches']}/{report['exact_cases']} exact-regime "
                f"cases matched pcst_fast identically; all {report['tied_cases']} tied-regime "
                f"cases feasible and within ±{TIED_MEAN_REL_LIMIT * 100:.1f}% mean / "
                f"+{TIED_MAX_REGRESSION_LIMIT * 100:.1f}% max single-case relative diff."
            )

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
