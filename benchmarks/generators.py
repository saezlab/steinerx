"""Deterministic vectorized graph/prize generators and binary fixture I/O.

All generators accept a NumPy ``np.random.Generator`` (seeded with ``PCG64``)
and return compact NumPy arrays suitable for both native binary fixtures
(``SXBENCH1``) and Python API benchmarks:

- ``endpoints``: contiguous ``uint32`` array of shape ``(m, 2)``
- ``costs``: contiguous ``float64`` array of shape ``(m,)``
- ``prizes``: contiguous ``float64`` array of shape ``(q, n)``
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

BINARY_MAGIC = b"SXBENCH1"
PRUNING_TO_CODE = {"strong": 0, "gw": 1}
CODE_TO_PRUNING = {0: "strong", 1: "gw"}


def make_rng(seed: int) -> np.random.Generator:
    """Create a deterministic PCG64 generator."""
    return np.random.Generator(np.random.PCG64(seed))


def _dedup_undirected_edges(
    u: np.ndarray,
    v: np.ndarray,
    num_nodes: int,
    extra: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Drop self-loops and deduplicate undirected edges in canonical order."""
    mask = u != v
    u = u[mask].astype(np.int64, copy=False)
    v = v[mask].astype(np.int64, copy=False)
    if extra is not None:
        extra = extra[mask]

    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    keys = lo * np.int64(num_nodes) + hi
    _, first_idx = np.unique(keys, return_index=True)
    # Sort indices so edge ordering stays deterministic relative to draw order.
    first_idx.sort()

    endpoints = np.empty((len(first_idx), 2), dtype=np.uint32)
    endpoints[:, 0] = lo[first_idx].astype(np.uint32)
    endpoints[:, 1] = hi[first_idx].astype(np.uint32)
    if extra is not None:
        return endpoints, extra[first_idx]
    return endpoints, None


def gen_grid(
    num_nodes: int,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Generate a 2D square (or near-square) grid with continuous edge weights."""
    side = int(round(num_nodes ** 0.5))
    rows = side
    cols = max(1, int(round(num_nodes / rows)))
    n = rows * cols

    idx = np.arange(n, dtype=np.uint32).reshape(rows, cols)
    h_u = idx[:, :-1].ravel()
    h_v = idx[:, 1:].ravel()
    v_u = idx[:-1, :].ravel()
    v_v = idx[1:, :].ravel()

    u = np.concatenate([h_u, v_u])
    v = np.concatenate([h_v, v_v])
    endpoints = np.column_stack([u, v]).astype(np.uint32, copy=False)
    costs = rng.uniform(0.5, 10.0, size=len(endpoints)).astype(np.float64)
    return n, endpoints, costs


def gen_erdos_renyi(
    num_nodes: int,
    avg_degree: float,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Generate a simple undirected Erdos-Renyi graph with target average degree."""
    max_edges = num_nodes * (num_nodes - 1) // 2
    target_m = min(max_edges, max(1, int(round(num_nodes * avg_degree / 2.0))))

    collected_u: list[np.ndarray] = []
    collected_v: list[np.ndarray] = []
    endpoints = np.empty((0, 2), dtype=np.uint32)

    draw = max(int(target_m * 1.15) + 64, target_m + 32)
    while len(endpoints) < target_m:
        u = rng.integers(0, num_nodes, size=draw, dtype=np.int64)
        v = rng.integers(0, num_nodes, size=draw, dtype=np.int64)
        collected_u.append(u)
        collected_v.append(v)
        all_u = np.concatenate(collected_u)
        all_v = np.concatenate(collected_v)
        endpoints, _ = _dedup_undirected_edges(all_u, all_v, num_nodes)
        draw = max((target_m - len(endpoints)) * 2 + 64, 256)

    endpoints = np.ascontiguousarray(endpoints[:target_m], dtype=np.uint32)
    costs = rng.uniform(0.5, 12.0, size=len(endpoints)).astype(np.float64)
    return num_nodes, endpoints, costs


def gen_barabasi_albert(
    num_nodes: int,
    attach: int,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Generate a scale-free Barabasi-Albert hub graph in O(n * attach) time."""
    if attach < 1 or attach >= num_nodes:
        raise ValueError(f"attach={attach} must satisfy 1 <= attach < num_nodes={num_nodes}")

    m0 = max(attach + 1, 3)
    num_init_edges = m0 * (m0 - 1) // 2
    total_edges = num_init_edges + (num_nodes - m0) * attach

    endpoints = np.empty((total_edges, 2), dtype=np.uint32)
    # Stub array storing endpoints of every edge added so far (exact degree weighting).
    stubs = [0] * (2 * total_edges)
    stub_len = 0
    edge_idx = 0

    for u in range(m0):
        for v in range(u + 1, m0):
            endpoints[edge_idx, 0] = u
            endpoints[edge_idx, 1] = v
            edge_idx += 1
            stubs[stub_len] = u
            stubs[stub_len + 1] = v
            stub_len += 2

    # Pre-draw uniform floats in bulk to minimize NumPy/Python boundary calls.
    budget = (num_nodes - m0) * (attach * 2 + 4)
    rand_pool = rng.random(budget)
    r_pos = 0

    for u in range(m0, num_nodes):
        chosen: set[int] = set()
        while len(chosen) < attach:
            if r_pos >= budget:
                rand_pool = rng.random(budget)
                r_pos = 0
            target = stubs[int(rand_pool[r_pos] * stub_len)]
            r_pos += 1
            chosen.add(target)

        for v in chosen:
            endpoints[edge_idx, 0] = v
            endpoints[edge_idx, 1] = u
            edge_idx += 1
            stubs[stub_len] = v
            stubs[stub_len + 1] = u
            stub_len += 2

    costs = rng.uniform(0.5, 10.0, size=total_edges).astype(np.float64)
    return num_nodes, endpoints, costs


def gen_geometric_knn(
    num_nodes: int,
    k: int,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Generate a DIMACS-style 2D Euclidean k-NN graph with continuous distances."""
    coords = rng.uniform(0.0, 100.0, size=(num_nodes, 2))
    k_eff = min(k, num_nodes - 1)

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(coords)
        dists, nbrs = tree.query(coords, k=k_eff + 1)
        src = np.repeat(np.arange(num_nodes, dtype=np.int64), k_eff)
        dst = nbrs[:, 1:].ravel().astype(np.int64, copy=False)
        edge_dists = dists[:, 1:].ravel().astype(np.float64, copy=False)
    except ImportError:
        # Pure-NumPy fallback (quadratic; suitable for modest n if scipy is absent).
        if num_nodes > 4096:
            raise RuntimeError(
                "scipy is required for gen_geometric_knn with num_nodes > 4096; "
                "install the 'bench' optional dependencies or run inside `pixi run -e bench`."
            )
        diff = coords[:, None, :] - coords[None, :, :]
        dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
        np.fill_diagonal(dist_mat, np.inf)
        nbrs = np.argpartition(dist_mat, k_eff, axis=1)[:, :k_eff]
        rows = np.arange(num_nodes, dtype=np.int64)[:, None]
        edge_dists = dist_mat[rows, nbrs].ravel()
        src = np.repeat(np.arange(num_nodes, dtype=np.int64), k_eff)
        dst = nbrs.ravel().astype(np.int64, copy=False)

    endpoints, unique_dists = _dedup_undirected_edges(src, dst, num_nodes, extra=edge_dists)
    assert unique_dists is not None
    costs = np.maximum(0.05, unique_dists).astype(np.float64, copy=False)
    return num_nodes, endpoints, costs


def gen_clustered_bridges(
    num_nodes: int,
    num_communities: int,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Generate cheap intra-community clusters joined by costly sparse bridges."""
    comm = max(2, min(num_communities, num_nodes // 4))
    comm_size = num_nodes // comm
    n = comm * comm_size

    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []

    for c in range(comm):
        base = c * comm_size
        # Spanning path inside each community
        path_u = np.arange(base, base + comm_size - 1, dtype=np.int64)
        path_v = path_u + 1
        u_parts.append(path_u)
        v_parts.append(path_v)
        c_parts.append(rng.uniform(0.5, 4.0, size=len(path_u)))

        # Random intra-community chords
        chords = comm_size * 2
        cu = base + rng.integers(0, comm_size, size=chords, dtype=np.int64)
        cv = base + rng.integers(0, comm_size, size=chords, dtype=np.int64)
        u_parts.append(cu)
        v_parts.append(cv)
        c_parts.append(rng.uniform(0.5, 5.0, size=chords))

    # Ring + random inter-community bridges (expensive)
    ring_u = []
    ring_v = []
    for c in range(comm):
        nxt = (c + 1) % comm
        for _ in range(3):
            ring_u.append(c * comm_size + int(rng.integers(0, comm_size)))
            ring_v.append(nxt * comm_size + int(rng.integers(0, comm_size)))
    for _ in range(comm * 2):
        c1, c2 = rng.choice(comm, size=2, replace=False)
        ring_u.append(int(c1) * comm_size + int(rng.integers(0, comm_size)))
        ring_v.append(int(c2) * comm_size + int(rng.integers(0, comm_size)))

    bu = np.asarray(ring_u, dtype=np.int64)
    bv = np.asarray(ring_v, dtype=np.int64)
    u_parts.append(bu)
    v_parts.append(bv)
    c_parts.append(rng.uniform(18.0, 60.0, size=len(bu)))

    all_u = np.concatenate(u_parts)
    all_v = np.concatenate(v_parts)
    all_c = np.concatenate(c_parts)
    endpoints, costs = _dedup_undirected_edges(all_u, all_v, n, extra=all_c)
    assert costs is not None
    return n, endpoints, costs.astype(np.float64, copy=False)


def gen_graph(
    topology: str,
    num_nodes: int,
    rng: np.random.Generator,
    *,
    avg_degree: float = 6.0,
    attach: int = 2,
    knn_k: int = 6,
    num_communities: int = 16,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Dispatch graph generation by topology name."""
    if topology == "grid":
        return gen_grid(num_nodes, rng)
    if topology == "er":
        return gen_erdos_renyi(num_nodes, avg_degree, rng)
    if topology == "ba":
        return gen_barabasi_albert(num_nodes, attach, rng)
    if topology == "geometric":
        return gen_geometric_knn(num_nodes, knn_k, rng)
    if topology == "clustered":
        return gen_clustered_bridges(num_nodes, num_communities, rng)
    raise ValueError(f"Unknown topology: {topology}")


def gen_prizes(
    num_nodes: int,
    num_queries: int,
    rng: np.random.Generator,
    *,
    mode: str = "dense",
    density: float = 0.15,
    terminal_count: int | None = None,
) -> np.ndarray:
    """Generate continuous positive prize vectors of shape ``(num_queries, num_nodes)``."""
    prizes = np.zeros((num_queries, num_nodes), dtype=np.float64)
    if mode == "dense":
        for q in range(num_queries):
            mask = rng.random(num_nodes) < density
            count = int(mask.sum())
            if count == 0:
                mask[int(rng.integers(0, num_nodes))] = True
                count = 1
            prizes[q, mask] = rng.uniform(1.0, 28.0, size=count)
    elif mode == "sparse":
        k = min(num_nodes, max(1, int(terminal_count or 10)))
        for q in range(num_queries):
            chosen = rng.choice(num_nodes, size=k, replace=False)
            prizes[q, chosen] = rng.uniform(25.0, 120.0, size=k)
    else:
        raise ValueError(f"Unknown prize mode: {mode}")
    return prizes


def write_binary_fixture(path: Path, cases: list[dict[str, Any]]) -> None:
    """Serialize one or more benchmark cases into compact ``SXBENCH1`` binary format."""
    with open(path, "wb") as fh:
        fh.write(BINARY_MAGIC)
        fh.write(struct.pack("<I", len(cases)))
        for case in cases:
            name_bytes = case["name"].encode("utf-8")
            endpoints = np.ascontiguousarray(case["endpoints"], dtype="<u4")
            costs = np.ascontiguousarray(case["costs"], dtype="<f8")
            prizes = np.ascontiguousarray(case["prizes"], dtype="<f8")
            if endpoints.ndim != 2 or endpoints.shape[1] != 2:
                raise ValueError("endpoints must have shape (m, 2)")
            if costs.ndim != 1 or len(costs) != len(endpoints):
                raise ValueError("costs length must match endpoints")
            if prizes.ndim != 2 or prizes.shape[1] != case["num_nodes"]:
                raise ValueError("prizes must have shape (q, num_nodes)")

            pruning_code = PRUNING_TO_CODE[case["pruning"]]
            fh.write(struct.pack("<I", len(name_bytes)))
            fh.write(name_bytes)
            fh.write(
                struct.pack(
                    "<IIIIIiII",
                    int(case["num_nodes"]),
                    int(len(endpoints)),
                    int(prizes.shape[0]),
                    int(case["warmups"]),
                    int(case["samples"]),
                    int(case["root"]),
                    int(case["num_trees"]),
                    int(pruning_code),
                )
            )
            fh.write(endpoints.tobytes())
            fh.write(costs.tobytes())
            fh.write(prizes.tobytes())


def read_binary_fixture(path: Path) -> list[dict[str, Any]]:
    """Deserialize an ``SXBENCH1`` binary fixture into NumPy-backed case dicts."""
    cases: list[dict[str, Any]] = []
    with open(path, "rb") as fh:
        magic = fh.read(8)
        if magic != BINARY_MAGIC:
            raise ValueError(f"Invalid binary fixture magic in {path}: {magic!r}")
        (num_cases,) = struct.unpack("<I", fh.read(4))
        for _ in range(num_cases):
            (name_len,) = struct.unpack("<I", fh.read(4))
            name = fh.read(name_len).decode("utf-8")
            (
                num_nodes,
                num_edges,
                num_queries,
                warmups,
                samples,
                root,
                num_trees,
                pruning_code,
            ) = struct.unpack("<IIIIIiII", fh.read(32))
            ep_bytes = fh.read(num_edges * 8)
            endpoints = np.frombuffer(ep_bytes, dtype="<u4").reshape(num_edges, 2).copy()
            cost_bytes = fh.read(num_edges * 8)
            costs = np.frombuffer(cost_bytes, dtype="<f8").copy()
            prize_bytes = fh.read(num_queries * num_nodes * 8)
            prizes = (
                np.frombuffer(prize_bytes, dtype="<f8")
                .reshape(num_queries, num_nodes)
                .copy()
            )
            cases.append({
                "name": name,
                "num_nodes": num_nodes,
                "num_edges": num_edges,
                "num_queries": num_queries,
                "warmups": warmups,
                "samples": samples,
                "root": root,
                "num_trees": num_trees,
                "pruning": CODE_TO_PRUNING[pruning_code],
                "endpoints": endpoints,
                "costs": costs,
                "prizes": prizes,
            })
    return cases
