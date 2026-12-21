"""Deterministic vectorized graph/prize generators and binary fixture I/O.

All generators accept a NumPy ``np.random.Generator`` (seeded with ``PCG64``)
and return compact NumPy arrays suitable for both native binary fixtures
(``SXBENCH1``) and Python API benchmarks:

- ``endpoints``: contiguous ``uint32`` array of shape ``(m, 2)``
- ``costs``: contiguous ``float64`` array of shape ``(m,)``
- ``prizes``: contiguous ``float64`` array of shape ``(q, n)``
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


# ---------------------------------------------------------------------------
# Directed biological PKN & adversarial graph generators
# ---------------------------------------------------------------------------

DIRECTED_TOPOLOGIES = (
    "bio_bowtie_pkn",
    "bio_signaling_modules",
    "bio_hybrid_ppi_grn",
    "directed_grid",
    "shared_hub_trap",
)

WEIGHT_REGIMES = ("continuous", "tiered", "zero_mixed")


@dataclass
class DirectedBenchmarkGraph:
    """Compact reproducible directed benchmark graph with biological metadata."""

    topology: str
    weight_regime: str
    num_nodes: int
    endpoints: np.ndarray  # uint32 (m, 2)
    costs: np.ndarray  # float64 (m,)
    root_pool: np.ndarray  # int64 candidate upstream roots (receptors / hubs)
    readout_pool: np.ndarray  # int64 downstream readout nodes (TFs / targets)
    sink_pool: np.ndarray  # int64 sink nodes suitable for orientation="in"
    module_ids: np.ndarray  # int32 (n,) pathway/module membership (-1 if none)
    tier_ids: np.ndarray  # int8 (n,) 0=receptor/src, 1=core, 2=tf/hub, 3=target


def _dedup_directed_arcs(
    u: np.ndarray,
    v: np.ndarray,
    num_nodes: int,
    extra: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Drop self-loops and deduplicate ordered directed arcs ``(u, v)``."""
    mask = u != v
    u = u[mask].astype(np.int64, copy=False)
    v = v[mask].astype(np.int64, copy=False)
    if extra is not None:
        extra = extra[mask]

    keys = u * np.int64(num_nodes) + v
    _, first_idx = np.unique(keys, return_index=True)
    first_idx.sort()

    endpoints = np.empty((len(first_idx), 2), dtype=np.uint32)
    endpoints[:, 0] = u[first_idx].astype(np.uint32)
    endpoints[:, 1] = v[first_idx].astype(np.uint32)
    if extra is not None:
        return endpoints, extra[first_idx]
    return endpoints, None


def _assign_arc_costs(
    n_arcs: int,
    rng: np.random.Generator,
    weight_regime: str = "continuous",
    scale: float = 1.0,
) -> np.ndarray:
    """Assign non-negative arc costs under continuous, tiered, or zero-mixed regimes."""
    if n_arcs == 0:
        return np.empty(0, dtype=np.float64)
    if weight_regime == "continuous":
        return np.round(rng.uniform(0.5, 5.0, size=n_arcs) * scale, 4).astype(np.float64)
    if weight_regime == "tiered":
        # OmniPath-like discrete confidence tiers: high-confidence (0.5) to low (4.0)
        tiers = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float64) * scale
        probs = np.array([0.20, 0.40, 0.25, 0.15])
        return rng.choice(tiers, size=n_arcs, p=probs).astype(np.float64)
    if weight_regime == "zero_mixed":
        # ~12% zero-cost complex/binding arcs + heavy-tailed log-uniform signaling costs
        costs = np.exp(rng.uniform(np.log(0.1), np.log(15.0), size=n_arcs)) * scale
        zero_mask = rng.random(n_arcs) < 0.12
        costs[zero_mask] = 0.0
        return np.round(costs, 4).astype(np.float64)
    raise ValueError(f"Unknown weight_regime: {weight_regime!r}")


def _zipf_probs(size: int, alpha: float) -> np.ndarray:
    """Normalized power-law selection probabilities over ``size`` ranked nodes."""
    ranks = np.arange(1, size + 1, dtype=np.float64)
    w = np.power(ranks, -alpha)
    return w / w.sum()


def gen_bio_bowtie_pkn(
    num_nodes: int,
    rng: np.random.Generator,
    *,
    weight_regime: str = "continuous",
) -> DirectedBenchmarkGraph:
    """Generate a realistic OmniPath + CollecTRI bowtie biological PKN.

    Four tiers:
      - Tier 0 (Receptors / Ligands, ~8%): upstream sources feeding into core.
      - Tier 1 (Signaling Core, ~27%): modular kinase/adaptor core with
        power-law hubs, short 2-4 feedback loops, crosstalk, and ~15%
        bidirectional PPI complex pairs (giant SCC core).
      - Tier 2 (Transcription Factors, ~10%): convergent integrators from core.
      - Tier 3 (Target Genes, ~55%): DAG-like scale-free TF regulon fan-out
        (high TF out-degree, mostly leaf target genes).
    """
    n = max(32, int(num_nodes))
    n_rec = max(4, int(round(0.08 * n)))
    n_core = max(10, int(round(0.27 * n)))
    n_tf = max(4, int(round(0.10 * n)))
    n_tgt = n - (n_rec + n_core + n_tf)
    if n_tgt < 8:
        n_tgt = 8
        n_core = max(8, n - n_rec - n_tf - n_tgt)

    rec_nodes = np.arange(0, n_rec, dtype=np.int64)
    core_nodes = np.arange(n_rec, n_rec + n_core, dtype=np.int64)
    tf_nodes = np.arange(n_rec + n_core, n_rec + n_core + n_tf, dtype=np.int64)
    tgt_nodes = np.arange(n_rec + n_core + n_tf, n, dtype=np.int64)

    tier_ids = np.empty(n, dtype=np.int8)
    tier_ids[rec_nodes] = 0
    tier_ids[core_nodes] = 1
    tier_ids[tf_nodes] = 2
    tier_ids[tgt_nodes] = 3

    num_modules = max(3, min(24, n_core // 12))
    module_ids = np.full(n, -1, dtype=np.int32)
    module_ids[rec_nodes] = (np.arange(n_rec) % num_modules).astype(np.int32)
    module_ids[core_nodes] = (np.arange(n_core) % num_modules).astype(np.int32)
    module_ids[tf_nodes] = (np.arange(n_tf) % num_modules).astype(np.int32)

    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []

    core_hub_p = _zipf_probs(n_core, 0.85)
    tf_hub_p = _zipf_probs(n_tf, 0.90)

    # 1. Receptors -> Core (preferentially hitting pathway core hubs)
    rec_out = 4
    ru = np.repeat(rec_nodes, rec_out)
    rv = rng.choice(core_nodes, size=len(ru), replace=True, p=core_hub_p)
    u_parts.append(ru)
    v_parts.append(rv)
    c_parts.append(_assign_arc_costs(len(ru), rng, weight_regime, scale=1.0))

    # 2. Signaling Core: strongly connected modular hubs + feedback + PPI pairs
    # Connect a sparse backbone ring across core nodes so core hubs form a real SCC.
    perm_core = rng.permutation(core_nodes)
    ring_u = perm_core
    ring_v = np.roll(perm_core, -1)
    u_parts.append(ring_u)
    v_parts.append(ring_v)
    c_parts.append(_assign_arc_costs(len(ring_u), rng, weight_regime, scale=1.2))

    # Scale-free directed signaling arcs inside core (~5.5 arcs per core node)
    n_core_arcs = n_core * 5
    cu = rng.choice(core_nodes, size=n_core_arcs, replace=True, p=core_hub_p)
    # 70% intra-module signaling, 30% inter-module crosstalk
    cv = rng.choice(core_nodes, size=n_core_arcs, replace=True, p=core_hub_p)
    # Make ~15% of core interactions bidirectional (PPI complexes/scaffolds)
    bidir_k = max(1, int(0.15 * n_core_arcs))
    u_parts.extend([cu, cv[:bidir_k]])
    v_parts.extend([cv, cu[:bidir_k]])
    core_costs = _assign_arc_costs(n_core_arcs, rng, weight_regime, scale=0.85)
    c_parts.extend([core_costs, _assign_arc_costs(bidir_k, rng, weight_regime, scale=0.85)])

    # 3. Core -> TFs (integrator convergence: each TF receives 4..8 core inputs)
    tf_in = 5
    tv = np.repeat(tf_nodes, tf_in)
    tu = rng.choice(core_nodes, size=len(tv), replace=True, p=core_hub_p)
    u_parts.append(tu)
    v_parts.append(tv)
    c_parts.append(_assign_arc_costs(len(tv), rng, weight_regime, scale=1.0))

    # Sparse TF -> TF co-regulation (modest feedback among TFs)
    n_tf_cross = max(2, n_tf * 2)
    tf_u = rng.choice(tf_nodes, size=n_tf_cross, replace=True, p=tf_hub_p)
    tf_v = rng.choice(tf_nodes, size=n_tf_cross, replace=True)
    u_parts.append(tf_u)
    v_parts.append(tf_v)
    c_parts.append(_assign_arc_costs(n_tf_cross, rng, weight_regime, scale=1.1))

    # 4. TFs -> Target Genes (scale-free TF regulon fan-out; ~3.0 regulators/target)
    # Guarantee every target gene has >=1 TF regulator, then add combinatorial TF edges.
    reg1_u = rng.choice(tf_nodes, size=n_tgt, replace=True, p=tf_hub_p)
    module_ids[tgt_nodes] = module_ids[reg1_u]
    u_parts.append(reg1_u)
    v_parts.append(tgt_nodes)
    c_parts.append(_assign_arc_costs(n_tgt, rng, weight_regime, scale=0.9))

    extra_reg = n_tgt * 2
    reg_u = rng.choice(tf_nodes, size=extra_reg, replace=True, p=tf_hub_p)
    reg_v = rng.choice(tgt_nodes, size=extra_reg, replace=True)
    u_parts.append(reg_u)
    v_parts.append(reg_v)
    c_parts.append(_assign_arc_costs(extra_reg, rng, weight_regime, scale=1.1))

    # ~4% weak feedback from target genes back to receptors/core (autocrine loops)
    n_auto = max(1, int(0.04 * n_tgt))
    au = rng.choice(tgt_nodes, size=n_auto, replace=False)
    av = rng.choice(core_nodes, size=n_auto, replace=True, p=core_hub_p)
    u_parts.append(au)
    v_parts.append(av)
    c_parts.append(_assign_arc_costs(n_auto, rng, weight_regime, scale=2.0))

    endpoints, costs = _dedup_directed_arcs(
        np.concatenate(u_parts),
        np.concatenate(v_parts),
        n,
        extra=np.concatenate(c_parts),
    )
    assert costs is not None

    # Readout pool: TFs + target genes; Sink pool: TFs & top target hubs
    readout_pool = np.concatenate([tf_nodes, tgt_nodes])
    return DirectedBenchmarkGraph(
        topology="bio_bowtie_pkn",
        weight_regime=weight_regime,
        num_nodes=n,
        endpoints=endpoints,
        costs=costs.astype(np.float64, copy=False),
        root_pool=rec_nodes,
        readout_pool=readout_pool,
        sink_pool=tf_nodes,
        module_ids=module_ids,
        tier_ids=tier_ids,
    )


def gen_bio_signaling_modules(
    num_nodes: int,
    rng: np.random.Generator,
    *,
    num_modules: int | None = None,
    weight_regime: str = "continuous",
) -> DirectedBenchmarkGraph:
    """Generate parallel Reactome/SIGNOR signaling pathway cascades with crosstalk.

    Each module has 4 layers (receptors -> adaptors -> kinases -> TFs) with
    internal convergent hubs, short feedback arcs, and sparse inter-module
    crosstalk bridges. Ideal for testing causal-diamond localization, decoy
    pruning across inactive pathways, and unrooted hub discovery.
    """
    n = max(40, int(num_nodes))
    c_mod = (
        max(3, int(num_modules))
        if num_modules is not None
        else max(4, min(32, n // 25))
    )
    mod_size = n // c_mod
    n = c_mod * mod_size

    tier_ids = np.empty(n, dtype=np.int8)
    module_ids = np.empty(n, dtype=np.int32)
    root_list: list[np.ndarray] = []
    readout_list: list[np.ndarray] = []
    sink_list: list[np.ndarray] = []

    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []

    mod_layers: list[list[np.ndarray]] = []
    for m in range(c_mod):
        base = m * mod_size
        l0 = max(1, int(round(0.10 * mod_size)))
        l1 = max(2, int(round(0.25 * mod_size)))
        l2 = max(2, int(round(0.30 * mod_size)))
        l3 = mod_size - (l0 + l1 + l2)
        if l3 < 2:
            l3 = 2
            l2 = max(2, mod_size - l0 - l1 - l3)
        cuts = [base, base + l0, base + l0 + l1, base + l0 + l1 + l2, base + mod_size]
        layers = [np.arange(cuts[i], cuts[i + 1], dtype=np.int64) for i in range(4)]
        mod_layers.append(layers)

        module_ids[base : base + mod_size] = m
        for ti, arr in enumerate(layers):
            tier_ids[arr] = ti
        root_list.append(layers[0])
        readout_list.append(layers[3])
        sink_list.append(layers[3])

        # Intra-module forward signaling cascade (l0 -> l1 -> l2 -> l3)
        for li in range(3):
            src_l, dst_l = layers[li], layers[li + 1]
            # Every node in dst_l gets 2..3 parents from src_l (hub-biased)
            p_src = _zipf_probs(len(src_l), 0.7)
            k_in = min(len(src_l), 3)
            dv = np.repeat(dst_l, k_in)
            du = rng.choice(src_l, size=len(dv), replace=True, p=p_src)
            # Also guarantee receptor(s) in l0 reach all of l1
            if li == 0:
                u_parts.append(np.full(len(dst_l), src_l[0], dtype=np.int64))
                v_parts.append(dst_l)
                c_parts.append(_assign_arc_costs(len(dst_l), rng, weight_regime, scale=1.0))
            u_parts.append(du)
            v_parts.append(dv)
            c_parts.append(_assign_arc_costs(len(dv), rng, weight_regime, scale=0.85))

        # Skip-layer feed-forward (l1 -> l3) and short negative feedback (l2 -> l1)
        n_skip = max(1, len(layers[3]) // 2)
        u_parts.append(rng.choice(layers[1], size=n_skip, replace=True))
        v_parts.append(rng.choice(layers[3], size=n_skip, replace=True))
        c_parts.append(_assign_arc_costs(n_skip, rng, weight_regime, scale=1.3))

        n_fb = max(1, len(layers[2]) // 3)
        u_parts.append(rng.choice(layers[2], size=n_fb, replace=True))
        v_parts.append(rng.choice(layers[1], size=n_fb, replace=True))
        c_parts.append(_assign_arc_costs(n_fb, rng, weight_regime, scale=1.1))

    # Sparse inter-module crosstalk bridges (higher cost than intra-module signaling)
    for m in range(c_mod):
        # Connect to 2 neighbor/random modules via kinase/adaptor crosstalk
        targets_m = [(m + 1) % c_mod, int(rng.integers(0, c_mod))]
        for tm in targets_m:
            if tm == m:
                continue
            n_x = max(2, mod_size // 12)
            xu = rng.choice(mod_layers[m][1], size=n_x, replace=True)
            xv = rng.choice(mod_layers[tm][1], size=n_x, replace=True)
            u_parts.append(xu)
            v_parts.append(xv)
            c_parts.append(_assign_arc_costs(n_x, rng, weight_regime, scale=2.2))

    endpoints, costs = _dedup_directed_arcs(
        np.concatenate(u_parts),
        np.concatenate(v_parts),
        n,
        extra=np.concatenate(c_parts),
    )
    assert costs is not None
    return DirectedBenchmarkGraph(
        topology="bio_signaling_modules",
        weight_regime=weight_regime,
        num_nodes=n,
        endpoints=endpoints,
        costs=costs.astype(np.float64, copy=False),
        root_pool=np.concatenate(root_list),
        readout_pool=np.concatenate(readout_list),
        sink_pool=np.concatenate(sink_list),
        module_ids=module_ids,
        tier_ids=tier_ids,
    )


def gen_bio_hybrid_ppi_grn(
    num_nodes: int,
    rng: np.random.Generator,
    *,
    weight_regime: str = "continuous",
) -> DirectedBenchmarkGraph:
    """Generate a STRING PPI (bidirectional) + OmniPath/GRN (directed) hybrid PKN.

    Combines an undirected scale-free Barabasi-Albert PPI backbone expanded into
    antiparallel arc pairs (~50% of arcs) with directed kinase/TF regulatory
    arcs (~50% unidirectional), matching mixed CORNETO/NetworkCommons networks.
    """
    n = max(32, int(num_nodes))
    # Undirected scale-free PPI backbone (attach=2 -> ~2n undirected edges -> ~4n directed arcs)
    _, ppi_edges, _ = gen_barabasi_albert(n, attach=2, rng=rng)
    ppi_u = ppi_edges[:, 0].astype(np.int64)
    ppi_v = ppi_edges[:, 1].astype(np.int64)
    # Expand each PPI edge into antiparallel pair (u->v, v->u) with asymmetric or tied costs
    bi_u = np.concatenate([ppi_u, ppi_v])
    bi_v = np.concatenate([ppi_v, ppi_u])
    bi_c = _assign_arc_costs(len(bi_u), rng, weight_regime, scale=1.1)

    # Directed regulatory overlay (~3.5n unidirectional arcs, hub-biased)
    n_reg = int(round(3.5 * n))
    hub_p = _zipf_probs(n, 0.85)
    # Assign roles: first 15% are upstream signaling hubs, next 20% intermediate, rest targets
    n_up = max(4, int(round(0.15 * n)))
    n_mid = max(6, int(round(0.25 * n)))
    reg_u = rng.choice(n, size=n_reg, replace=True, p=hub_p)
    # Bias directionality generally downstream (smaller index -> larger index, 75% forward)
    reg_v = rng.integers(0, n, size=n_reg, dtype=np.int64)
    fwd_mask = rng.random(n_reg) < 0.75
    swap = fwd_mask & (reg_u > reg_v)
    ru_final = np.where(swap, reg_v, reg_u)
    rv_final = np.where(swap, reg_u, reg_v)
    reg_c = _assign_arc_costs(n_reg, rng, weight_regime, scale=0.85)

    endpoints, costs = _dedup_directed_arcs(
        np.concatenate([bi_u, ru_final]),
        np.concatenate([bi_v, rv_final]),
        n,
        extra=np.concatenate([bi_c, reg_c]),
    )
    assert costs is not None

    tier_ids = np.full(n, 3, dtype=np.int8)
    tier_ids[:n_up] = 0
    tier_ids[n_up : n_up + n_mid] = 1
    module_ids = np.full(n, -1, dtype=np.int32)
    return DirectedBenchmarkGraph(
        topology="bio_hybrid_ppi_grn",
        weight_regime=weight_regime,
        num_nodes=n,
        endpoints=endpoints,
        costs=costs.astype(np.float64, copy=False),
        root_pool=np.arange(0, n_up, dtype=np.int64),
        readout_pool=np.arange(n_up + n_mid, n, dtype=np.int64),
        sink_pool=np.arange(n_up, n_up + n_mid, dtype=np.int64),
        module_ids=module_ids,
        tier_ids=tier_ids,
    )


def gen_directed_grid(
    num_nodes: int,
    rng: np.random.Generator,
    *,
    weight_regime: str = "continuous",
) -> DirectedBenchmarkGraph:
    """Generate a DIMACS-style asymmetric bidirected 2D grid (high dual degeneracy)."""
    n, undir_edges, _ = gen_grid(num_nodes, rng)
    u0 = undir_edges[:, 0].astype(np.int64)
    v0 = undir_edges[:, 1].astype(np.int64)
    u = np.concatenate([u0, v0])
    v = np.concatenate([v0, u0])
    costs = _assign_arc_costs(len(u), rng, weight_regime, scale=1.0)
    endpoints = np.column_stack([u, v]).astype(np.uint32, copy=False)
    side = max(1, int(round(n ** 0.5)))
    return DirectedBenchmarkGraph(
        topology="directed_grid",
        weight_regime=weight_regime,
        num_nodes=n,
        endpoints=endpoints,
        costs=costs,
        root_pool=np.arange(0, min(n, max(4, side)), dtype=np.int64),
        readout_pool=np.arange(0, n, dtype=np.int64),
        sink_pool=np.arange(max(0, n - side), n, dtype=np.int64),
        module_ids=np.full(n, -1, dtype=np.int32),
        tier_ids=np.zeros(n, dtype=np.int8),
    )


def gen_shared_hub_trap(
    num_nodes: int,
    rng: np.random.Generator,
    *,
    weight_regime: str = "continuous",
) -> DirectedBenchmarkGraph:
    """Adversarial shared-hub hierarchy (worst-case for naive shortest-path extraction).

    Root 0 connects directly to terminals with cost ~2.0, while shared
    intermediate hubs cost ~2.05 from the root with near-zero fan-out (~0.02)
    to groups of terminals — rewarding shared-cut dual ascent and ReverseSph/Edmonds
    while trapping plain shortest-path extraction in Theta(k) suboptimality.
    """
    n = max(32, int(num_nodes))
    n_h1 = max(3, int(round(0.08 * n)))
    n_h2 = max(6, int(round(0.22 * n)))
    h1_nodes = np.arange(1, 1 + n_h1, dtype=np.int64)
    h2_nodes = np.arange(1 + n_h1, 1 + n_h1 + n_h2, dtype=np.int64)
    leaf_nodes = np.arange(1 + n_h1 + n_h2, n, dtype=np.int64)

    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []

    # Direct trap arcs: 0 -> leaf (slightly cheaper per single leaf than 0 -> h1 -> h2 -> leaf!)
    u_parts.append(np.zeros(len(leaf_nodes), dtype=np.int64))
    v_parts.append(leaf_nodes)
    if weight_regime == "tiered":
        c_parts.append(np.full(len(leaf_nodes), 2.0, dtype=np.float64))
    else:
        c_parts.append(rng.uniform(1.85, 2.0, size=len(leaf_nodes)))

    # Root -> h1 (shared stem slightly above single-leaf direct cost)
    u_parts.append(np.zeros(len(h1_nodes), dtype=np.int64))
    v_parts.append(h1_nodes)
    c_parts.append(rng.uniform(2.05, 2.25, size=len(h1_nodes)))

    # h1 -> h2 (shared mid-hubs, cheap)
    h2_p1 = h1_nodes[np.arange(len(h2_nodes)) % len(h1_nodes)]
    u_parts.append(h2_p1)
    v_parts.append(h2_nodes)
    c_parts.append(rng.uniform(0.05, 0.25, size=len(h2_nodes)))
    # Secondary cross-links h1 -> h2
    u_parts.append(rng.choice(h1_nodes, size=len(h2_nodes), replace=True))
    v_parts.append(h2_nodes)
    c_parts.append(rng.uniform(0.2, 0.8, size=len(h2_nodes)))

    # h2 -> leaf (very cheap fan-out, 2 hubs per leaf)
    leaf_p1 = h2_nodes[np.arange(len(leaf_nodes)) % len(h2_nodes)]
    u_parts.append(leaf_p1)
    v_parts.append(leaf_nodes)
    if weight_regime == "zero_mixed":
        c_parts.append(np.zeros(len(leaf_nodes), dtype=np.float64))
    else:
        c_parts.append(rng.uniform(0.01, 0.08, size=len(leaf_nodes)))

    u_parts.append(rng.choice(h2_nodes, size=len(leaf_nodes), replace=True))
    v_parts.append(leaf_nodes)
    c_parts.append(rng.uniform(0.15, 0.6, size=len(leaf_nodes)))

    endpoints, costs = _dedup_directed_arcs(
        np.concatenate(u_parts),
        np.concatenate(v_parts),
        n,
        extra=np.concatenate(c_parts),
    )
    assert costs is not None
    tier_ids = np.full(n, 3, dtype=np.int8)
    tier_ids[0] = 0
    tier_ids[h1_nodes] = 1
    tier_ids[h2_nodes] = 2
    return DirectedBenchmarkGraph(
        topology="shared_hub_trap",
        weight_regime=weight_regime,
        num_nodes=n,
        endpoints=endpoints,
        costs=costs.astype(np.float64, copy=False),
        root_pool=np.concatenate([np.array([0], dtype=np.int64), h1_nodes]),
        readout_pool=leaf_nodes,
        sink_pool=leaf_nodes,
        module_ids=np.full(n, -1, dtype=np.int32),
        tier_ids=tier_ids,
    )


def gen_directed_graph(
    topology: str,
    num_nodes: int,
    rng: np.random.Generator,
    *,
    weight_regime: str = "continuous",
) -> DirectedBenchmarkGraph:
    """Dispatch directed benchmark graph generation by topology name."""
    if topology == "bio_bowtie_pkn":
        return gen_bio_bowtie_pkn(num_nodes, rng, weight_regime=weight_regime)
    if topology == "bio_signaling_modules":
        return gen_bio_signaling_modules(num_nodes, rng, weight_regime=weight_regime)
    if topology == "bio_hybrid_ppi_grn":
        return gen_bio_hybrid_ppi_grn(num_nodes, rng, weight_regime=weight_regime)
    if topology == "directed_grid":
        return gen_directed_grid(num_nodes, rng, weight_regime=weight_regime)
    if topology == "shared_hub_trap":
        return gen_shared_hub_trap(num_nodes, rng, weight_regime=weight_regime)
    raise ValueError(f"Unknown directed topology: {topology!r}")


def _build_adj_lists(num_nodes: int, endpoints: np.ndarray, *, reverse: bool = False) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    src = endpoints[:, 1 if reverse else 0].tolist()
    dst = endpoints[:, 0 if reverse else 1].tolist()
    for u, v in zip(src, dst):
        adj[u].append(v)
    return adj


def _bfs_reachable(adj: list[list[int]], start: int) -> list[int]:
    seen = {start}
    q: deque[int] = deque([start])
    order: list[int] = [start]
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                order.append(v)
                q.append(v)
    return order


def gen_directed_query(
    bg: DirectedBenchmarkGraph,
    rng: np.random.Generator,
    *,
    num_prizes: int = 30,
    num_terminals: int = 12,
    num_candidate_roots: int = 8,
    adj_out: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Generate a biologically realistic perturbation query for ``bg``.

    Picks an upstream root with rich downstream reachability, then draws
    heavy-tailed readout prizes (a few strong hits plus weak noisy decoys
    across inactive modules on modular networks) and reachable mandatory
    terminals.
    """
    adj = adj_out if adj_out is not None else _build_adj_lists(bg.num_nodes, bg.endpoints)
    readout_set = set(bg.readout_pool.tolist())

    # Pick a root from root_pool that reaches a healthy readout cone.
    if bg.topology == "shared_hub_trap":
        root = 0
        reach = _bfs_reachable(adj, root)
    else:
        sample_roots = rng.choice(
            bg.root_pool,
            size=min(len(bg.root_pool), 12),
            replace=False,
        )
        best_root = int(sample_roots[0])
        best_reach: list[int] = []
        for cand in sample_roots:
            r = _bfs_reachable(adj, int(cand))
            if len(r) > len(best_reach):
                best_root = int(cand)
                best_reach = r
        root = best_root
        reach = best_reach

    reach_readouts = [v for v in reach if v != root and v in readout_set]
    if len(reach_readouts) < max(4, min(num_terminals, 8)):
        reach_readouts = [v for v in reach if v != root]
    if not reach_readouts:
        reach_readouts = [v for v in range(bg.num_nodes) if v != root]

    # Candidate roots: include chosen root + other upstream nodes
    other_roots = [int(v) for v in bg.root_pool if int(v) != root]
    k_cand = min(len(other_roots), max(0, num_candidate_roots - 1))
    cand_roots = sorted(
        [root]
        + (
            [int(v) for v in rng.choice(other_roots, size=k_cand, replace=False)]
            if k_cand > 0
            else []
        )
    )

    # Biologically realistic prize sampling:
    # - On modular cascades, cluster ~70% of strong hits in 2-3 active modules
    #   and sprinkle ~30% weak noisy decoys in other modules.
    n_p = min(len(reach_readouts), max(2, num_prizes))
    prizes: dict[int, float] = {}
    if bg.topology == "bio_signaling_modules" and np.any(bg.module_ids >= 0):
        avail_mods = sorted({int(bg.module_ids[v]) for v in reach_readouts if bg.module_ids[v] >= 0})
        n_active = min(len(avail_mods), 2 if len(avail_mods) <= 6 else 3)
        active_mods = set(int(m) for m in rng.choice(avail_mods, size=n_active, replace=False))
        in_active = [v for v in reach_readouts if int(bg.module_ids[v]) in active_mods]
        in_inactive = [v for v in bg.readout_pool.tolist() if v != root and int(bg.module_ids[v]) not in active_mods]

        n_strong = min(len(in_active), max(2, int(round(0.7 * n_p))))
        n_decoy = min(len(in_inactive), max(0, n_p - n_strong))
        strong_nodes = rng.choice(in_active, size=n_strong, replace=False) if n_strong > 0 else []
        decoy_nodes = rng.choice(in_inactive, size=n_decoy, replace=False) if n_decoy > 0 else []
        # Heavy-tailed |NES|-like strong prizes (3.0..18.0) vs weak noisy decoys (0.3..1.5)
        for v in strong_nodes:
            val = float(np.clip(rng.lognormal(mean=1.5, sigma=0.55), 2.5, 25.0))
            prizes[int(v)] = round(val, 3)
        for v in decoy_nodes:
            val = float(rng.uniform(0.3, 1.5))
            prizes[int(v)] = round(val, 3)
    else:
        chosen = rng.choice(reach_readouts, size=n_p, replace=False)
        # Heavy-tailed lognormal prizes: ~25% strong hits, ~75% moderate/weak readouts
        raw = rng.lognormal(mean=1.1, sigma=0.75, size=len(chosen))
        clipped = np.clip(raw, 0.4, 25.0)
        for v, val in zip(chosen, clipped):
            prizes[int(v)] = round(float(val), 3)

    # Mandatory terminals drawn from reachable readouts
    k_t = min(len(reach_readouts), max(2, num_terminals))
    terminals = sorted(int(v) for v in rng.choice(reach_readouts, size=k_t, replace=False))

    return {
        "root": root,
        "candidate_roots": cand_roots,
        "prizes": prizes,
        "terminals": terminals,
        "reachable_count": len(reach),
    }


def arrays_to_nx_digraph(
    num_nodes: int, endpoints: np.ndarray, costs: np.ndarray
) -> Any:
    """Convert compact NumPy arc arrays into a NetworkX ``DiGraph``."""
    import networkx as nx

    g = nx.DiGraph()
    g.add_nodes_from(range(num_nodes))
    u_list = endpoints[:, 0].tolist()
    v_list = endpoints[:, 1].tolist()
    c_list = costs.tolist()
    g.add_weighted_edges_from(zip(u_list, v_list, c_list), weight="weight")
    return g
