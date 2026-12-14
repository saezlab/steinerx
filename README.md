# SteinerX

Fast Steiner tree, prize-collecting Steiner tree/forest, and multi-source shortest-path routines for Python, implemented in Rust.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-DEA584?logo=rust&logoColor=white)](Cargo.toml)
[![NumPy 1.26+ | 2.x](https://img.shields.io/badge/numpy-1.26%2B%20%7C%202.x-013243?logo=numpy&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![SteinerX selects six edges through four unprized nodes to connect prizes 6, 7 and 5. Omitting prize 1 brings the total cost to 7.](assets/prize-collecting-tree.svg)

*Why skip the last prize? Reaching it would cost three more edges. Leaving it out costs just one.*

SteinerX extracts compact, low-cost subgraphs connecting vertices of interest in weighted undirected graphs. Given a network with edge costs and a set of target or scored vertices, SteinerX lets you:

- **Find prize-collecting Steiner trees and forests (`prize_collecting_tree`, `prize_collecting_forest`):** connect high-value vertices while automatically skipping vertices whose connection cost outweighs their prize.
- **Connect all mandatory terminals (`steiner_tree`):** connect every required terminal with a fast 2-approximate Steiner tree (exact shortest path for two terminals), stopping early without scanning the whole graph when terminals are nearby.
- **Compute multi-source distances and Voronoi regions (`multi_source_distances`):** measure shortest distances and nearest sources across a graph, with optional early-stopping targets and distance cutoffs.
- **Run thousands of repeated or parallel queries (`Solver`, `BatchSolver`):** prepare an immutable `Graph` once, reuse generation-stamped workspaces across sparse queries, and execute batches across Rust worker threads with the Python GIL released.

| Benchmark | Result |
| :--- | :--- |
| **PCST / PCSF vs C++ [`pcst_fast`](https://github.com/fraenkel-lab/pcst_fast)** | **1.6x–5x faster** (single-threaded) · **39%–42% less peak memory** (65k nodes) · exact node/edge ID parity & $\le 10^{-9}$ rel. objective match in continuous non-tied regimes (feasibility & quality bounds in tied regimes) |
| **Steiner tree vs NetworkX (`mehlhorn`)** | **65x–180x faster** single-threaded (**~255x–465x** with 4 `BatchSolver` workers) · matching costs ($\le 4\times 10^{-16}$ rel. diff) |
| **Parallel batches (`BatchSolver`)** | **3x–4.5x** multi-core scaling with GIL released · reusable workspaces across arbitrary hashable labels, NumPy, NetworkX, and rustworkx |

Developed at EMBL-EBI as part of the [Open Targets](https://www.opentargets.org/) [NetworkCommons](https://github.com/saezlab/networkcommons) project (`OTAR3096`).

> **Status:** Early alpha (`0.1.1`). APIs may evolve before `1.0`.

## Installation

```bash
pip install steinerx
```

Prebuilt `abi3` wheels are provided for Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x64`) targeting Python 3.11+ and NumPy 1.26+ / 2.x.

To install the latest development version from source (requires **Rust 1.85+**):

```bash
pip install git+https://github.com/saezlab/steinerx.git
```

`networkx` and `rustworkx` are optional (installable via `pip install "steinerx[networkx]"` or `pip install "steinerx[rustworkx]"`) and are only required when calling `Graph.from_networkx` / `Solution.to_networkx` or `Graph.from_rustworkx` / `Solution.to_rustworkx`.

## Quick Start

Build a `Graph` from weighted `(u, v, cost)` edges and pass a `dict` of node prizes (unlisted nodes default to prize `0.0`):

```python
from steinerx import Graph, prize_collecting_tree

graph = Graph.from_edges([
    ("EGFR", "GRB2", 1.2),
    ("GRB2", "SOS1", 0.8),
    ("SOS1", "KRAS", 1.1),
    ("EGFR", "PIK3CA", 2.5),
    ("PIK3CA", "AKT1", 0.9),
    ("KRAS", "RAF1", 3.4),
])

sol = prize_collecting_tree(
    graph,
    prizes={"EGFR": 4.0, "KRAS": 5.0, "AKT1": 3.5},
)

print(sol.nodes)      # ('EGFR', 'GRB2', 'SOS1', 'KRAS', 'PIK3CA', 'AKT1')
print(sol.objective)  # 6.5 (sum of selected edge costs; all prized nodes included)
```

Rooted trees (`required_node`), multi-tree forests (`num_trees`), and Goemans–Williamson pruning (`pruning="gw"`) are built in:

```python
from steinerx import prize_collecting_forest, prize_collecting_tree

rooted = prize_collecting_tree(
    graph, prizes={"EGFR": 4.0, "KRAS": 5.0}, required_node="EGFR"
)
gw_sol = prize_collecting_tree(
    graph, prizes={"EGFR": 4.0, "KRAS": 5.0}, pruning="gw"
)
forest = prize_collecting_forest(
    graph, prizes={"EGFR": 4.0, "KRAS": 5.0, "AKT1": 3.5}, num_trees=2
)
```

## Usage & Workflows

### Repeated Queries with `Solver`

For repeated queries on the same graph, wrap the `Graph` in a `Solver`. It retains generation-stamped scratch buffers so sparse `dict` prize queries skip per-query $O(n + m)$ allocation and array zeroing:

```python
import numpy as np
from steinerx import Graph, Solver

edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int64)
costs = np.array([1.0, 1.5, 1.0, 4.0], dtype=np.float64)
array_graph = Graph.from_arrays(edges, edge_costs=costs, num_nodes=4)

solver = Solver(array_graph)

# Sparse dict queries (fast path for few nonzero prizes)
for prizes in [{0: 5.0, 2: 5.0}, {1: 3.0, 3: 6.0}]:
    sol = solver.prize_collecting_tree(prizes=prizes)
    print(sol.node_indices, sol.edge_indices, sol.objective)

# Dense NumPy prize arrays are also supported
sol = solver.prize_collecting_tree(prizes=np.array([5.0, 0.0, 5.0, 0.0]))
```

### Parallel Batch Solving with `BatchSolver`

Use `BatchSolver` to evaluate many independent prize vectors (or terminal sets) in parallel across Rust worker threads. It shares the immutable `Graph`, gives each worker its own reusable workspace, releases the Python GIL, and returns results in deterministic input order:

```python
from steinerx import BatchSolver

batch = BatchSolver(graph, workers=4)
queries = [
    {"EGFR": 4.0, "KRAS": 5.0},
    {"EGFR": 4.0, "AKT1": 3.5},
    {"KRAS": 5.0, "RAF1": 4.0},
]

# Full solutions (also accepts a 2D NumPy array of shape (num_queries, num_nodes))
solutions = batch.prize_collecting_tree(prizes=queries)

# Compact summary arrays for sweeps / permutation tests without allocating Solution objects
summary = batch.prize_collecting_tree(prizes=queries, return_solution=False)
print(summary.objectives, summary.node_counts, summary.edge_counts)
```

For large sparse numeric batches, `BatchSolver.prize_collecting_tree_sparse`, `BatchSolver.prize_collecting_forest_sparse`, and `BatchSolver.steiner_tree_sparse` accept CSR-encoded arrays directly.

### Mandatory-Terminal Steiner Trees & Multi-Source Distances

For classical minimum-cost Steiner trees where all specified terminals must be connected (no node prizes), use `steiner_tree` (Mehlhorn's 2-approximation), which also supports reusable `Solver` and parallel `BatchSolver` workflows:

```python
from steinerx import multi_source_distances, steiner_tree

# Connect all mandatory terminals approximately via Mehlhorn's algorithm
st = steiner_tree(graph, terminals=["EGFR", "KRAS", "AKT1"])
print(st.nodes, st.objective)

# Multi-source shortest distances and Voronoi nearest-source indices
dists, nearest = multi_source_distances(graph, sources=["EGFR", "AKT1"])

# Early-stopping target-limited distances with optional cutoff
t_dists, t_nearest = multi_source_distances(
    graph, sources=["EGFR"], targets=["KRAS", "AKT1"], cutoff=5.0
)
```

### NetworkX Integration

SteinerX converts directly to and from undirected NetworkX `Graph` and `MultiGraph` objects, preserving isolated nodes and original node/edge/graph attributes without requiring `networkx` as a runtime dependency:

```python
import networkx as nx
from steinerx import Graph, prize_collecting_tree

G = nx.Graph()
G.add_weighted_edges_from([
    ("A", "B", 1.0),
    ("B", "C", 2.0),
    ("C", "D", 1.5),
    ("A", "D", 5.0),
])

graph = Graph.from_networkx(G, weight="weight")
sol = prize_collecting_tree(graph, prizes={"A": 4.0, "C": 5.0})

sub = sol.to_networkx(G)  # subgraph of G with original attributes
```

For a full visual walkthrough with NetworkX and [`easydot`](https://pypi.org/project/easydot/) (plotting trees, forests, Mehlhorn Steiner trees, and Voronoi regions), see [`examples/quickstart.ipynb`](examples/quickstart.ipynb).

### rustworkx Integration

SteinerX also converts to and from undirected [`rustworkx`](https://github.com/Qiskit/rustworkx) `PyGraph` objects (without requiring `rustworkx` as a runtime dependency). Convert once to an immutable `Graph` snapshot and reuse `Solver` or `BatchSolver` across repeated experiments:

```python
import rustworkx as rx
import steinerx as sx

G = rx.PyGraph()
a, b, c = G.add_nodes_from(["A", "B", "C"])
G.add_edge(a, b, {"cost": 1.2})
G.add_edge(b, c, {"cost": 0.8})
G.add_edge(a, c, {"cost": 4.0})

graph = sx.Graph.from_rustworkx(G, weight_fn=lambda d: d["cost"])
solver = sx.Solver(graph)

sol = solver.prize_collecting_tree(prizes={a: 4.0, c: 5.0})
sub, node_map = sol.to_rustworkx(G, return_node_map=True)  # node_map: {new_idx: orig_idx}
```

When nodes have been deleted from `G`, surviving `rustworkx` indices can be non-contiguous (e.g., `[0, 2, 5]`), while SteinerX stores them internally as dense indices `[0, 1, 2]`:

| API | Index space |
| :--- | :--- |
| `prizes={5: 10.0}` | Original `rustworkx` node index |
| `terminals=[0, 5]`, `required_node=5`, `sources` / `targets` | Original `rustworkx` node index |
| `solution.nodes` | Original `rustworkx` node index |
| `solution.node_indices` | Internal dense index (`0..num_nodes-1`) |
| NumPy prize arrays, CSR sparse batch nodes, dense distance arrays | Internal dense index (`0..num_nodes-1`) |

`Graph.from_rustworkx` takes an immutable snapshot of `G`. Because `rustworkx` can reuse node and edge indices after deletions, payload recovery in `solution.to_rustworkx(G)` requires `G` to remain unchanged after conversion (selected edge endpoints are validated on export). Following `rustworkx`'s `subgraph_with_nodemap()` convention, `return_node_map=True` returns `{new_idx: orig_idx}`, and exported node payloads, edge payloads, and `attrs` are shared references.

### Migrating from `pcst_fast`

```python
# pcst_fast:
# vertices, edges = pcst_fast.pcst_fast(edge_list, prizes, costs, -1, 1, "strong", 0)

# SteinerX:
from steinerx import Graph, prize_collecting_tree

graph = Graph.from_arrays(edge_list, edge_costs=costs, num_nodes=len(prizes))
sol = prize_collecting_tree(graph, prizes=prizes, pruning="strong")
vertices, edges = sol.node_indices, sol.edge_indices
```

### Rust Library & Optional `petgraph` Feature

The Rust core crate (`steinerx`, MSRV **1.85+**) has zero dependencies by default:

```rust
use std::sync::Arc;
use steinerx::{Graph, Pruning, Solver, steiner_tree};

let graph = Arc::new(Graph::new(4, vec![[0, 1], [1, 2], [2, 3], [0, 3]], vec![1.0, 1.5, 1.0, 4.0])?);
let mut solver = Solver::new(Arc::clone(&graph));

let pcst = solver.prize_collecting_tree_sparse(&[(0, 5.0), (2, 5.0)], None, Pruning::Strong)?;
let st = steiner_tree(graph, &[0, 2, 3])?;
```

Enable the optional `petgraph` feature alongside a direct `petgraph` dependency in `Cargo.toml`:

```toml
[dependencies]
steinerx = { version = "0.1", features = ["petgraph"] }
petgraph = "0.8"
```

This lets you snapshot undirected `petgraph::Graph` or `petgraph::stable_graph::StableGraph` instances (including deleted node/edge holes) and map `Forest`/`Solution` indices back to source `NodeIndex` and `EdgeIndex` values:

```rust
use std::sync::Arc;
use petgraph::graph::UnGraph;
use steinerx::{PetgraphSnapshot, steiner_tree};

let mut g = UnGraph::<&str, f64>::new_undirected();
let a = g.add_node("A");
let b = g.add_node("B");
let c = g.add_node("C");
g.add_edge(a, b, 1.0);
g.add_edge(b, c, 1.5);

let snap = PetgraphSnapshot::from_graph(&g, |&cost| cost)?;
let terminals = snap.map_terminals([a, c]).expect("nodes in snapshot");
let sol = steiner_tree(Arc::clone(snap.graph_arc()), &terminals)?;
let (nodes, edges) = snap.map_solution(&sol)?;
```

**Rust API surface & migration notes (`0.1.1`):**

- **Composable stages (`steinerx::experimental`):** Low-level pipeline stages (`Constraint`, `Problem`, `ProblemError`, `GrowthResult`, `GrowthError`, `grow_moats`, `PruneError`, `gw_prune`, `strong_prune`, `ScoreError`, `score`, `solve`) are exported under `steinerx::experimental` rather than the crate root, mirroring Python's `steinerx.experimental`.
- **Non-exhaustive error enums:** All public error enums (`GraphError`, `ForestError`, `ProblemError`, `GrowthError`, `PruneError`, `ScoreError`, `SteinerTreeError`, `ShortestPathError`, `SolveError`, `BatchError`, `PetgraphMapError`) are marked `#[non_exhaustive]`; include a wildcard `_ =>` arm when matching externally.
- **Fallible `petgraph` mapping:** `PetgraphSnapshot::map_forest*` and `map_solution*` return `Result<..., PetgraphMapError>` (reporting `PetgraphMapError::GraphMismatch` if given a `Forest` or `Solution` from a different graph snapshot).
- **Benchmark diagnostics:** Internal Mehlhorn exploration counters (`SteinerTreeStats` and `Solver::steiner_tree_with_stats`) are gated behind `--features bench-internals`.

## API Overview

| Symbol | Purpose |
| :--- | :--- |
| `Graph.from_edges(edges, *, nodes=None, source_edge_ids=None)` | Build an immutable graph from `(u, v, cost)` triples with non-`None` hashable node labels. |
| `Graph.from_arrays(edges, *, edge_costs, num_nodes, source_edge_ids=None)` | Build directly from `(m, 2)` integer edge and `(m,)` float64 cost arrays. |
| `Graph.from_networkx(graph, *, weight="weight", default_cost=1.0)` | Convert an undirected NetworkX `Graph` or `MultiGraph`. |
| `Graph.from_rustworkx(graph, *, weight_fn=None, default_cost=1.0)` | Convert an undirected `rustworkx` `PyGraph` snapshot. |
| `prize_collecting_tree(graph, *, prizes, required_node=None, pruning="strong")` | One-shot unrooted or rooted tree solve. |
| `prize_collecting_forest(graph, *, prizes, num_trees, pruning="strong")` | One-shot `num_trees`-component forest solve. |
| `steiner_tree(graph, *, terminals)` | Connect all mandatory terminals via Mehlhorn's 2-approximation (exact shortest path for 2 terminals). |
| `multi_source_distances(graph, *, sources, targets=None, cutoff=None)` | Multi-source Dijkstra distances and Voronoi nearest-source indices, with optional early-stopping `targets` and distance `cutoff`. |
| `Solver(graph)` | Reusable workspace bound to `graph` for repeated PCST/PCSF, Mehlhorn `steiner_tree`, and `multi_source_distances` queries. |
| `BatchSolver(graph, workers=1)` | Parallel GIL-releasing batch solver for PCST/PCSF (dense, mapping, CSR sparse) and `steiner_tree` batches. |
| `Solution` / `Forest` | Result object exposing `.objective`, `.nodes`, `.edges`, `.node_indices`, `.edge_indices`, `.num_components`, `.to_networkx(...)`, and `.to_rustworkx(...)`. |
| `BatchSummary` | Compact NumPy arrays (`.objectives`, `.node_counts`, `.edge_counts`, `.component_counts`) when `return_solution=False`. |
| `steinerx.experimental` | Composable native stages (`PrizeCollectingProblem`, `grow_moats`, `gw_prune`, `strong_prune`, `score`). |

The Rust core crate (`steinerx` in `Cargo.toml`) exposes the corresponding Rust API (`Graph`, `Solver`, `BatchSolver`, `prize_collecting_tree`, `prize_collecting_forest`, `steiner_tree`, `multi_source_distances`, and stage functions in `steinerx::experimental`) with zero external crate dependencies.

## Performance

Benchmarked against C++ `pcst_fast` (`25ab31a2`, `clang -O3`) on Apple M5 (Python 3.13, NumPy 2.5):

- **Up to 5x faster** from Python (5.4x in Rust) on sparse GraphRAG queries, and **1.6x–3x faster** across standard topologies and repeated-query workloads.
- **~40% less memory** (39%–42% lower peak RSS at 65k nodes) in a memory-safe, zero-dependency Rust core.
- **Verified parity against `pcst_fast`** — exact selected node and edge ID parity with $\le 10^{-9}$ relative objective match across 320 continuous non-tied test graphs, plus feasibility, strong $\le$ GW dominance, and quality bounds across 120 tied discrete-weight graphs (see `benchmarks/verify_parity.py`).
- **65x–180x faster** than NetworkX's `mehlhorn` Steiner tree on 2k–16k-node graphs (single-threaded), scaling an additional 3.0x–3.3x across 4 `BatchSolver` workers, with localized queries remaining sub-microsecond to tens of microseconds even at 65k–102k vertices.

![SteinerX vs C++ pcst_fast overview](assets/benchmark_overview.png)

### Mandatory-Terminal Steiner Tree vs NetworkX (`mehlhorn`)

Measured on Apple M5 via [`benchmarks/bench_mehlhorn.py`](benchmarks/bench_mehlhorn.py) (40 queries per workload, single-query median and 4-worker `BatchSolver` total) and [`benches/localized_mehlhorn.rs`](benches/localized_mehlhorn.rs):

![SteinerX mandatory-terminal Steiner tree performance](assets/benchmark_mehlhorn.png)

| Workload | Nodes / Edges | Terminals | NetworkX (1q) | SteinerX `Solver` (1q) | 1q Speedup | `BatchSolver` 4w (40q) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `er_2k_k10` | 2,044 / 6,144 | 10 | 7.16 ms | 0.056 ms | **128.5x** | 0.81 ms (2.97x vs 1w) |
| `er_16k_k20` | 16,341 / 49,152 | 20 | 72.46 ms | 0.403 ms | **179.8x** | 6.21 ms (3.15x vs 1w) |
| `ba_16k_k20` | 16,384 / 32,765 | 20 | 53.88 ms | 0.829 ms | **65.0x** | 8.37 ms (3.26x vs 1w) |

Unlike standard implementations that scan the entire graph on every call, SteinerX searches outward from the terminals and stops as soon as no cheaper connection can exist elsewhere in the network. When terminals are close together (such as nodes in the same pathway or community), queries visit only a tiny fraction of the graph — for example, 8 of 102,400 nodes on a 2D grid and 50 of 65,536 nodes on a scale-free network — keeping latency in the microsecond range even on large graphs. When terminals are spread across the whole network, SteinerX still avoids a second full-graph pass and stays faster than a full traversal. See [benchmarks/README.md](benchmarks/README.md) for the full 34-workload breakdown.

### Feature Comparison with `pcst_fast`

| Capability | SteinerX | `pcst_fast` |
| :--- | :--- | :--- |
| Core implementation | Rust ($O(m \log n)$) | C++ ($O(m \log n)$) |
| Unrooted, rooted & multi-tree forests | Yes (`strong` and `gw` pruning) | Yes (`strong` and `gw` pruning) |
| Mandatory-terminal Steiner trees | Yes (Mehlhorn 2-approx) | No |
| Input representations | Dense NumPy arrays, labeled `(u, v, cost)` edges, NetworkX, rustworkx | Dense `0..n-1` integer arrays only |
| Graph & workspace reuse | Immutable `Graph` + reusable `Solver` | Rebuilt per call |
| Parallel batch execution | Built-in `BatchSolver` (GIL-released) | Manual in Python |
| Peak RSS at 65k nodes | 36–47 MB (-39% to -42%) | 63–81 MB (baseline) |
| Python & NumPy support | Python 3.11+, NumPy 1.26+ & 2.x | Legacy C++ extension |

See [benchmarks/README.md](benchmarks/README.md) for full tables, large-sparse (`262k`-node) sweeps, correctness checks, and reproduction scripts.

## Problem Formulation & Algorithms

### Prize-Collecting Steiner Trees and Forests

Given an undirected (multi)graph $G = (V, E)$ with finite non-negative edge costs $c(e) \ge 0$ and vertex prizes $p(v) \ge 0$, `prize_collecting_tree` and `prize_collecting_forest` find a tree (or $k$-component forest) $F = (V_F, E_F)$ minimizing:

$$
\mathrm{objective}(F) = \sum_{e \in E_F} c(e) + \sum_{v \in V \setminus V_F} p(v)
$$

That is, **selected edge costs plus the prizes of omitted vertices** (lower is better).

- **Approximation guarantee:** Adaptive Goemans–Williamson moat growth runs in $O(m \log n)$ time and provides a 2-approximation for unrooted and rooted trees (not an exact ILP solver).
- **Pruning modes:** `"strong"` (default) applies exact dynamic-programming optimal subtree pruning to the grown components and always achieves an objective less than or equal to `"gw"` (classic Goemans–Williamson reverse-delete pruning).

### Mandatory-Terminal Steiner Trees

Given a non-empty terminal set $T \subseteq V$, `steiner_tree` finds a connected acyclic subgraph $F = (V_F, E_F)$ with $T \subseteq V_F$ minimizing:

$$
\mathrm{cost}(F) = \sum_{e \in E_F} c(e)
$$

`steiner_tree` uses Mehlhorn's algorithm, which guarantees a tree within $2(1 - 1/k)$ of optimal for $k$ terminals (and finds an exact shortest path when $k = 2$). Rather than exploring the entire graph and then scanning all edges a second time, SteinerX expands outward from the terminals in a single pass and stops as soon as the terminals are connected and no unexplored part of the graph can offer a shorter bridge. This preserves the same results on positive-weight graphs while skipping most of the graph whenever terminals lie in a local neighborhood.

### Implementation Notes

SteinerX implements the primal-dual framework of [Goemans and Williamson (1995)](https://doi.org/10.1137/S0097539793242618), the unrooted algorithm and strong pruning of [Johnson, Minkoff, and Phillips (2000)](https://dblp.org/rec/conf/soda/JohnsonMP00), the adaptive edge-splitting scheme of Hegde, Indyk, and Schmidt ([2014](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf), [2015](https://proceedings.mlr.press/v37/hegde15.html)), and the Voronoi Steiner tree approximation of [Mehlhorn (1988)](https://doi.org/10.1016/0020-0190(88)90066-X).

- **Numerical precision, rounding & cutoff guarantees:** Strong pruning payoffs and objective scoring use exact non-negative floating-point summation ([Shewchuk, 1997](https://doi.org/10.1007/PL00009321)) so results are invariant to edge ordering, preserve small edge costs alongside large prizes, and return typed overflow errors only when the exact mathematical sum exceeds finite `f64::MAX`. Two-terminal `steiner_tree` and `multi_source_distances` resolve exact path-cost ordering (avoiding mixed-scale absorption), export correctly rounded IEEE-754 `f64` distances (matching `steiner_tree` objectives), break equal-distance `multi_source_distances` ties deterministically by the smallest reachable source ID (while preserving original-source self-ownership `nearest_source(s) = s`, including across zero-cost components), and enforce the rounded-cutoff contract (`rounded_distance <= cutoff`) so passing a returned distance back as `cutoff` round-trips cleanly.

SteinerX shines most when a large network is queried repeatedly or with a small set of prized or terminal nodes: passing a sparse `dict` of prizes avoids allocating graph-sized arrays and expands only around the prized nodes; reusing a `Solver` avoids re-allocating or clearing scratch memory between queries; and `BatchSolver` shares the immutable graph across Rust worker threads with the Python GIL released.

## Development

SteinerX uses [Pixi](https://pixi.sh) to manage Rust, Python, NumPy, `maturin`, and `pytest`:

```bash
pixi install
pixi run test-rust      # Rust unit tests
pixi run test-py        # Build extension and run pytest
pixi run fmt-check      # cargo fmt check
pixi run clippy         # cargo clippy lints
pixi run build-wheel    # Build release wheel with maturin
pixi run -e examples lab  # Launch JupyterLab for examples/quickstart.ipynb
```

Without Pixi (requires Rust 1.85+, Python 3.11+, `maturin`, `numpy`, `pytest`, and optional `networkx` / `rustworkx` for adapter tests):

```bash
cargo test -p steinerx --lib
maturin develop --release
pytest
```

## Citation & License

SteinerX is developed at EMBL-EBI as part of the [Open Targets](https://www.opentargets.org/) [NetworkCommons](https://github.com/saezlab/networkcommons) project (`OTAR3096`). Its growth and pruning routines are adapted from Ludwig Schmidt's MIT-licensed [`pcst_fast`](https://github.com/fraenkel-lab/pcst_fast), which also serves as the benchmark baseline.

Licensed under the [MIT License](LICENSE). See [NOTICE](NOTICE) for full attribution.

If you use SteinerX in academic work, please cite SteinerX alongside `pcst_fast` (and its papers) for prize-collecting Steiner solves, or Mehlhorn (1988) for mandatory-terminal Steiner trees:

```bibtex
@software{steinerx,
  title        = {SteinerX: Fast Steiner Tree and Prize-Collecting Steiner Routines in Rust and Python},
  author       = {Rodriguez-Mier, Pablo},
  organization = {EMBL-EBI},
  note         = {Open Targets NetworkCommons (OTAR3096)},
  year         = {2026},
  url          = {https://github.com/saezlab/steinerx}
}

@software{pcst_fast,
  title  = {pcst\_fast: A Library for Solving the Prize-Collecting Steiner Forest Problem},
  author = {Schmidt, Ludwig and Hegde, Chinmay and Indyk, Piotr},
  url    = {https://github.com/fraenkel-lab/pcst_fast}
}

@inproceedings{hegde2015nearly,
  title     = {A Nearly-Linear Time Framework for Graph-Structured Sparsity},
  author    = {Hegde, Chinmay and Indyk, Piotr and Schmidt, Ludwig},
  booktitle = {Proceedings of the 32nd International Conference on Machine Learning (ICML)},
  pages     = {928--937},
  year      = {2015},
  volume    = {37},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v37/hegde15.html}
}

@inproceedings{hegde2014fast,
  title     = {A Fast, Adaptive Variant of the Goemans-Williamson Scheme for the Prize-Collecting Steiner Tree Problem},
  author    = {Hegde, Chinmay and Indyk, Piotr and Schmidt, Ludwig},
  booktitle = {Workshop of the 11th DIMACS Implementation Challenge: Steiner Tree Problems},
  year      = {2014},
  url       = {https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf}
}

@article{mehlhorn1988faster,
  title   = {A faster approximation algorithm for the Steiner problem in graphs},
  author  = {Mehlhorn, Kurt},
  journal = {Information Processing Letters},
  volume  = {27},
  number  = {3},
  pages   = {125--128},
  year    = {1988},
  doi     = {10.1016/0020-0190(88)90066-X}
}
```

---

*Developed with Gemini 4 (accessed via Google's Gemini for Science program) and ChatGPT Astra 6.3.*
