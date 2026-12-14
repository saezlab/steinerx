# SteinerX

Fast Prize-Collecting Steiner Trees and Forests for Python, backed by Rust.

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-DEA584?logo=rust&logoColor=white)](Cargo.toml)
[![NumPy 1.24+ | 2.x](https://img.shields.io/badge/numpy-1.24%2B%20%7C%202.x-013243?logo=numpy&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

SteinerX is a fast, memory-efficient Rust implementation of the adaptive Goemans–Williamson algorithm (as in [`pcst_fast`](https://github.com/fraenkel-lab/pcst_fast)), with ergonomic Python bindings and a standalone Rust core crate. It is developed at EMBL-EBI as part of the [Open Targets](https://www.opentargets.org/) [NetworkCommons](https://github.com/saezlab/networkcommons) project (`OTAR3096`).

Compared to `pcst_fast`, SteinerX:

- Runs faster across single-shot, repeated, and sparse workloads while using **39%–42% less peak memory** on 65k-node graphs.
- Accepts arbitrary hashable Python node labels as well as dense NumPy arrays and NetworkX graphs.
- Builds an immutable `Graph` once and reuses it across queries via stateful `Solver` workspaces and multi-threaded, GIL-releasing `BatchSolver` workers.
- Matches C++ `pcst_fast` identically on selected nodes, edges, and objective values across continuous-weight benchmarks.

> **Status:** Early alpha (`0.1.0`). APIs may evolve before `1.0`.

## Problem Formulation

Given an undirected (multi)graph `G = (V, E)` with finite non-negative edge costs `c(e) >= 0` and node prizes `p(v) >= 0`, SteinerX finds a tree (or `num_trees`-component forest) `F = (V_F, E_F)` minimizing:

```text
objective(F) = sum(c(e) for e in E_F) + sum(p(v) for v not in V_F)
```

That is, **selected edge costs plus the prizes of omitted vertices** (lower is better).

- **Approximation guarantee:** SteinerX runs an `O(m log n)` primal-dual approximation algorithm (a 2-approximation for unrooted and rooted trees), not an exact ILP solver.
- **Pruning modes:** `"strong"` (default) applies exact dynamic-programming optimal subtree pruning to the grown components and always achieves an objective less than or equal to `"gw"` (classic Goemans–Williamson reverse-delete pruning).

## Installation

Prebuilt wheels are not yet published on PyPI. Building from source requires **Python 3.9+**, **NumPy 1.24+** (1.x or 2.x), and **Rust 1.85+** (Rust edition 2024).

```bash
# From a local checkout:
pip install .

# Or directly from GitHub:
pip install git+https://github.com/saezlab/steinerx.git
```

`networkx` is optional and only required when calling `Graph.from_networkx` or `Solution.to_networkx`.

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

For repeated queries on the same graph, wrap the `Graph` in a `Solver`. It retains generation-stamped scratch buffers so sparse `dict` prize queries skip per-query `O(n + m)` allocation and array zeroing:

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

Use `BatchSolver` to evaluate many independent prize vectors in parallel across Rust worker threads. It shares the immutable `Graph`, gives each worker its own reusable workspace, releases the Python GIL, and returns results in deterministic input order:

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

For large sparse numeric batches, `BatchSolver.prize_collecting_tree_sparse` and `BatchSolver.prize_collecting_forest_sparse` accept CSR-encoded `(offsets, nodes, prizes)` arrays directly.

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

## API Overview

| Symbol | Purpose |
| :--- | :--- |
| `Graph.from_edges(edges, *, nodes=None, source_edge_ids=None)` | Build an immutable graph from `(u, v, cost)` triples with hashable node labels. |
| `Graph.from_arrays(edges, *, edge_costs, num_nodes, source_edge_ids=None)` | Build directly from `(m, 2)` integer edge and `(m,)` float64 cost arrays. |
| `Graph.from_networkx(graph, *, weight="weight", default_cost=1.0)` | Convert an undirected NetworkX `Graph` or `MultiGraph`. |
| `prize_collecting_tree(graph, *, prizes, required_node=None, pruning="strong")` | One-shot unrooted or rooted tree solve. |
| `prize_collecting_forest(graph, *, prizes, num_trees, pruning="strong")` | One-shot `num_trees`-component forest solve. |
| `Solver(graph)` | Reusable workspace bound to `graph` for repeated single-query solves (`prize_collecting_tree`, `prize_collecting_forest`). |
| `BatchSolver(graph, workers=1)` | Parallel GIL-releasing batch solver with dense, mapping, and CSR sparse entry points. |
| `Solution` / `Forest` | Result object exposing `.objective`, `.nodes`, `.edges`, `.node_indices`, `.edge_indices`, `.num_components`, and `.to_networkx(...)`. |
| `BatchSummary` | Compact NumPy arrays (`.objectives`, `.node_counts`, `.edge_counts`, `.component_counts`) when `return_solution=False`. |
| `steinerx.experimental` | Composable native stages (`PrizeCollectingProblem`, `grow_moats`, `gw_prune`, `strong_prune`, `score`). |

The Rust core crate (`steinerx` in `Cargo.toml`) exposes the corresponding Rust API (`Graph`, `Solver`, `BatchSolver`, `prize_collecting_tree`, `prize_collecting_forest`, and stage functions in `src/lib.rs`) with zero external crate dependencies.

## Performance

Benchmarked against C++ `pcst_fast` (`25ab31a2`, `clang -O3`) on Apple M5 (Python 3.13, NumPy 2.5):

- **Up to 5x faster** from Python (5.4x in Rust) on sparse GraphRAG queries, and **1.6x–3x faster** across standard topologies and repeated-query workloads.
- **~40% less memory** (39%–42% lower peak RSS at 65k nodes) in a memory-safe, zero-dependency Rust core.
- **100% matching results** — identical selected nodes, edges, and objectives across 320 continuous-weight test graphs and edge cases (with standard tie-breaking on discrete integer weights).

![SteinerX vs C++ pcst_fast overview](assets/benchmark_overview.png)

### Feature Comparison with `pcst_fast`

| Capability | SteinerX | `pcst_fast` |
| :--- | :--- | :--- |
| Core implementation | Rust (`O(m log n)`) | C++ (`O(m log n)`) |
| Unrooted, rooted & multi-tree forests | Yes (`strong` and `gw` pruning) | Yes (`strong` and `gw` pruning) |
| Input representations | Dense NumPy arrays, labeled `(u, v, cost)` edges, NetworkX | Dense `0..n-1` integer arrays only |
| Graph & workspace reuse | Immutable `Graph` + reusable `Solver` | Rebuilt per call |
| Parallel batch execution | Built-in `BatchSolver` (GIL-released) | Manual in Python |
| Peak RSS at 65k nodes | 36–47 MB (-39% to -42%) | 63–81 MB (baseline) |
| Python & NumPy support | Python 3.9+, NumPy 1.24+ & 2.x | Legacy C++ extension |

See [benchmarks/README.md](benchmarks/README.md) for full tables, large-sparse (`262k`-node) sweeps, correctness checks, and reproduction scripts.

## Algorithm & Implementation

SteinerX implements the primal-dual framework of [Goemans and Williamson (1995)](https://doi.org/10.1137/S0097539793242618) for prize-collecting Steiner trees. It uses the unrooted algorithm and strong pruning of [Johnson, Minkoff, and Phillips (2000)](https://dblp.org/rec/conf/soda/JohnsonMP00). For adaptive edge splitting and growth of forests with a specified number of trees, it follows Hegde, Indyk, and Schmidt ([2014](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf), [2015](https://proceedings.mlr.press/v37/hegde15.html)).

For repeated queries with few nonzero prizes, SteinerX builds local edge heaps on demand. `Solver` accepts sparse prizes and reuses a workspace with generation counters so it can skip clearing the entire workspace between queries. `BatchSolver` runs independent queries in parallel, sharing the graph across workers and giving each worker its own workspace.

## Development

SteinerX uses [Pixi](https://pixi.sh) to manage Rust, Python, NumPy, `maturin`, and `pytest`:

```bash
pixi install
pixi run test-rust      # Rust unit tests
pixi run test-py        # Build extension and run pytest
pixi run fmt-check      # cargo fmt check
pixi run clippy         # cargo clippy lints
pixi run build-wheel    # Build release wheel with maturin
```

Without Pixi (requires Rust 1.85+, Python 3.9+, `maturin`, `numpy`, `pytest`, and `networkx` for NetworkX tests):

```bash
cargo test -p steinerx --lib
maturin develop --release
pytest
```

## Citation & License

SteinerX is developed at EMBL-EBI as part of the [Open Targets](https://www.opentargets.org/) [NetworkCommons](https://github.com/saezlab/networkcommons) project (`OTAR3096`). Its growth and pruning routines are adapted from Ludwig Schmidt’s MIT-licensed [`pcst_fast`](https://github.com/fraenkel-lab/pcst_fast), which also serves as the benchmark baseline.

Licensed under the [MIT License](LICENSE). See [NOTICE](NOTICE) for full attribution.

If you use SteinerX in academic work, please cite both this repository and the original `pcst_fast` papers:

```bibtex
@software{steinerx,
  title        = {SteinerX: Fast Prize-Collecting Steiner Trees and Forests in Rust and Python},
  author       = {Rodriguez-Mier, Pablo},
  organization = {EMBL-EBI},
  note         = {Open Targets NetworkCommons (OTAR3096)},
  year         = {2026},
  url          = {https://github.com/saezlab/steinerx}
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
```

---

*Developed with assistance from Gemini 4 (accessed via Google's Gemini for Science program) and ChatGPT Astra 6.3.*
