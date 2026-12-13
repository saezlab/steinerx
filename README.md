# SteinerX

Fast Prize-Collecting Steiner Trees and Forests for Python, built in Rust.

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Rust Core](https://img.shields.io/badge/core-Rust%20(PyO3)-DEA584?logo=rust&logoColor=white)](Cargo.toml)
[![NumPy 2 Ready](https://img.shields.io/badge/numpy-1.24%2B%20%7C%202.x-013243?logo=numpy&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

SteinerX is an improved Rust implementation of [`pcst_fast`](https://github.com/fraenkel-lab/pcst_fast) for Python. It runs faster than C++ `pcst_fast`, uses 39% to 42% less memory on 65k-node graphs, supports Python node labels out of the box, and lets you build a graph once and query it repeatedly with different prize vectors.

## Quick Start

Install from a local checkout (requires Python 3.9+, NumPy 1.24+, and Rust):

```bash
pip install .
```

Pass weighted `(u, v, cost)` edges and a `dict` of node prizes. Nodes not listed in `prizes` get prize `0.0`:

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
print(sol.objective)  # 6.5
```

Rooted trees, multi-tree forests, and Goemans-Williamson pruning are built in:

```python
from steinerx import prize_collecting_forest, prize_collecting_tree

rooted = prize_collecting_tree(graph, prizes={"EGFR": 4.0, "KRAS": 5.0}, required_node="EGFR")
gw_sol = prize_collecting_tree(graph, prizes={"EGFR": 4.0, "KRAS": 5.0}, pruning="gw")
forest = prize_collecting_forest(graph, prizes={"EGFR": 4.0, "KRAS": 5.0, "AKT1": 3.5}, num_trees=2)
```

---

## Performance

Tested against C++ `pcst_fast` (`25ab31a2`, `clang -O3`) on Apple M5 (Python 3.13, NumPy 2.5):

- **Up to 5.1x faster from Python** (up to 5.4x in Rust) than standalone C++ `pcst_fast` on 16k sparse GraphRAG workloads, and **9x to 130x faster** on 262k-node sparse and localized queries.
- **39% to 42% less peak memory** on 65k-node graphs (and ~50% less on 262k-node sparse queries).
- **Exact same selected nodes, edges, and objectives** as `pcst_fast` across 320 continuous-weight test graphs.

![SteinerX vs C++ pcst_fast overview](assets/benchmark_overview.png)

See [benchmarks/README.md](benchmarks/README.md) for full tables, scaling plots, and reproduction scripts.

---

## SteinerX vs `pcst_fast` vs `NetworkX`

| Feature | **SteinerX** | **`pcst_fast`** | **`NetworkX`** |
| :--- | :---: | :---: | :---: |
| **Prize-Collecting Steiner Tree** | ✅ | ✅ | ❌ |
| **Prize-Collecting Steiner Forest** | ✅ | ✅ | ❌ |
| **Rooted / Required Node** | ✅ | ✅ | ❌ |
| **Standard Steiner Tree** | ✅ (high terminal prizes) | ✅ (high terminal prizes) | ✅ (`approximation.steiner_tree`) |
| **Python Node Labels** | ✅ Built-in | ❌ `0..n-1` ints only | ✅ Built-in |
| **NumPy Array Input** | ✅ | ✅ | ❌ Python dicts |
| **NetworkX Conversion** | ✅ `from_networkx` / `to_networkx` | ❌ Manual | ✅ Native |
| **Reuse Graph Across Queries** | ✅ Built once in Rust | ❌ Rebuilt every call | ✅ |
| **Implementation** | Rust ($O(m \log n)$) | C++ ($O(m \log n)$) | Pure Python |
| **Speed vs C++ `pcst_fast`** | **1.2x to 5.4x faster** (up to 130x on 262k sparse) | 1.0x baseline | Much slower |
| **Memory (65k-node graphs)** | **39% to 42% less** | Baseline | High |
| **Python & NumPy Support** | Python 3.9+, NumPy 2 | Older C++ wrapper | Pure Python |

### Switching from `pcst_fast`

```python
# pcst_fast:
# vertices, edges = pcst_fast.pcst_fast(edge_list, prizes, costs, -1, 1, "strong", 0)

# SteinerX:
from steinerx import Graph, prize_collecting_tree

graph = Graph.from_arrays(edge_list, edge_costs=costs, num_nodes=len(prizes))
sol = prize_collecting_tree(graph, prizes=prizes, pruning="strong")
vertices, edges = sol.node_indices, sol.edge_indices
```

### Using with `NetworkX`

`NetworkX` is great for general graph work, but its `steiner_tree` function is pure Python and does not support node prizes or forests. SteinerX converts directly to and from undirected NetworkX `Graph` and `MultiGraph` objects without requiring `networkx` as a runtime dependency:

```python
import networkx as nx
from steinerx import Graph, prize_collecting_tree

G = nx.Graph()
G.add_weighted_edges_from([("A", "B", 1.0), ("B", "C", 2.0), ("C", "D", 1.5), ("A", "D", 5.0)])

graph = Graph.from_networkx(G, weight="weight")
sol = prize_collecting_tree(graph, prizes={"A": 4.0, "C": 5.0})

sub = sol.to_networkx(G)  # subgraph of G with original node/edge attributes
```

---

## NumPy Arrays & Repeated Queries

Build a `Graph` once with `Graph.from_arrays` and reuse it across many prize vectors without rebuilding:

```python
import numpy as np
from steinerx import Graph, prize_collecting_tree

edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int64)
costs = np.array([1.0, 1.5, 1.0, 4.0], dtype=np.float64)
graph = Graph.from_arrays(edges, edge_costs=costs, num_nodes=4)

for prizes in [np.array([5.0, 0.0, 5.0, 0.0]), np.array([0.0, 3.0, 0.0, 6.0])]:
    sol = prize_collecting_tree(graph, prizes=prizes)
    print(sol.node_indices, sol.edge_indices, sol.objective)
```

---

## Development

SteinerX uses [Pixi](https://pixi.sh) to manage Rust, Python, NumPy, `maturin`, and `pytest`:

```bash
pixi install
pixi run test-rust
pixi run test-py
pixi run build-wheel
```

Individual growth, pruning, and scoring steps are also available in `steinerx.experimental` (`grow_moats`, `gw_prune`, `strong_prune`, `score`).

## License & Attribution

SteinerX is developed as part of the Open Targets NetworkCommons project. It implements the fast Goemans-Williamson algorithm by [Hegde, Indyk, and Schmidt (2014)](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf), using [`pcst_fast`](https://github.com/fraenkel-lab/pcst_fast) (MIT License, Ludwig Schmidt) as reference and benchmark baseline.

Licensed under the [MIT License](LICENSE). See [NOTICE](NOTICE) for full attribution.
