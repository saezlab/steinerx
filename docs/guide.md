# SteinerX examples

[SteinerX](../README.md) · [Examples](guide.md) · [API](api.md) · [Methods](methods.md) · [Benchmarks](../benchmarks/README.md)

[Installation](#installation) · [Trees and forests](#prize-collecting-trees-and-forests) · [Repeated queries](#repeated-queries) · [Batches](#parallel-batches) · [Terminals and distances](#mandatory-terminals-and-distances) · [Directed trees](#directed-trees) · [NetworkX](#networkx-integration) · [rustworkx](#rustworkx-integration) · [Migration](#migrating-from-pcst_fast) · [Rust](#rust-and-petgraph) · [Development](#development)

## Installation

```bash
pip install steinerx
```

Prebuilt `abi3` wheels are provided for Linux (`x86_64`, `aarch64`), macOS (`arm64`), and Windows (`x64`) targeting Python 3.11+ and NumPy 1.26+ / 2.x.

To install the latest development version from source (requires **Rust 1.85+**):

```bash
pip install git+https://github.com/saezlab/steinerx.git
```

`networkx` and `rustworkx` are optional (installable via `pip install "steinerx[networkx]"` or `pip install "steinerx[rustworkx]"`) and are only required when calling `Graph`/`DiGraph` `.from_networkx` / `.to_networkx` or `.from_rustworkx` / `.to_rustworkx`.

## Prize-collecting trees and forests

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

## Repeated queries

For repeated queries on the same graph, wrap the `Graph` in a `Solver`. It reuses internal scratch memory across calls so sparse `dict` prize queries avoid reallocating or zeroing full-graph arrays on every query:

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

## Parallel batches

`BatchSolver` shares the [example graph](#prize-collecting-trees-and-forests) across Rust workers, releases the Python GIL and returns results in input order. Each worker reuses its own workspace.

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

# Streaming per-vertex and per-edge selection counts in O(|V| + |E|) memory
counts = batch.prize_collecting_tree(prizes=queries, return_counts=True)
node_freq = counts.node_counts / len(counts)
edge_freq = counts.edge_counts / len(counts)
```

For large sparse numeric batches, `BatchSolver.prize_collecting_tree_sparse`, `BatchSolver.prize_collecting_forest_sparse`, and `BatchSolver.steiner_tree_sparse` accept CSR-encoded arrays directly.

### Permutation tests and robustness sweeps

SteinerX intentionally leaves sampling and null-model choices (uniform, degree-matched, covariate-stratified, or edge-cost jittering) to caller code so they stay domain-specific and reusable across methods. Pair `graph.degrees` (or `digraph.in_degrees` / `digraph.out_degrees`) with `BatchSolver(..., return_counts=True)` to run large permutation sweeps without materializing `(num_permutations, num_edges)` masks:

```python
import numpy as np
from steinerx import BatchSolver

rng = np.random.default_rng(42)
num_perms = 1000
obs_nodes = np.array([0, 3, 5])
obs_prizes = np.array([4.0, 5.0, 3.5])

# Group vertices into log2-degree bins using the graph's dense degree array
bins = np.floor(np.log2(np.maximum(graph.degrees, 1))).astype(np.int64)
pools = {int(b): np.flatnonzero(bins == b) for b in np.unique(bins)}
obs_bins = bins[obs_nodes]
bin_positions = {int(b): np.flatnonzero(obs_bins == b) for b in np.unique(obs_bins)}

# Build a CSR sparse batch of degree-matched prize permutations
k = len(obs_nodes)
offsets = np.arange(0, (num_perms + 1) * k, k, dtype=np.int64)
perm_nodes = np.empty((num_perms, k), dtype=np.int64)
perm_prizes = np.tile(obs_prizes, num_perms)

for q in range(num_perms):
    for b, pos in bin_positions.items():
        perm_nodes[q, pos] = rng.choice(pools[b], size=len(pos), replace=False)

# Stream selection frequencies across all permutations in parallel
batch = BatchSolver(graph, workers=4)
counts = batch.prize_collecting_tree_sparse(
    offsets=offsets,
    nodes=perm_nodes.ravel(),
    prizes=perm_prizes,
    return_counts=True,
)
null_node_freq = counts.node_counts / len(counts)
null_objectives = counts.objectives
```

For very large ensembles (or per-query noisy `edge_costs` sweeps), split permutations into chunks and sum `counts.node_counts` / `counts.edge_counts` across chunks.

## Mandatory terminals and distances

Use `steiner_tree` when all terminals must be connected. The following queries use the [example graph](#prize-collecting-trees-and-forests).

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

## Directed trees

For directed networks (such as signaling cascades, causal graphs, or knowledge graphs), build a `DiGraph` and solve rooted, candidate-root, or unrooted arborescences with `prize_collecting_arborescence` and `steiner_arborescence`:

```python
from steinerx import (
    DiGraph,
    DiSolver,
    multi_source_distances,
    prize_collecting_arborescence,
    steiner_arborescence,
)

# Directed signaling cascade with an expensive receptor stem and a shared kinase hub
pathway = DiGraph.from_edges([
    ("EGFR", "GRB2", 4.0),
    ("GRB2", "RAF1", 1.0),
    ("RAF1", "MEK1", 1.0),
    ("MEK1", "ERK1", 0.8),
    ("MEK1", "MYC", 0.9),
    ("MEK1", "DECOY", 5.0),
])

# 1. Rooted prize-collecting arborescence from EGFR (includes certified dual lower bound)
rooted = prize_collecting_arborescence(
    pathway,
    prizes={"ERK1": 6.0, "MYC": 6.0, "DECOY": 1.0},
    root="EGFR",
)
print(rooted.root, rooted.nodes)       # EGFR ('EGFR', 'GRB2', 'RAF1', 'MEK1', 'ERK1', 'MYC')
print(rooted.objective, rooted.dual_bound)  # 8.7 8.7 (DECOY omitted for penalty 1.0)

# 2. With no fixed root, the search selects MEK1 in this example
unrooted = prize_collecting_arborescence(
    pathway,
    prizes={"ERK1": 6.0, "MYC": 6.0, "DECOY": 1.0},
)
print(unrooted.root, unrooted.objective)    # MEK1 2.7

# 3. Mandatory-terminal Steiner arborescence (supports orientation="out" or "in")
st = steiner_arborescence(pathway, terminals=["ERK1", "MYC"], root="EGFR")
upstream = steiner_arborescence(pathway, terminals=["EGFR"], root="MYC", orientation="in")

# 4. Directed multi-source distances and reusable / parallel batch solvers
dists, nearest = multi_source_distances(pathway, sources=["EGFR"], orientation="out")
di_solver = DiSolver(pathway)
```

Here the paths to ERK1 and MYC share a stem from EGFR to MEK1 that costs 6. With no fixed root, starting at MEK1 saves that entire cost. Both solutions pay 1 to omit DECOY.

To restrict the search to plausible starting points, pass `candidate_roots` instead of `root`:

```python
restricted = di_solver.prize_collecting_arborescence(
    prizes={"ERK1": 6.0, "MYC": 6.0, "DECOY": 1.0},
    candidate_roots=["EGFR", "RAF1"],
)
print(restricted.root, restricted.objective)  # RAF1 3.7
```

Use `DiSolver` for repeated queries and `DiBatchSolver` for parallel sweeps. [How directed solves work](methods.md#how-directed-solves-work) explains the root search, extraction options and lower bounds.

## NetworkX Integration

SteinerX converts directly to and from undirected NetworkX `Graph`/`MultiGraph` (`Graph.from_networkx`) and directed `DiGraph`/`MultiDiGraph` (`DiGraph.from_networkx`), preserving isolated nodes and original node/edge/graph attributes without requiring `networkx` as a runtime dependency:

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

For a full visual walkthrough with NetworkX and [`easydot`](https://pypi.org/project/easydot/) (plotting trees, forests, Mehlhorn Steiner trees, and Voronoi regions), see [`examples/quickstart.ipynb`](../examples/quickstart.ipynb).

## rustworkx Integration

SteinerX also converts to and from undirected [`rustworkx`](https://github.com/Qiskit/rustworkx) `PyGraph` (`Graph.from_rustworkx`) and directed `PyDiGraph` (`DiGraph.from_rustworkx`) objects without requiring `rustworkx` as a runtime dependency. Convert once to an immutable `Graph` or `DiGraph` snapshot and reuse `Solver`/`DiSolver` or `BatchSolver`/`DiBatchSolver` across repeated experiments:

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

## Migrating from `pcst_fast`

Given your existing `edge_list`, `prizes` and `costs` arrays, you can keep using integer node and edge indices.

```python
# pcst_fast:
# vertices, edges = pcst_fast.pcst_fast(edge_list, prizes, costs, -1, 1, "strong", 0)

# SteinerX:
from steinerx import Graph, prize_collecting_tree

graph = Graph.from_arrays(edge_list, edge_costs=costs, num_nodes=len(prizes))
sol = prize_collecting_tree(graph, prizes=prizes, pruning="strong")
vertices, edges = sol.node_indices, sol.edge_indices
```

## Rust and petgraph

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

This lets you snapshot undirected or directed `petgraph::Graph` and `petgraph::stable_graph::StableGraph` instances (including deleted node/edge holes) via `PetgraphSnapshot` or `PetgraphDiSnapshot` and map solutions back to source `NodeIndex` and `EdgeIndex` values:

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
