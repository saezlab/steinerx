<h1><img src="assets/logo.svg" alt="SteinerX" width="182" height="48"></h1>

Find low-cost trees and forests in weighted networks with Python or Rust. Connect required vertices, let the solver decide which optional ones are worth reaching, or follow directed paths from a common root.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-DEA584?logo=rust&logoColor=white)](Cargo.toml)
[![NumPy 1.26+ | 2.x](https://img.shields.io/badge/numpy-1.26%2B%20%7C%202.x-013243?logo=numpy&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![SteinerX selects six edges through four unprized nodes to connect prizes 6, 7 and 5. Omitting prize 1 brings the total cost to 7.](assets/prize-collecting-tree.svg)

[Examples](docs/guide.md) · [API reference](docs/api.md) · [Methods and sources](docs/methods.md) · [Benchmarks](benchmarks/README.md)

## Quick start

```bash
pip install steinerx
```

A **prize** is the penalty for leaving a vertex out. The objective is the cost of selected edges plus omitted prizes. Lower is better.

```python
from steinerx import Graph, prize_collecting_tree, steiner_tree

graph = Graph.from_edges([
    ("A", "hub", 1.0),
    ("hub", "B", 1.0),
    ("hub", "C", 3.0),
])
tree = prize_collecting_tree(graph, prizes={"A": 6, "B": 7, "C": 1})

print(tree.nodes)      # ('A', 'hub', 'B')
print(tree.objective)  # 3.0 (two edges plus the omitted prize for C)
```

To require all three vertices, pass them as **terminals** with `steiner_tree(graph, terminals=["A", "B", "C"])`.

## Choose a method

**SteinerX can return a suboptimal tree.** A 2-approximation means the objective is at most twice the optimum. The general directed heuristics have no promised approximation factor.

| Goal | Function | Solution guarantee |
|---|---|---|
| Connect prized vertices | `prize_collecting_tree` | [2-approximation](docs/methods.md#prize-collecting-trees-and-forests) |
| Find a fixed number of disjoint trees | `prize_collecting_forest` | [2-approximation](docs/methods.md#prize-collecting-trees-and-forests) for the requested count |
| Connect all $k$ terminals | `steiner_tree` | [Mehlhorn](docs/methods.md#mandatory-terminals-and-distances), at most $2(1-1/k)$ times optimal for $k \ge 2$, exact for two |
| Connect terminals along directed paths | `steiner_arborescence` | [Exact for up to two terminals](docs/methods.md#how-directed-solves-work), heuristic in general |
| Combine prizes and required terminals on a directed graph | `prize_collecting_arborescence` | [Heuristic](docs/methods.md#how-directed-solves-work) with a lower bound for fixed-root and exhaustive unrooted solves |
| Find distances and nearest sources | `multi_source_distances` | [Exact shortest distances](docs/methods.md#mandatory-terminals-and-distances) on either graph type |

For [directed trees](docs/guide.md#directed-trees), use `DiGraph` and choose paths out from a root or in toward a sink. For [repeated queries](docs/guide.md#repeated-queries), reuse a `Solver` or `DiSolver`. Their [batch counterparts](docs/guide.md#parallel-batches) run independent queries in parallel.

## Performance

| Workload | Comparison | Range of median speedups |
|---|---|---:|
| [Prize-collecting trees and forests](benchmarks/README.md#python-solve-times), six grid workloads | Warm NumPy queries vs C++ `pcst_fast` | **1.6–2.9×** |
| [Mandatory terminals](benchmarks/README.md#steiner-trees-vs-networkx), 2k–16k vertices | Reused `Solver` vs NetworkX Mehlhorn | **69–175×** |
| [Directed trees](benchmarks/README.md#directed-heuristics), five synthetic graph families near 1k vertices | SteinerX vs `steinerpy` heuristic | **28–80×** |

*Warm NumPy queries* measure repeated solves with NumPy prize arrays on an already-built `Graph`, excluding one-time graph construction and first-call startup overhead.

**How far from optimal?** The 28–80× comparison uses `steinerpy` with `exact=False`. In a separate [comparison against its exact HiGHS solver](benchmarks/README.md#directed-optimality-gaps), SteinerX matched **16 of 36** fixed-root optima within tolerance on synthetic graphs with 88–90 vertices. The median gap was **0.35%**. The worst gap was **43.08%** on an adversarial shared-hub graph.

### How big of a network can it handle?

Measured on a 32 GB laptop (Apple M5). Every standard human interactome fits easily in memory and runs in seconds; directed runtimes depend mainly on how many feedback loops are in the network rather than memory.

| Use case | Network size tested | Typical runtime | Peak RAM |
|---|---|---:|---:|
| Human STRING v12.0 (full, 500 hit genes) | 19.6k proteins / 6.9M edges | ~2 s | 0.5 GB |
| Human STRING v12.0 (full, all genes scored) | 19.6k proteins / 6.9M edges | ~15–18 s | 0.7–0.9 GB |
| Large undirected knowledge graph (500 hits) | 10M nodes / 50M edges | ~3 s | 3.3 GB |
| Directed signaling pathways (fixed root) | 3M nodes / 9.5M arcs | <0.01 s | 0.5 GB |
| Directed PKN with feedback loops (fixed root) | 150k nodes / 666k arcs | ~5–6 s | 0.06 GB |
| Directed PPI + GRN hybrid (fixed root) | 60k nodes / 450k arcs | ~4 s | 0.04 GB |

See the [large-scale biological benchmarks](benchmarks/README.md#large-scale-biological-networks-and-capacity-limits) for prize-regime breakdowns, directed dual-gap bounds, and reproduction commands.

[Full benchmarks](benchmarks/README.md) include results by problem type, memory use, scaling plots and reproduction commands.

## More resources

[Notebook](examples/quickstart.ipynb) · [NetworkX](docs/guide.md#networkx-integration) · [rustworkx](docs/guide.md#rustworkx-integration) · [Rust and petgraph](docs/guide.md#rust-and-petgraph) · [Development](docs/guide.md#development) · [How to cite](docs/methods.md#how-to-cite)

Need exact optimal solutions or additional Steiner variants? See [`steinerpy`](https://github.com/berendmarkhorst/SteinerPy) (also used as our directed benchmark reference).

Early alpha (`0.2.1`). APIs may change before `1.0`.

Developed at EMBL-EBI for [Open Targets](https://www.opentargets.org/) [NetworkCommons](https://github.com/saezlab/networkcommons) (`OTAR3096`). Undirected growth and pruning are adapted from [`pcst_fast`](https://github.com/fraenkel-lab/pcst_fast). [MIT License](LICENSE) · [Attribution](NOTICE)

<sub>*Developed primarily with Gemini 4 (with thanks to Google's Gemini for Science program for access), with additional assistance from ChatGPT Astra 6.3.*</sub>
