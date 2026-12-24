# API reference

[SteinerX](../README.md) · [Examples](guide.md) · [API](api.md) · [Methods](methods.md) · [Benchmarks](../benchmarks/README.md)

## Graphs

| Symbol | Purpose |
| :--- | :--- |
| `Graph.from_edges(edges, *, nodes=None, source_edge_ids=None)` | Build an immutable undirected graph from `(u, v, cost)` triples with non-`None` hashable node labels. |
| `Graph.from_arrays(edges, *, edge_costs, num_nodes, source_edge_ids=None)` | Build an undirected graph directly from `(m, 2)` integer edge and `(m,)` float64 cost arrays. |
| `Graph.from_networkx` / `Graph.from_rustworkx` | Convert an undirected NetworkX `Graph`/`MultiGraph` or `rustworkx` `PyGraph`. `Graph` exposes `degree(node)` and the dense `degrees` array. |
| `DiGraph.from_edges` / `.from_arrays` / `.from_undirected` | Build an immutable directed graph from `(u, v, cost)` arcs, NumPy arrays, or an undirected `Graph`. `DiGraph` exposes `in_degree(node)`, `out_degree(node)`, `in_degrees`, and `out_degrees`. |
| `DiGraph.from_networkx` / `DiGraph.from_rustworkx` | Convert a directed NetworkX `DiGraph`/`MultiDiGraph` or `rustworkx` `PyDiGraph`. |

## One-shot queries

| Symbol | Purpose |
| :--- | :--- |
| `prize_collecting_tree(graph, *, prizes, required_node=None, pruning="strong")` | One-shot unrooted or rooted undirected tree solve. |
| `prize_collecting_forest(graph, *, prizes, num_trees, pruning="strong")` | One-shot `num_trees`-component undirected forest solve. |
| `steiner_tree(graph, *, terminals)` | Connect all mandatory terminals via Mehlhorn's 2-approximation (exact shortest path for 2 terminals). |
| `prize_collecting_arborescence(digraph, *, prizes=None, required_terminals=None, root=None, candidate_roots=None, orientation="out", ...)` | Rooted, candidate-root, or unrooted directed prize-collecting arborescence (with optional mandatory terminals and dual lower bound). |
| `steiner_arborescence(digraph, *, terminals, root=None, candidate_roots=None, orientation="out", ...)` | Mandatory-terminal directed Steiner arborescence (exact fast path for 1–2 terminals). |
| `multi_source_distances(graph_or_digraph, *, sources, targets=None, cutoff=None, orientation=None)` | Multi-source Dijkstra distances and Voronoi nearest-source indices on undirected or directed graphs, with optional `targets` and `cutoff`. |

## Repeated queries and batches

| Symbol | Purpose |
| :--- | :--- |
| `Solver(graph)` / `DiSolver(digraph)` | Reusable workspaces for repeated undirected or directed queries, with optional per-query `edge_costs` overrides. |
| `BatchSolver(graph, workers=1)` / `DiBatchSolver(digraph, workers=1)` | Parallel GIL-releasing batch solvers (dense, mapping, CSR sparse, and terminal batches) supporting shared 1D or per-query 2D `edge_costs` overrides, `return_masks=True`, and `return_counts=True`. |

## Results and errors

| Symbol | Purpose |
| :--- | :--- |
| `Solution` | Undirected result exposing `.objective`, `.nodes`, `.edges`, `.node_indices`, `.edge_indices`, `.num_components`, `.to_networkx(...)`, and `.to_rustworkx(...)`. |
| `DirectedSolution` | Directed result exposing `.root`, `.orientation`, `.objective`, `.dual_bound`, `.nodes`, `.edges`, `.node_indices`, `.edge_indices`, `.to_networkx(...)`, and `.to_rustworkx(...)`. |
| `BatchSummary` / `DirectedBatchSummary` | Compact NumPy summary arrays when `return_solution=False`. |
| `BatchMasks` / `DirectedBatchMasks` | Zero-copy dense binary `uint8` indicator matrices (`.node_mask`, `.edge_mask`) and per-query scalars when `return_masks=True`. |
| `BatchCounts` / `DirectedBatchCounts` | Streaming per-vertex and per-edge `uint32` selection counts (`.node_counts`, `.edge_counts`) and per-query scalars when `return_counts=True`, using $O(|V| + |E|)$ memory instead of $O(Q \cdot |E|)$. |
| `InfeasibleError` | `ValueError` subclass raised when required directed terminals cannot be reached from any allowed root. |

## Experimental stages

| Symbol | Purpose |
| :--- | :--- |
| `steinerx.experimental` | Composable native stages for undirected (`PrizeCollectingProblem`, `grow_moats`, `gw_prune`, `strong_prune`, `score`) and directed (`DirectedProblem`, `dual_ascent`, `extract_arborescence`, `directed_strong_prune`, `score_directed`) workflows. |

## Rust

The Rust core crate (`steinerx` in `Cargo.toml`) exposes the corresponding Rust API (`Graph`, `DiGraph`, `EdgeCosts`, `Solver`, `DiSolver`, `BatchSolver`, `DiBatchSolver`, `BatchMasks`, `BatchCounts`, `DirectedBatchMasks`, `DirectedBatchCounts`, `prize_collecting_tree`, `prize_collecting_forest`, `steiner_tree`, `prize_collecting_arborescence`, `steiner_arborescence`, `multi_source_distances`, `directed_multi_source_distances`, and stage functions in `steinerx::experimental`) with zero external crate dependencies.
