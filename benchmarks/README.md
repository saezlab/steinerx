# SteinerX benchmarks

[Back to SteinerX](../README.md)

| Workload | Results and reproduction |
|---|---|
| Prize-collecting trees and forests | [Python vs C++](#python-solve-times) · [Native runs and memory](#native-solve-times) · [Solution quality](#validate-parity-and-solution-quality) · [Scaling plots](#reproducible-scalability-benchmarks-and-plots) |
| Mandatory-terminal trees | [NetworkX comparison](#steiner-trees-vs-networkx) · [Localized searches](#measure-localized-mehlhorn-steiner-trees) |
| Directed trees | [Optimality gaps](#directed-optimality-gaps) · [Exact solver and filtering](#directed-trees-vs-highs) · [Heuristic comparison](#directed-heuristics) · [Larger graphs and batches](#directed-scaling) |
| Large-scale biological limits | [Capacity guide & STRING v12.0](#large-scale-biological-networks-and-capacity-limits) · [Undirected up to 50M edges](#undirected-biological-frontier-up-to-50m-edges) · [Directed frontier](#directed-biological-pkn-frontier) · [Planted recovery](#planted-pathway-recovery-and-how-optimality-is-checked-at-scale) |

Run commands from the repository root. The results below come from optimized builds. Compare timings within a workload because graph setup, query counts and reference solvers vary.

## Reproducible scalability benchmarks and plots

The scalability suite decouples measurement (`benchmarks/run_scalability.py`) from figure rendering (`benchmarks/plot_scalability.py`) and uses an optional Pixi `bench` environment (`matplotlib-base` + `scipy`) pinned in `pixi.lock`. For exact-MIP quality and optimality-gap comparisons via [`steinerpy`](https://steinerpy.readthedocs.io/en/latest/guide/variants.html) (HiGHS backend), install the optional `bench-exact` environment (`pixi install -e bench-exact`, or `pip install 'steinerx[bench-exact]'`).

```bash
# Install the optional bench environment (matplotlib + scipy) once:
pixi install -e bench

# Quick preset (~2 min, n up to 65k, 3 alternating runs, native + Python API + plots):
pixi run -e bench bench-scalability --preset quick --plot

# Full publication preset (n up to 131k, 5 alternating runs):
pixi run -e bench bench-scalability --preset full --plot

# Re-render plots from the latest saved run in <2s without re-benchmarking:
pixi run -e bench plot-scalability --latest
```

Optional CLI flags for `run_scalability.py`:

- `--suites size,density,sparsity,modes,repeated,large_sparse` (or `all`) to select specific sweeps (`large_sparse` benchmarks 262k-node 5-terminal standard and localized queries on BA, Grid, and ER with cold/warm timings, peak RSS, and selected-ID parity)
- `--runs N` to override the alternating-run count
- `--seed S` to change the base PCG64 seed
- `--no-python` to measure native C++ vs Rust only
- `--output-dir PATH` to pick a custom artifact directory (defaults to gitignored `benchmarks/results/<preset>_<timestamp>/`)

Each run writes `metadata.json` (git commits for SteinerX and `pcst_fast`, `rustc -Vv`, C++ compiler/flags, CPU/OS, library versions, seed, and parity status), `results.jsonl` (raw per-run timings and peak RSS), `summary.json` (medians, IQRs, and speedups), and five figures in `figures/` (both 300 DPI `.png` and `.svg`):

1. `fig1_size_scaling`: Log-log runtime vs edges $m$ (with $O(m \log n)$ slope guide) and speedup ratio across **2D Grid**, **Barabási–Albert**, **Erdős–Rényi**, and **2D Geometric k-NN**.
2. `fig2_memory_scaling`: Peak RSS (MB) scaling across all four topologies (native C++, native Rust, and Python NumPy).
3. `fig3_density_and_sparsity`: Edge-density sensitivity ($\bar{d} \in \lbrace 3, 6, 12, 24, 48 \rbrace$) and terminal-sparsity sweeps for both Barabási–Albert and 2D Grid (sparse GraphRAG 5 terminals → dense), comparing Rust and Python NumPy across `strong` and `gw` pruning.
4. `fig4_repeated_queries`: Cumulative wall time and speedup over $Q = 1 \dots 32/64$ queries on a shared graph, comparing native C++ `pcst_fast` against SteinerX Rust, Python NumPy, and Python Labeled (plus Python `pcst_fast` automatically when importable).
5. `fig5_modes_summary`: Speedup across problem constraints (`unrooted`, `rooted`, `4-tree forest`, `16-tree forest`) and pruning modes (`strong`, `gw`) for both Rust and Python NumPy.

Both native drivers (`full_solve_cpp_driver.cc` and `benches/full_solve.rs`) accept compact `SXBENCH1` binary fixtures (`--input-bin`) so large graphs load without text-parse overhead or inflated peak RSS, and every continuous-weight measurement asserts 100% exact node/edge/objective parity against `pcst_fast`.

![Runtime and peak memory compared with pcst_fast](../assets/benchmark_overview.png)

## Compare full solves on identical workloads

```bash
python3 benchmarks/compare_full_solve.py --pruning both
```

This builds `benchmarks/full_solve_cpp_driver.cc` against the pinned `pcst_fast` checkout and `benches/full_solve.rs` via `cargo bench --locked --no-run --bench full_solve`, then runs both implementations in alternating order (7 runs each by default) across six deterministic workloads:

- `small_grid`: 16×16 grid, 1 dense prize vector, unrooted tree (`root = -1`, `num_trees = 1`)
- `large_grid`: 128×128 grid, 1 dense prize vector, unrooted tree
- `repeated_queries`: 48×48 grid, 8 dense prize vectors, unrooted tree
- `sparse_prizes`: 128×128 grid, 8 sparse prize vectors (~10 nonzero prizes each, GraphRAG/subnetwork regime), unrooted tree
- `rooted_grid`: 64×64 grid, 1 dense prize vector, required vertex `0`
- `forest_grid`: 64×64 grid, 1 dense prize vector, `num_trees = 4`

Pass `--cpp-only` to run only the pinned C++ reference baseline, `--pruning strong|gw|both` to select pruning modes, or `--runs N` to adjust the alternating-run count. Each binary runs once per workload so `peak_rss_kb` (`getrusage`) reflects a single workload without cross-workload bleed.

Each JSON line reports:

- `median_ns`, `median_p95_ns`, `median_throughput_qps`, and `max_peak_rss_kb`
- Feasibility: `node_count`, `edge_count`, `component_count`, `has_required_node`, and `objective`
- For SteinerX (measured separately): `graph_prep_median_ns` (`Graph::new`) and `cold_median_ns` (`Graph::new` + solve + drop), while `median_ns` measures warm/repeated solves reusing `Arc<Graph>`
- Comparison fields: `speedup`, `cold_speedup`, `objective_diff`, and `objective_exact_match`

## Compare Python API performance

```bash
python3 benchmarks/compare_python.py --pruning strong
```

Requires the built `steinerx` wheel and `numpy` in the active Python environment. On the same six deterministic workloads, it measures separately:

- **NumPy path** (`Graph.from_arrays` + dense `float64` prize arrays)
- **Labeled-edge path** (`Graph.from_edges` + `dict` prize maps with string vertex labels)
- Separate `graph_prep_median_ns`, `cold_median_ns`, warm `median_ns`/`p95_ns`, `repeated_throughput_qps`, `peak_rss_kb`, feasibility, and `objective`

If `pcst_fast` is importable in Python, it compares directly against the Python binding (`comparison_mode: "python_binding"`). Otherwise it compiles and runs `benchmarks/full_solve_cpp_driver.cc` against pinned `pcst_fast` (`comparison_mode: "native_cpp_fallback"`) and records the fallback reason.

## Verified results (SteinerX vs pinned `pcst_fast` `25ab31a2`)

Measured on `macOS-27.2.1-arm64-arm-64bit-Mach-O` with `rustc 1.100.1` (`--release` / `bench` profile) and `Apple clang 21.0.0` (`-std=c++11 -O3 -DNDEBUG`).

### Native solve times

Run with `compare_full_solve.py --pruning both`, 7 alternating runs.

| Workload | Mode | Nodes / Edges | `pcst_fast` Median (ms) | SteinerX Median (ms) | Speedup | `pcst_fast` RSS (KB) | SteinerX RSS (KB) | `pcst_fast` Obj | SteinerX Obj |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `small_grid` | strong | 256 / 480 | 0.144 | 0.076 | **1.90x** | 2704 | 2848 | 102.0 | 102.0 |
| `large_grid` | strong | 16384 / 32512 | 10.548 | 5.969 | **1.77x** | 16816 | 12800 | 7953.0 | 7945.0 |
| `repeated_queries` | strong | 2304 / 4512 | 1.399 | 0.732 | **1.91x** | 5312 | 4816 | 1136.0 | 1131.0 |
| `sparse_prizes` | strong | 16384 / 32512 | 10.422 | 5.175 | **2.01x** | 17616 | 16112 | 574.0 | 574.0 |
| `rooted_grid` | strong | 4096 / 8064 | 3.128 | 1.677 | **1.86x** | 6352 | 6896 | 2049.0 | 2043.0 |
| `forest_grid` | strong | 4096 / 8064 | 2.164 | 1.061 | **2.04x** | 6192 | 5552 | 1989.0 | 1983.0 |
| `small_grid` | gw | 256 / 480 | 0.120 | 0.065 | **1.86x** | 2640 | 2784 | 107.0 | 110.0 |
| `large_grid` | gw | 16384 / 32512 | 10.088 | 5.891 | **1.71x** | 16704 | 12272 | 7978.0 | 7968.0 |
| `repeated_queries` | gw | 2304 / 4512 | 1.425 | 0.735 | **1.94x** | 6688 | 5664 | 1136.0 | 1131.0 |
| `sparse_prizes` | gw | 16384 / 32512 | 10.197 | 5.285 | **1.93x** | 19376 | 16480 | 881.0 | 882.0 |
| `rooted_grid` | gw | 4096 / 8064 | 3.025 | 1.647 | **1.84x** | 8320 | 5568 | 2051.0 | 2047.0 |
| `forest_grid` | gw | 4096 / 8064 | 2.121 | 1.035 | **2.05x** | 6112 | 6224 | 1990.0 | 1986.0 |

Note: Small objective differences on integer-weighted grid workloads arise from legitimate pairing-heap tie-breaking among simultaneous equal-cost merges (for example, SteinerX finds lower-cost trees on `large_grid`, `repeated_queries`, `rooted_grid`, and `forest_grid`, and exact-matches `small_grid` and `sparse_prizes` under strong pruning). Perturbing those same six grids to break exact ties yields 12/12 exact parity with `pcst_fast`; see [Validate parity and solution quality](#validate-parity-and-solution-quality) below, alongside the exact-arithmetic dual invariant checks in `src/growth_tests.rs`.

### Strong pruning stage (`compare_strong_prune.py`, 7 alternating runs)

| Workload | Graph / Candidate Nodes | `pcst_fast` Median (ms) | SteinerX Median (ms) | Speedup | Objective |
|---|---:|---:|---:|---:|---:|
| `small_candidate` | 65536 / 256 | 0.072 | 0.005 | **15.12x** | 47383.0 |
| `full_candidate` | 65536 / 65536 | 2.739 | 0.778 | **3.52x** | 35471.0 |

### Python solve times

`compare_python.py --pruning strong` compared warm NumPy queries with native C++ `pcst_fast` using Python 3.13.18 and NumPy 2.5.5. Graph preparation is timed separately.

| Workload | NumPy Prep (ms) | NumPy Warm (ms) | Labeled Warm (ms) | Labeled / NumPy | Native C++ `pcst_fast` (ms) | NumPy vs C++ |
|---|---:|---:|---:|---:|---:|---:|
| `small_grid` | 0.005 | 0.059 | 0.063 | 1.05x | 0.169 | **2.86x** |
| `large_grid` | 0.095 | 6.253 | 6.583 | 1.05x | 10.094 | **1.61x** |
| `repeated_queries` | 0.016 | 0.739 | 0.787 | 1.06x | 1.405 | **1.90x** |
| `sparse_prizes` | 0.096 | 5.193 | 5.530 | 1.06x | 10.250 | **1.97x** |
| `rooted_grid` | 0.026 | 1.749 | 2.035 | 1.16x | 3.236 | **1.85x** |
| `forest_grid` | 0.031 | 1.072 | 1.289 | 1.20x | 2.425 | **2.26x** |

## Validate parity and solution quality

```bash
python3 benchmarks/verify_parity.py
# or via Pixi:
pixi run verify-parity
```

Pass `--json` for machine-readable output or `--reference /path/to/pcst_fast` to point at a clean checkout of the pinned commit elsewhere.

The suite runs 440 batched comparisons (220 graphs × both `strong` and `gw` pruning) against pinned `pcst_fast` across three groups:

- **Continuous-weight parity (300 cases):** Perturbed versions of the six benchmark grids, Erdős–Rényi random graphs, Barabási–Albert scale-free hubs, continuous 2D grids (dense and sparse prizes), DIMACS-style 2D Euclidean k-NN geometric graphs, multi-community clustered-bridge graphs, and large sparse-terminal GraphRAG graphs (`n = 1000..2000`), spanning unrooted trees, rooted trees, and multi-tree forests. In this regime event times are distinct, so SteinerX is asserted to match `pcst_fast` identically on selected `node_ids`, selected `edge_ids`, `node_count`, `edge_count`, and `objective` (within `1e-9 * max(1, |reference|)`).
- **Structural edge cases (20 cases):** Single-vertex rooted/unrooted graphs, all-zero prizes, singleton forests (`num_trees = n`), disconnected forests, isolated required roots, parallel edges with distinct costs, zero-cost mixed edges, and self-loops, all asserted for exact parity (including selected node and edge IDs).
- **Tied discrete-weight quality (120 cases):** Unperturbed integer benchmark grids, integer Barabási–Albert hubs, and rounded-integer geometric graphs where simultaneous equal-time merges trigger legitimate heap tie-breaking (which may also differ from earlier SteinerX versions after zero-prize pre-deactivation and lazy heap materialization). Asserts feasibility (`component_count`, required vertex, `edge_count == node_count - component_count`), SteinerX `strong <= gw` dominance on every graph, and unbiased quality (`|mean_rel_diff| <= 1.0%` per family).

### Verified parity results (SteinerX vs pinned `pcst_fast` `25ab31a2`)

| Family | Regime | Exact Match | Obj Tie | SteinerX < Ref | Ref < SteinerX | Mean Rel Diff | Max \|Rel Diff\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| `perturbed_benchmarks` | exact | **12/12** | 12/12 | 0 | 0 | 0.0000% | 0.0000% |
| `erdos_renyi` | exact | **60/60** | 60/60 | 0 | 0 | 0.0000% | 0.0000% |
| `barabasi_albert` | exact | **60/60** | 60/60 | 0 | 0 | 0.0000% | 0.0000% |
| `grid_continuous` | exact | **48/48** | 48/48 | 0 | 0 | 0.0000% | 0.0000% |
| `dimacs_geometric` | exact | **48/48** | 48/48 | 0 | 0 | 0.0000% | 0.0000% |
| `dimacs_clustered_bridges` | exact | **48/48** | 48/48 | 0 | 0 | 0.0000% | 0.0000% |
| `dimacs_sparse_graphrag` | exact | **24/24** | 24/24 | 0 | 0 | 0.0000% | 0.0000% |
| `edge_cases` | exact | **20/20** | 20/20 | 0 | 0 | 0.0000% | 0.0000% |
| `tied_benchmarks` | tied | 2/12 | 2/12 | 8 | 2 | +0.0684% | 2.8037% |
| `tied_barabasi_albert` | tied | 2/60 | 13/60 | 28 | 19 | -0.4618% | 3.5398% |
| `tied_dimacs_geometric` | tied | 1/48 | 25/48 | 16 | 7 | -0.5500% | 6.0000% |

Result: **320/320** exact-regime cases match `pcst_fast` identically across both pruning modes, and all **120/120** tied discrete-weight cases are feasible with slightly lower mean objective on average.

## Compare strong pruning on identical inputs

```bash
python3 benchmarks/compare_strong_prune.py
```

From the SteinerX root, this builds both implementations in optimized mode and runs them seven times each, alternating which runs first. The Rust benchmark supplies the graph, costs, prizes, and candidate nodes and edges to the pinned C++ reference. Each JSON line records the toolchains, workload, matching objective, timings, and ratio of median latencies.

Both timers include candidate adjacency construction, dynamic programming, and result construction. Graph and candidate setup and objective scoring happen outside the timers. The Rust timer also includes validation of the problem through the public Rust entry point. The C++ driver exposes the original pruning stage in a temporary build so both implementations start after GW growth.

The runner requires Rust, Python 3, and a GNU-compatible C++ compiler. Set `CXX` to select the compiler or pass `--reference /path/to/pcst_fast` to use a clean checkout of the pinned commit elsewhere.

## Feature comparison with `pcst_fast`

| Capability | SteinerX | `pcst_fast` |
| :--- | :--- | :--- |
| Core implementation | Rust ($O(m \log n)$) | C++ ($O(m \log n)$) |
| Unrooted, rooted & multi-tree forests | Yes (`strong` and `gw` pruning) | Yes (`strong` and `gw` pruning) |
| Mandatory-terminal Steiner trees | Yes (Mehlhorn 2-approx) | No |
| Directed Steiner arborescences | Yes (rooted, candidate-root & unrooted, dual bounds) | No |
| Input representations | Dense NumPy arrays, labeled `(u, v, cost)` edges, NetworkX, rustworkx | Dense `0..n-1` integer arrays only |
| Graph & workspace reuse | Immutable `Graph` + reusable `Solver` | Rebuilt per call |
| Parallel batch execution | Built-in `BatchSolver` (GIL-released) | Manual in Python |
| Peak RSS at 65k nodes | 32–40 MB (-46% to -54%) | 63–81 MB (baseline) |
| Python & NumPy support | Python 3.11+, NumPy 1.26+ & 2.x | Legacy C++ extension |

## Run the reference baseline

From the SteinerX repository root, with the workbench's pinned `pcst_fast` checkout next to it, run:

```bash
python3 benchmarks/run_reference.py
```

Use `--reference /path/to/pcst_fast` for a checkout elsewhere. The runner requires Python 3 and a GNU-compatible C++ compiler. Set `CXX` to select a different compiler executable. It checks the reference commit and builds the driver in a temporary directory.

Each JSON line reports a workload, reference commit, compiler, host, graph size, warmups, and sampled timings. The small and large grids each use one prize vector. The repeated-query grid cycles through several prize vectors on the same graph. All workloads use unrooted, single-component GW pruning.

The timed interval includes native solver construction, the solve, and solver destruction. Graph generation, input parsing, compilation, warmups, and printing are outside the timed interval. These measurements cover the native C++ solver. They provide no Python binding measurements.

## Measure Rust strong pruning

```bash
cargo bench --bench strong_prune
```

The benchmark prints CSV with median and p95 latency in nanoseconds and the result objective. Both workloads use the same graph with 65,536 vertices and the same prize vector. The small candidate has 256 vertices and the full candidate contains the entire tree. This exposes how much work is tied to the candidate size when the input graph stays fixed.

The timer covers `strong_prune`, including problem validation, candidate adjacency construction, dynamic programming, and result construction. Graph and candidate setup, warmup samples, and result destruction are outside the reported timings. Record the machine and `rustc -Vv` alongside saved results. Compare these numbers against other runs of the pruning benchmark.

## Steiner trees vs NetworkX

On Apple M5, [`bench_mehlhorn.py`](bench_mehlhorn.py) compared the same terminal sets in NetworkX and a warmed SteinerX solver. The single-query medians use all 40 queries on the 2k graph and the first five on each 16k graph. Batch totals cover all 40 queries on each graph.

```bash
pixi run python benchmarks/bench_mehlhorn.py
```

![SteinerX mandatory-terminal Steiner tree performance](../assets/benchmark_mehlhorn.png)

| Workload | Nodes / Edges | Terminals | NetworkX (1q) | SteinerX `Solver` (1q) | 1q Speedup | `BatchSolver` 4w (40q) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `er_2k_k10` | 2,044 / 6,144 | 10 | 7.28 ms | 0.060 ms | **121.0x** | 0.94 ms (2.70x vs 1w) |
| `er_16k_k20` | 16,341 / 49,152 | 20 | 77.37 ms | 0.442 ms | **175.1x** | 7.19 ms (2.91x vs 1w) |
| `ba_16k_k20` | 16,384 / 32,765 | 20 | 60.31 ms | 0.877 ms | **68.7x** | 9.62 ms (3.01x vs 1w) |

## Measure localized Mehlhorn Steiner trees

```bash
pixi run bench-mehlhorn-local
# or with JSON output / workload filter:
cargo bench --bench localized_mehlhorn --features bench-internals -- --bench --json --filter grid_102k

# Re-render the 3-panel Mehlhorn figure (assets/benchmark_mehlhorn.png):
pixi run -e bench plot-mehlhorn
```

`benches/localized_mehlhorn.rs` measures mandatory-terminal `steiner_tree` workloads across four suites:

- **Grid size scaling** (`1k`, `16k`, `102k` nodes): `k = 2`, `5`, `10` localized terminals, plus medium-radius and corner-spread `k = 5` terminals.
- **Barabási–Albert scale-free graphs** (`16k`, `65k` nodes): localized low-degree, hub-centered, and random terminal sets.
- **Multi-community clustered graph** (`16k` nodes, 64 communities of 256 nodes): intra-community (`k = 2`, `5`, `10`), 2-community, and 5-community queries.
- **Edge-weight regimes** (`16k` grid, `k = 5` localized): continuous, tied integer, zero-cost mixed, and heavy-tailed weights.

For each workload it reports `settled_vertices` (`%n`), `scanned_edges` (single-pass Dijkstra, `%2m`), warm reused-`Solver` median/p95 latency, one-shot latency, and solution `objective` (`selected_nodes` / `selected_edges`). Graph generation, CSR warmup, and exploration-stat collection happen outside the timed loops.

### Verified early-terminating Mehlhorn results (Apple M5, `rustc 1.100.1 --release`)

Selected workloads comparing early-terminating online Kruskal Mehlhorn (`c106724`, `0.1.2`) against the previous full-traversal baseline (`5e66e2e`, which settled 100% of vertices and scanned 200% of half-edges for all $k \ge 3$):

| Workload | Nodes | $k$ | Settled (`%n`) | Reused median | One-shot median | Previous baseline (reused) | Internal speedup | Objective |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `grid_102k_k2_local` | 102,400 | 2 | 3 (0.003%) | 0.21 µs | 31.00 µs | — (bidir. fast path) | — | 1.9884 |
| `grid_102k_k5_local` | 102,400 | 5 | 8 (0.008%) | 0.58 µs | 31.92 µs | 10,157.8 µs | ~17,400× | 5.4980 |
| `grid_102k_k10_local` | 102,400 | 10 | 29 (0.028%) | 1.88 µs | 34.42 µs | 10,223.0 µs | ~5,450× | 16.8370 |
| `grid_102k_k5_medium` | 102,400 | 5 | 13,704 (13.4%) | 1,243.42 µs | 1,237.33 µs | 11,861.7 µs | 9.5× | 283.9258 |
| `grid_102k_k5_spread` | 102,400 | 5 | 88,039 (86.0%) | 9,287.79 µs | 9,575.00 µs | 10,897.5 µs | 1.17× | 1102.7160 |
| `ba_65k_k5_local` | 65,536 | 5 | 50 (0.08%) | 6.83 µs | 56.67 µs | 12,225.9 µs | ~1,790× | 10.3945 |
| `ba_65k_k5_hub` | 65,536 | 5 | 111 (0.17%) | 56.38 µs | 111.67 µs | 12,700.7 µs | ~225× | 4.7739 |
| `ba_65k_k10_local` | 65,536 | 10 | 605 (0.92%) | 141.25 µs | 182.96 µs | 12,159.8 µs | 86.1× | 28.5943 |
| `ba_65k_k5_random` | 65,536 | 5 | 2,293 (3.5%) | 689.58 µs | 673.46 µs | 12,326.5 µs | 17.9× | 26.6461 |
| `clustered_16k_k5_intra` | 16,384 | 5 | 57 (0.35%) | 3.50 µs | 19.50 µs | 1,843.6 µs | ~527× | 10.3601 |
| `clustered_16k_k5_2comm` | 16,384 | 5 | 512 (3.1%) | 24.12 µs | 40.29 µs | 1,867.8 µs | 77.4× | 21.8713 |
| `clustered_16k_k5_5comm` | 16,384 | 5 | 2,334 (14.2%) | 116.08 µs | 140.67 µs | 1,915.3 µs | 16.5× | 89.3975 |
| `weights_16k_k5_tied_int` | 16,384 | 5 | 14 (0.09%) | 0.75 µs | 13.25 µs | 1,312.3 µs | ~1,750× | 9.0000 |
| `weights_16k_k5_zero_mixed` | 16,384 | 5 | 64 (0.39%) | 3.67 µs | 17.12 µs | 1,574.0 µs | ~429× | 3.0000 |

Note: The internal speedups above compare early-terminating Mehlhorn against SteinerX's previous full-traversal implementation on identical workloads (all 34 workloads match objectives). External comparisons against NetworkX (`benchmarks/bench_mehlhorn.py`) are reported separately in [Steiner trees vs NetworkX](#steiner-trees-vs-networkx) and Panel (a) of `assets/benchmark_mehlhorn.png`.

## Directed trees vs HiGHS

Directed arborescence quality & MIP reduction vs `steinerpy` (HiGHS)

```bash
# Install the optional exact-MIP comparison environment once:
pixi install -e bench-exact

# Run the full cyclic + layered signaling DAG sweep (n = 60, 90, 120; 5 trials each):
pixi run -e bench-exact python benchmarks/compare_steinerpy.py --sizes 60 90 120 --trials 5
```

`benchmarks/compare_steinerpy.py` compares SteinerX's directed solvers (`DiSolver`, single-threaded) against [`steinerpy`](https://steinerpy.readthedocs.io/en/latest/guide/variants.html) `1.1.0`'s exact HiGHS MIP backend (`threads=1`) across two directed graph families:

- **`cyclic`:** directed Erdős–Rényi digraphs with a rooted spanning backbone and cycles (average out-degree $\approx 6$).
- **`layered_dag`:** 5-layer feed-forward signaling cascade DAGs (receptors $\to$ adaptors $\to$ kinases $\to$ downstream transcription factors), with mandatory terminals and prizes concentrated in downstream layers so unrooted solves must identify upstream branching roots.

For every instance, the script independently validates that SteinerX returns a feasible directed arborescence in the source NetworkX `DiGraph` with exact objective matching edge costs plus omitted prizes, verifies dual lower-bound soundness ($\text{LB} \le \text{OPT}$), and on all rooted instances (`DST` with $k = 10$ mandatory terminals and `DPCST` with ~25% prized nodes) applies certified reduced-cost arc elimination (`dual.reduced_costs <= dual.gap_upper_bound(sol.objective)`) before re-solving the pruned graph with HiGHS, asserting exact optimum preservation (`|OPT_pruned - OPT| <= 1e-5`).

### Verified directed exact-MIP results (Apple M5, Python 3.13, `steinerpy 1.1.0` / HiGHS, single-threaded)

| Topology | $n$ | $m$ | Mode | Exact Hits | Median Gap | Max Gap | SteinerX (ms) | HiGHS MIP (ms) | Speedup | Arcs Pruned | Pruned HiGHS (ms) | MIP Gain |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cyclic` | 60 | 345 | `DST(rooted)` | 2/5 | 1.17% | 10.47% | 0.101 | 71.70 | **787x** | 84.2% | 9.47 | **8.41x** |
| `cyclic` | 60 | 345 | `DPCST(rooted)` | 1/5 | 3.87% | 10.64% | 0.124 | 54.03 | **436x** | 55.8% | 30.31 | **1.53x** |
| `cyclic` | 60 | 345 | `DPCST(unrooted)` | 4/5 | 0.00% | 1.41% | 2.946 | 61.89 | **24x** | — | — | — |
| `cyclic` | 90 | 532 | `DST(rooted)` | 3/5 | 0.00% | 10.69% | 0.169 | 111.45 | **597x** | 85.1% | 21.21 | **5.68x** |
| `cyclic` | 90 | 532 | `DPCST(rooted)` | 2/5 | 0.03% | 0.86% | 0.212 | 134.25 | **687x** | 81.6% | 32.88 | **3.62x** |
| `cyclic` | 90 | 532 | `DPCST(unrooted)` | 4/5 | 0.00% | 0.58% | 7.076 | 198.48 | **26x** | — | — | — |
| `cyclic` | 120 | 712 | `DST(rooted)` | 4/5 | 0.00% | 9.88% | 0.104 | 145.63 | **1341x** | 90.8% | 11.36 | **12.27x** |
| `cyclic` | 120 | 712 | `DPCST(rooted)` | 3/5 | 0.00% | 2.38% | 0.343 | 136.07 | **673x** | 86.8% | 26.53 | **4.73x** |
| `cyclic` | 120 | 712 | `DPCST(unrooted)` | 2/5 | 0.05% | 1.51% | 14.421 | 478.89 | **31x** | — | — | — |
| `layered_dag` | 60 | 184 | `DST(rooted)` | 1/5 | 0.49% | 6.12% | 0.075 | 50.33 | **662x** | 68.9% | 15.13 | **4.50x** |
| `layered_dag` | 60 | 184 | `DPCST(rooted)` | 2/5 | 1.29% | 5.15% | 0.051 | 17.34 | **346x** | 78.1% | 13.31 | **1.11x** |
| `layered_dag` | 60 | 184 | `DPCST(unrooted)` | **5/5** | 0.00% | 0.00% | 0.274 | 69.74 | **255x** | — | — | — |
| `layered_dag` | 90 | 285 | `DST(rooted)` | 1/5 | 2.11% | 6.18% | 0.065 | 92.02 | **1424x** | 71.2% | 28.82 | **3.05x** |
| `layered_dag` | 90 | 285 | `DPCST(rooted)` | 3/5 | 0.00% | 2.49% | 0.066 | 30.89 | **406x** | 79.9% | 17.28 | **1.90x** |
| `layered_dag` | 90 | 285 | `DPCST(unrooted)` | 4/5 | 0.00% | 0.31% | 0.371 | 132.84 | **306x** | — | — | — |
| `layered_dag` | 120 | 366 | `DST(rooted)` | 2/5 | 0.07% | 9.80% | 0.064 | 86.76 | **1235x** | 68.7% | 31.35 | **3.90x** |
| `layered_dag` | 120 | 366 | `DPCST(rooted)` | 2/5 | 0.40% | 4.38% | 0.081 | 52.59 | **636x** | 74.3% | 28.26 | **1.88x** |
| `layered_dag` | 120 | 366 | `DPCST(unrooted)` | 2/5 | 0.28% | 1.09% | 0.537 | 244.03 | **486x** | — | — | — |

Across all 60 rooted instances, certified reduced-cost arc elimination removed **55.8%–90.8%** of arcs (median) with **0/60** changes to the exact HiGHS optimum, reducing downstream MIP solve times by **1.1x–12.3x**. Across all 30 unrooted instances, SteinerX matched the exact single-tree optimum on **21/30** cases with a maximum optimality gap of **1.51%**.

## Biological PKN & adversarial directed benchmark suite (`bench_directed.py`)

```bash
# Scaling, extractor tradeoffs, and DiBatchSolver multi-core scaling (no steinerpy required):
pixi run python benchmarks/bench_directed.py --suites scalability,extractors,batch --preset quick

# Full suite including steinerpy exact HiGHS MIP & Python heuristic (exact=False) comparisons:
pixi run -e bench-exact python benchmarks/bench_directed.py --suites all --preset quick
```

`benchmarks/generators.py` provides deterministic pure-NumPy (`PCG64`) directed generators across three realistic biological PKN topologies and two adversarial mathematical stress tests, plus biologically realistic clustered/heavy-tailed readout queries and three arc-cost regimes (`continuous`, OmniPath-style discrete `tiered` confidence costs, and `zero_mixed`):

| Topology | $n$ | $m$ | Avg Out | Max Out | Max In | Bidir % | Largest SCC % | Structural Role |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bio_bowtie_pkn` | 2,000 | 8,376 | 4.19 | 425 | 197 | 11.1% | 35.1% | OmniPath + CollecTRI bowtie (receptors $\to$ cyclic kinase core $\to$ TFs $\to$ leaf targets) |
| `bio_signaling_modules` | 1,984 | 5,729 | 2.89 | 16 | 8 | 1.1% | 9.4% | Reactome/SIGNOR parallel signaling cascades with crosstalk, local feedback & decoys |
| `bio_hybrid_ppi_grn` | 2,000 | 14,842 | 7.42 | 476 | 111 | 53.9% | 100.0% | STRING bidirectional PPI backbone overlaid with directed kinase/TF arcs |
| `directed_grid` | 1,980 | 7,742 | 3.91 | 4 | 4 | 100.0% | 100.0% | DIMACS-style asymmetric bidirected 2D grid (high dual degeneracy) |
| `shared_hub_trap` | 2,000 | 5,230 | 2.62 | 1,559 | 3 | 0.0% | 0.1% | Hierarchical shared-hub trap (adversarial worst case for shortest-path extraction) |

### Directed optimality gaps

Suite 1 compares fixed-root solutions against `steinerpy` with HiGHS in exact mode. The quick preset (seed 42) uses three trials for each of six graph and weight combinations per problem type. These are synthetic instances with 88–90 vertices.

| Problem | Matched optimum | Median gap | Worst gap |
|---|---:|---:|---:|
| Prize-collecting (DPCST) | 11/18 | 0.00% | 36.44% |
| Mandatory terminals (DST) | 7/18 | 1.79% | 40.28% |
| Both, pooled | 18/36 | 0.02% | 40.28% |

For each instance with positive optimal objective $O$, the gap is $100(U-O)/O$, where $U$ is the SteinerX objective. Medians use the individual gaps before rounding. A match means a gap of at most 0.0001%. The largest gap occurred on the shared-hub trap. No exact baseline was computed for the larger graphs in Suite 2.

The **dual gap** in the larger benchmarks uses $100(U-L)/U$, where $L$ is the fixed-root lower bound. It bounds potential savings as a fraction of the returned cost. It can be positive even for an optimal tree. The **objective ratio** compares two heuristics and says nothing by itself about optimality.

### Suite 1 — Biological & adversarial exact-MIP comparison (`n ≈ 90`, single-threaded HiGHS, `gap <= 1e-10` verified)

`Cone%` is the fraction of graph arcs removed structurally outside the causal diamond $V_{\text{cone}}$; `RC%` is the fraction of arcs *inside* $V_{\text{cone}}$ removed by certified reduced-cost filtering (`reduced_costs <= gap_upper_bound(ub)`); `E2EGain` includes SteinerX solving, dual export, filtering, reduced-graph construction, and the pruned HiGHS solve.

| Topology (weights) | $n$ | Mode | Exact | Med Gap | Max Gap | SteinerX (ms) | HiGHS (ms) | Speedup | Cone% | RC% | Tot Pruned | RedMIP (ms) | E2E Gain |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bio_bowtie_pkn (continuous)` | 90 | `DPCST` | 2/3 | 0.00% | 0.86% | 0.073 | 33.20 | **329x** | 29.7% | 79.0% | 85.3% | 18.52 | **3.18x** |
| `bio_bowtie_pkn (continuous)` | 90 | `DST` | 1/3 | 0.05% | 3.57% | 0.051 | 44.84 | **907x** | 38.2% | 74.3% | 84.1% | 8.57 | **5.15x** |
| `bio_bowtie_pkn (tiered)` | 90 | `DPCST` | **3/3** | 0.00% | 0.00% | 0.066 | 30.58 | **533x** | 29.2% | 74.0% | 81.4% | 10.18 | **2.96x** |
| `bio_bowtie_pkn (tiered)` | 90 | `DST` | 2/3 | 0.00% | 2.09% | 0.054 | 82.68 | **1525x** | 37.0% | 77.6% | 85.9% | 8.44 | **9.12x** |
| `bio_signaling_modules (continuous)` | 88 | `DPCST` | 1/3 | 1.03% | 1.46% | 0.047 | 16.15 | **326x** | 39.7% | 48.6% | 66.4% | 11.13 | **1.43x** |
| `bio_signaling_modules (continuous)` | 88 | `DST` | 1/3 | 2.64% | 22.58% | 0.035 | 31.80 | **855x** | 58.2% | 13.0% | 70.0% | 17.17 | **1.84x** |
| `bio_hybrid_ppi_grn (continuous)` | 90 | `DPCST` | 1/3 | 0.27% | 1.28% | 0.108 | 33.90 | **407x** | 0.0% | 88.5% | 88.5% | 15.22 | **3.71x** |
| `bio_hybrid_ppi_grn (continuous)` | 90 | `DST` | 2/3 | 0.00% | 3.89% | 0.061 | 91.35 | **1615x** | 0.0% | 81.9% | 81.9% | 20.28 | **4.47x** |
| `directed_grid (continuous)` | 90 | `DPCST` | **3/3** | 0.00% | 0.00% | 0.078 | 31.38 | **325x** | 0.0% | 69.6% | 69.6% | 17.37 | **1.63x** |
| `directed_grid (continuous)` | 90 | `DST` | 1/3 | 1.48% | 2.89% | 0.084 | 76.91 | **911x** | 0.0% | 40.1% | 40.1% | 48.72 | **1.25x** |
| `shared_hub_trap (continuous)` | 90 | `DPCST` | 1/3 | 21.52% | 36.44% | 0.049 | 26.17 | **539x** | 53.1% | 0.0% | 53.1% | 22.88 | **1.11x** |
| `shared_hub_trap (continuous)` | 90 | `DST` | 0/3 | 36.53% | 40.28% | 0.031 | 25.88 | **727x** | 73.9% | 0.0% | 73.9% | 17.98 | **1.43x** |

### Directed heuristics

Suite 2 compares SteinerX and `steinerpy` (`exact=False`) on the same synthetic graphs. Speedup is the median of the per-trial time ratios. An objective ratio below 1 favors SteinerX. Each quick-preset row summarizes three trials.

| Topology | $n$ | $m$ | Mode | SteinerX (ms) | `steinerpy` (ms) | Speedup | `SX / SP` Obj | SX Dual Gap |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `bio_bowtie_pkn` | 1,000 | 4,114 | `DPCST` | 0.866 | 31.48 | **42x** | **0.8698** | 0.37% |
| `bio_bowtie_pkn` | 1,000 | 4,101 | `DST` | 0.451 | 12.75 | **27x** | **0.9157** | 0.00% |
| `bio_signaling_modules` | 992 | 2,575 | `DPCST` | 0.095 | 7.67 | **81x** | **0.9532** | 0.00% |
| `bio_signaling_modules` | 992 | 2,585 | `DST` | 0.068 | 5.69 | **71x** | **0.9064** | 2.02% |
| `bio_hybrid_ppi_grn` | 1,000 | 7,351 | `DPCST` | 1.133 | 40.63 | **36x** | **0.8772** | 1.44% |
| `bio_hybrid_ppi_grn` | 1,000 | 7,369 | `DST` | 1.093 | 24.16 | **24x** | **0.9116** | 4.40% |
| `directed_grid` | 992 | 3,842 | `DPCST` | 0.467 | 38.55 | **74x** | **1.0000** | 0.00% |
| `directed_grid` | 992 | 3,842 | `DST` | 1.094 | 49.01 | **45x** | **0.6904** | 9.88% |
| `shared_hub_trap` | 1,000 | 2,611 | `DPCST` | 0.128 | 11.17 | **85x** | **0.7193** | 18.68% |
| `shared_hub_trap` | 1,000 | 2,611 | `DST` | 0.104 | 2.95 | **39x** | **0.7901** | 5.16% |

### Directed scaling

Suite 3 — Biological PKN scalability (`n = 1k..15k`, warm `DiSolver`, 50 heavy-tailed prizes, 3 unrooted reps)

| Topology | $n$ | $m$ | Prep (ms) | `DPCST` med/max (ms) | `DST` (ms) | `In`-Arb (ms) | `Cand(8)` (ms) | `Any(16)` (ms) | Dual Gap | Cone% | RC% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bio_bowtie_pkn` | 1,000 | 4,136 | 0.15 | 0.72 / 1.6 | 0.834 | 0.771 | 4.54 | 8.00 | 0.34% | 42.1% | 86.2% |
| `bio_bowtie_pkn` | 5,000 | 21,146 | 0.22 | 3.48 / 7.4 | 3.807 | 12.621 | 54.28 | 76.40 | 0.05% | 49.1% | 93.1% |
| `bio_bowtie_pkn` | 15,000 | 64,437 | 0.50 | 68.19 / 69.1 | 67.744 | 101.324 | 442.75 | 709.42 | 1.86% | 50.8% | 38.5% |
| `bio_signaling_modules` | 992 | 2,576 | 0.10 | 0.05 / 0.1 | 0.041 | 0.028 | 0.12 | 0.34 | 0.46% | 91.3% | 54.0% |
| `bio_signaling_modules` | 4,992 | 15,488 | 0.13 | 0.12 / 0.1 | 0.176 | 0.096 | 0.66 | 1.55 | 0.00% | 93.5% | 77.0% |
| `bio_signaling_modules` | 14,976 | 48,388 | 0.48 | 0.28 / 0.4 | 1.024 | 0.278 | 1.76 | 4.13 | 0.00% | 94.4% | 88.3% |
| `bio_hybrid_ppi_grn` | 1,000 | 7,334 | 0.09 | 3.63 / 9.1 | 1.657 | 4.936 | 23.82 | 69.12 | 1.33% | 0.0% | 76.3% |
| `bio_hybrid_ppi_grn` | 5,000 | 37,173 | 0.32 | 55.21 / 110.2 | 20.450 | 122.539 | 404.48 | 1,569.85 | 0.56% | 0.0% | 91.3% |

### Suite 4 & 5 — Extractor tradeoffs (`n = 1,000`), hysteresis sweep & `DiBatchSolver` scaling (`bio_bowtie_pkn`, `n = 5,000`)

- **Extractors (`reverse_sph` vs. `edmonds` vs. `best` vs. `shortest_path`):** On `shared_hub_trap`, `shortest_path` incurs **+29.0%** worse objective than `reverse_sph`; on `bio_hybrid_ppi_grn` and `directed_grid (tiered)`, `reverse_sph` also outperforms `edmonds` (**+6.2%–10.7%** worse). Portfolio mode `extractor="best"` (`Extractor::Best`) evaluates `reverse_sph` and `edmonds` against the same dual-ascent result (skipping `edmonds` automatically when `reverse_sph` already matches the dual bound), strictly dominating both extractors at negligible overhead (`0.04–3.48 ms` vs. `0.05–3.70 ms`) and lowering mean biological optimality gap across 60 exact HiGHS instances from **0.60%** to **0.32%** (`41/60` exact vs. `38/60`).
- **Dual-ascent scheduling hysteresis sweep (60 exact HiGHS refs + large PKN latencies):**

| Hysteresis | `reverse_sph` Exact | `reverse_sph` Bio Mean Gap | `best` Exact | `best` Bio Mean Gap | Bowtie 5k | Bowtie 15k | Hybrid 5k (med / max) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | 38/60 | 0.76% | 41/60 | 0.48% | 13.11 ms | 60.5 ms | 220.7 / 254.1 ms |
| **`1.1` (default)** | **38/60** | **0.60%** | **41/60** | **0.32%** | **5.78 ms** | **29.1 ms** | **45.8 / 86.1 ms** |
| `1.25` | 35/60 | 0.76% | 39/60 | 0.40% | 5.82 ms | 40.0 ms | 47.0 / 88.0 ms |
| `1.5` | 36/60 | 0.84% | 40/60 | 0.53% | 6.41 ms | 26.8 ms | 45.6 / 78.1 ms |

- **Parallel batches (`bio_bowtie_pkn`, `n = 5,000`, `m = 21,254`):**
  - `Rooted DPCST (Q=64)`: `436.5 ms` (1w) $\to$ `240.8 ms` (2w, **1.81x**) $\to$ `136.2 ms` (4w, **3.21x**) $\to$ `94.3 ms` (8w, **4.63x**, **`678.6 QPS`**), bit-for-bit identical objectives.
  - `Cand(8) DPCST (Q=16)`: `908.8 ms` (1w) $\to$ `523.9 ms` (2w, **1.73x**) $\to$ `314.8 ms` (4w, **2.89x**) $\to$ `201.7 ms` (8w, **4.51x**, **`79.3 QPS`**).

## Large-scale biological networks and capacity limits

```bash
# Synthetic biological frontier (offline, runs native Rust bench in isolated subprocesses):
pixi run python benchmarks/bench_large_scale.py --suites undirected,directed,regimes,planted --preset full

# Real human STRING v12.0 interactome (CC BY 4.0; downloads ~79 MB on demand into gitignored benchmarks/data/):
pixi run python benchmarks/bench_large_scale.py --suites string --timeout 60
```

`benchmarks/bench_large_scale.py` runs the zero-dependency Rust harness `benches/scale_frontier.rs` with one `(topology, size, regime, root_mode)` per fresh subprocess so OS peak RSS (`getrusage`) and live graph RSS (`mach_task_basic_info` / `/proc/self/statm`) stay uncontaminated. All results below were measured on a **32 GB Apple M5** (`macOS-27.2.1-arm64`, `rustc 1.100.1 --release`).

### Plain-language summary

- **Undirected networks (STRING, BioGRID, co-expression, knowledge graphs):** Memory is the main scaling factor (~33–37 B/edge for the immutable `Graph` + CSR, ~55–205 B/edge peak RSS depending on prize density). The full unfiltered human **STRING v12.0** interactome (19,622 proteins, 6.86M unique edges) solves in **~1–2 s** (~0.5 GB RAM) for 20–500 hit genes, or **~15–18 s** (<1 GB RAM) when every protein carries a score. On sparse/omics queries, synthetic scale-free graphs up to **50M edges (10M nodes)** solve in **0.3–2.9 s** using **2.7–3.3 GB RAM**.
- **Directed networks (OmniPath, Reactome, TF–target GRNs):** Memory use is small (<100 MB on typical human networks), so runtime depends mainly on how strongly connected (cyclic) the network is. Mostly feed-forward signaling pathways scale to **millions of arcs** in **milliseconds**; mixed signaling + GRN bowties with cyclic kinase cores scale to **~150k nodes / 666k arcs** in **~5 s**; heavily bidirectional PPI+GRN hybrids scale to **~60k nodes / 450k arcs** in **~4 s**. Searching multiple candidate or automatic roots scales roughly linearly with the number of roots tested.

### Real human STRING v12.0 interactome

Data adapted from the [STRING database](https://string-db.org/) v12.0 (`9606.protein.links.v12.0.txt.gz`), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Symmetric pairs `(A, B)` / `(B, A)` are deduplicated to unique undirected edges and transformed from `combined_score` with edge cost $-\ln(\text{score} / 1000)$ (clipped to `[1e-4, 0.9999]`).

| STRING Cutoff | $n$ | $m$ (unique) | Regime | Build | Cold | Warm Median | Graph RSS | Peak RSS | B/edge | Selected Nodes |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `>= 900` | 19.6k | 100.9k | `omics_500` | 0.6 ms | 39.3 ms | 39.0 ms | 6.2 MB | 15.4 MB | 160 | 820 |
| `>= 900` | 19.6k | 100.9k | `dense_100pct` | 0.6 ms | 113.2 ms | 93.0 ms | 5.8 MB | 21.7 MB | 225 | 9,339 |
| `>= 900` | 19.6k | 100.9k | `mandatory_20` | 0.5 ms | 5.1 ms | 3.6 ms | 6.1 MB | 7.7 MB | 80 | 91 |
| `>= 700` | 19.6k | 236.9k | `omics_500` | 1.3 ms | 123.8 ms | 112.5 ms | 10.4 MB | 27.0 MB | 119 | 1,129 |
| `>= 700` | 19.6k | 236.9k | `dense_100pct` | 2.3 ms | 439.8 ms | 381.3 ms | 10.4 MB | 37.9 MB | 168 | 12,899 |
| `>= 700` | 19.6k | 236.9k | `mandatory_20` | 1.7 ms | 12.4 ms | 23.1 ms | 12.6 MB | 13.8 MB | 61 | 107 |
| `>= 400` | 19.6k | 929.5k | `omics_500` | 7.6 ms | 748.2 ms | 850.4 ms | 31.9 MB | 82.7 MB | 93 | 1,450 |
| `>= 400` | 19.6k | 929.5k | `dense_100pct` | 4.7 ms | 1.40 s | 1.53 s | 31.6 MB | 113.2 MB | 128 | 17,612 |
| `>= 400` | 19.6k | 929.5k | `mandatory_20` | 5.5 ms | 37.7 ms | 39.6 ms | 31.8 MB | 33.2 MB | 37 | 102 |
| **`>= 150` (full)** | **19.6k** | **6.86M** | `mandatory_20` | 32.4 ms | 296.1 ms | **240.0 ms** | 212.7 MB | **214.2 MB** | **33** | 116 |
| **`>= 150` (full)** | **19.6k** | **6.86M** | `sparse_20` | 40.4 ms | 1.26 s | **1.11 s** | 212.9 MB | **525.8 MB** | **80** | 116 |
| **`>= 150` (full)** | **19.6k** | **6.86M** | `omics_500` | 35.4 ms | 1.86 s | **2.05 s** | 212.5 MB | **547.6 MB** | **84** | 1,510 |
| **`>= 150` (full)** | **19.6k** | **6.86M** | `dense_25pct` | 34.5 ms | 8.23 s | **11.46 s** | 212.5 MB | **812.1 MB** | **124** | 7,417 |
| **`>= 150` (full)** | **19.6k** | **6.86M** | `dense_100pct` | 37.1 ms | 16.76 s | **17.99 s** | 212.5 MB | **749.8 MB** | **115** | 19,246 |

- **Python API (`Graph.from_arrays` + `Solver`) on STRING v12.0:**
  - `>= 700` (236.9k edges): build **3.6 ms**, `omics_500` warm **98.2 ms**, `dense_100pct` **195.2 ms**, peak **77.1 MB**.
  - `>= 400` (929.5k edges): build **8.5 ms**, `omics_500` warm **613.0 ms**, `dense_100pct` **1.41 s**, peak **165.8 MB**.
  - `>= 150` (6.86M edges): build **61.6 ms**, `omics_500` warm **2.87 s**, `dense_100pct` **15.11 s**, peak **939.5 MB**.
- **Bidirected `DiSolver` stress test on STRING (expanded to antiparallel arcs, giant SCC):**
  - `>= 900` (201.7k arcs): `sparse_20` **335.0 ms** (16.0 MB, **0.21%** dual gap); `omics_200` **433.0 ms** (16.1 MB, **0.13%** dual gap).
  - `>= 700` (473.9k arcs): `sparse_20` **1.91 s** (32.7 MB, **0.04%** dual gap); `omics_200` **2.15 s** (33.1 MB, **0.09%** dual gap).

### Undirected biological frontier (up to 50M edges)

| Topology | Regime | $n$ | $m$ | Build | Solve (warm / 1q) | Graph RSS | Peak RSS | B/edge | Selected Nodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bio_ppi_scalefree` | `sparse_20` | 1.00M | 5.00M | 33.6 ms | 38.0 ms | 177.7 MB | 283.6 MB | 60 | 54 |
| `bio_ppi_scalefree` | `sparse_20` | 4.00M | 20.00M | 176.0 ms | 186.5 ms | 704.1 MB | 1.11 GB | 58 | 68 |
| `bio_ppi_scalefree` | `sparse_20` | **10.00M** | **50.00M** | 579.0 ms | **324.8 ms** *(1q)* | 1.76 GB | **2.66 GB** | **56** | 56 |
| `bio_ppi_scalefree` | `omics_500` | 1.00M | 5.00M | 33.7 ms | 708.0 ms | 177.7 MB | 424.5 MB | 89 | 1,093 |
| `bio_ppi_scalefree` | `omics_500` | 4.00M | 20.00M | 189.1 ms | 2.43 s | 704.1 MB | 1.50 GB | 79 | 1,248 |
| `bio_ppi_scalefree` | `omics_500` | **10.00M** | **50.00M** | 522.5 ms | **2.88 s** *(1q)* | 1.76 GB | **3.26 GB** | **69** | 1,204 |
| `bio_ppi_scalefree` | `mandatory_20` | 4.00M | 20.00M | 157.2 ms | 174.4 ms | 837.7 MB | 973.6 MB | 51 | 104 |
| `bio_ppi_scalefree` | `dense_25pct` | 500k | 5.00M | — | 5.53 s | — | 801.9 MB | 168 | 147,262 |
| `bio_ppi_scalefree` | `dense_100pct` | 1.00M | 5.00M | 36.3 ms | 15.18 s *(1q)* | 177.7 MB | 1.01 GB | 212 | 905,074 |
| `bio_modular_pathways` | `omics_500` | 4.00M | 19.96M | 29.7 ms | 16.96 s | 825.5 MB | 1.99 GB | 105 | 884 |
| `bio_modular_pathways` | `dense_25pct` | 1.25M | 6.23M | 9.9 ms | 11.24 s | 259.4 MB | 1.28 GB | 215 | 330,844 |
| `bio_dense_ppi` | `omics_500` | 20k | 10.00M | 36.9 ms | 463.9 ms | 728.6 MB | 923.3 MB | 97 | 788 |
| `bio_dense_ppi` | `dense_100pct` | 20k | 10.00M | 38.5 ms | 4.35 s | 728.6 MB | 1.35 GB | 141 | 20,000 |

### Directed biological PKN frontier

| Topology | Regime | Root | $n$ | $m$ | Build | Cold | Warm Median | Peak RSS | Certified Dual Gap | Selected Nodes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bio_signaling_modules` | `sparse_20` | `fixed` | 1.50M | 4.75M | 24.7 ms | 1.9 ms | 0.2 ms | 272.4 MB | 1.06% | 22 |
| `bio_signaling_modules` | `omics_200` | `fixed` | **3.00M** | **9.54M** | 50.6 ms | 3.4 ms | **0.5 ms** | 542.3 MB | **0.36%** | 190 |
| `bio_signaling_modules` | `omics_500` | `fixed` | 800k | 2.53M | 13.2 ms | 1.7 ms | 0.7 ms | 147.7 MB | 1.10% | 473 |
| `bio_signaling_modules` | `omics_200` | `cand8` | 800k | 2.53M | 3.2 ms | 12.0 ms | 0.7 ms | 156.3 MB | — | 261 |
| `bio_bowtie_pkn` | `sparse_20` | `fixed` | 50k | 216.6k | 0.2 ms | 650.9 ms | 764.5 ms | 20.3 MB | 0.93% | 39 |
| `bio_bowtie_pkn` | `sparse_20` | `fixed` | **150k** | **666.4k** | 4.1 ms | 5.33 s | **4.61 s** | 55.7 MB | **0.53%** | 40 |
| `bio_bowtie_pkn` | `omics_200` | `fixed` | **150k** | **666.4k** | 4.2 ms | 6.70 s | **5.91 s** | 55.8 MB | **0.47%** | 277 |
| `bio_bowtie_pkn` | `omics_500` | `fixed` | **150k** | **666.4k** | 4.1 ms | 7.63 s | **6.54 s** | 55.9 MB | **0.39%** | 668 |
| `bio_bowtie_pkn` | `omics_200` | `cand8` | 50k | 216.6k | 0.3 ms | 6.49 s | 5.98 s | 21.5 MB | — | 287 |
| `bio_bowtie_pkn` | `omics_200` | `any16` | 50k | 216.6k | 0.3 ms | 17.31 s | 16.82 s | 24.7 MB | — | 286 |
| `bio_hybrid_ppi_grn` | `omics_200` | `fixed` | 20k | 149.4k | 0.2 ms | 528.7 ms | 380.3 ms | 15.2 MB | 1.10% | 321 |
| `bio_hybrid_ppi_grn` | `omics_200` | `fixed` | **60k** | **448.8k** | 2.6 ms | 19.74 s | **4.02 s** | 37.1 MB | **1.50%** | 295 |
| `bio_hybrid_ppi_grn` | `omics_500` | `fixed` | **60k** | **448.8k** | 0.6 ms | 17.56 s | **2.80 s** | 37.0 MB | **1.54%** | 712 |
| `bio_hybrid_ppi_grn` | `omics_200` | `cand8` | 20k | 149.4k | 0.2 ms | 12.42 s | 11.15 s | 16.0 MB | — | 292 |

### Prize-regime phase sweep ($\beta$ scaling)

- **Undirected `bio_ppi_scalefree` ($n = 500\text{k}, m = 5.00\text{M}$):** `beta_low` (0% collected) **18.1 ms** (261 MB) → `beta_mid` (82% collected) **468.1 ms** (376 MB) → `beta_high` (100% collected) **424.7 ms** (409 MB); `omics_2pct` (10k prizes, 86% collected) **1.60 s** (507 MB); `dense_25pct` **5.53 s** (802 MB); `dense_100pct` **11.62 s** (747 MB); `mandatory_20` **25.6 ms** (197 MB); `mandatory_200` **134.4 ms** (201 MB).
- **Directed `bio_bowtie_pkn` ($n = 50\text{k}, m = 219.8\text{k}$, fixed root):** `beta_low` **2.0 ms** (0.00% dual gap) → `beta_mid` **413.0 ms** (0.12% dual gap) → `beta_high` **455.4 ms** (0.47% dual gap); `mandatory_20` **596.3 ms** (0.34% dual gap); `mandatory_100` **703.5 ms** (0.66% dual gap).

### Planted-pathway recovery and how optimality is checked at scale

Exact MIP solvers (`steinerpy` / HiGHS) cannot run on million-edge graphs. At large scale, solution quality is checked in two independent ways without a MIP solver:

1. **Certified dual lower bounds (directed, fixed root):** Every fixed-root directed solve returns `solution.dual_bound` ($L \le \text{OPT}$), computed with directed-rounding-safe arithmetic. The reported dual gap $100(U - L)/L$ is a valid mathematical upper bound on distance from the true optimum at any graph size.
2. **Planted ground-truth pathways (undirected & directed, up to 10M edges):** A 40-node branching signaling tree $T^{\ast}$ is embedded inside a large biological background with 1,000 decoy prizes. In `exact` mode, every planted edge costs `0.05–0.10` (total tree cost $\le 3.9$), every background edge costs $\ge 4.5$, decoy prizes are `0.1–0.8`, and planted leaf prizes are `6.0–10.0`. Adding any decoy vertex costs at least one background edge ($\ge 4.5$) for at most $0.8$ prize, and using any background chord exceeds the cost of the entire planted tree—so $T^{\ast}$ is provably the unique global optimum by construction. This verifies large-scale signal recovery rather than worst-case adversarial performance; `hard` mode keeps the generator's natural overlapping background costs (`[0.4, 5.0]`) against planted edges (`[0.15, 0.45]`).

| Kind | Topology | Mode | $m$ | Solve | Peak RSS | Gap vs. Planted | Dual Gap | Node F1 | Edge F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `planted_undirected` | `bio_ppi_scalefree` | `exact` | 1.00M | 5.4 ms | 41.8 MB | 0.00% | — | 1.000 | 1.000 |
| `planted_undirected` | `bio_ppi_scalefree` | `exact` | 5.00M | 28.0 ms | 183.7 MB | 0.00% | — | 1.000 | 1.000 |
| `planted_undirected` | `bio_ppi_scalefree` | `exact` | **10.00M** | **62.8 ms** | 361.9 MB | **0.00%** | — | **1.000** | **1.000** |
| `planted_undirected` | `bio_ppi_scalefree` | `hard` | 5.00M | 27.5 ms | 183.8 MB | 0.00% | — | 1.000 | 1.000 |
| `planted_directed` | `bio_signaling_modules` | `exact` | **2.53M** | **15.6 ms** | 151.7 MB | **0.00%** | **0.00%** | **1.000** | **1.000** |
| `planted_directed` | `bio_bowtie_pkn` | `exact` | **1.09M** | **24.0 ms** | 82.2 MB | **0.00%** | **0.00%** | **1.000** | **1.000** |
| `planted_directed` | `bio_bowtie_pkn` | `hard` | 522.7k | 9.8 ms | 39.8 MB | 0.00% | 0.00% | 1.000 | 1.000 |
