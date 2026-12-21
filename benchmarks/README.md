# SteinerX benchmarks

[Back to SteinerX](../README.md)

| Workload | Results and reproduction |
|---|---|
| Prize-collecting trees and forests | [Python vs C++](#python-solve-times) · [Native runs and memory](#native-solve-times) · [Solution quality](#validate-parity-and-solution-quality) · [Scaling plots](#reproducible-scalability-benchmarks-and-plots) |
| Mandatory-terminal trees | [NetworkX comparison](#steiner-trees-vs-networkx) · [Localized searches](#measure-localized-mehlhorn-steiner-trees) |
| Directed trees | [Optimality gaps](#directed-optimality-gaps) · [Exact solver and filtering](#directed-trees-vs-highs) · [Heuristic comparison](#directed-heuristics) · [Larger graphs and batches](#directed-scaling) |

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
3. `fig3_density_and_sparsity`: Edge-density sensitivity ($\bar{d} \in \{3, 6, 12, 24, 48\}$) and terminal-sparsity sweeps for both Barabási–Albert and 2D Grid (sparse GraphRAG 5 terminals → dense), comparing Rust and Python NumPy across `strong` and `gw` pruning.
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

For every instance, the script independently validates that SteinerX returns a feasible directed arborescence in the source NetworkX `DiGraph` with exact objective matching edge costs plus omitted prizes, verifies dual lower-bound soundness ($\text{LB} \le \text{OPT}$), and on all rooted instances (`DST` with $k = 10$ mandatory terminals and `DPCST` with $\sim 25\%$ prized nodes) applies certified reduced-cost arc elimination (`dual.reduced_costs <= dual.gap_upper_bound(sol.objective)`) before re-solving the pruned graph with HiGHS, asserting exact optimum preservation (`|OPT_pruned - OPT| <= 1e-5`).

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
