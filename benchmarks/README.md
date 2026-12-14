# SteinerX benchmarks

Correctness tests answer whether a result satisfies the problem and has the expected objective. Run those with `cargo test` as the Rust core takes shape. Benchmarks report performance from optimized builds and run separately. [Cargo test documentation](https://doc.rust-lang.org/cargo/commands/cargo-test.html) · [Cargo bench documentation](https://doc.rust-lang.org/cargo/commands/cargo-bench.html)

## Reproducible scalability benchmarks and plots

The scalability suite decouples measurement (`benchmarks/run_scalability.py`) from figure rendering (`benchmarks/plot_scalability.py`) and uses an optional Pixi `bench` environment (`matplotlib-base` + `scipy`) pinned in `pixi.lock`:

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

### Native full solve (`compare_full_solve.py --pruning both`, 7 alternating runs)

| Workload | Mode | Nodes / Edges | `pcst_fast` Median (ms) | SteinerX Median (ms) | Speedup | `pcst_fast` RSS (KB) | SteinerX RSS (KB) | `pcst_fast` Obj | SteinerX Obj |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `small_grid` | strong | 256 / 480 | 0.129 | 0.083 | **1.55x** | 2592 | 2768 | 102.0 | 97.0 |
| `large_grid` | strong | 16384 / 32512 | 10.100 | 8.077 | **1.25x** | 17024 | 14032 | 7953.0 | 7956.0 |
| `repeated_queries` | strong | 2304 / 4512 | 1.386 | 1.100 | **1.26x** | 5728 | 4544 | 1136.0 | 1134.0 |
| `sparse_prizes` | strong | 16384 / 32512 | 10.246 | 9.098 | **1.13x** | 17488 | 15552 | 574.0 | 574.0 |
| `rooted_grid` | strong | 4096 / 8064 | 3.050 | 2.723 | **1.12x** | 6272 | 7968 | 2049.0 | 2065.0 |
| `forest_grid` | strong | 4096 / 8064 | 2.115 | 1.582 | **1.34x** | 6192 | 5520 | 1989.0 | 2006.0 |
| `small_grid` | gw | 256 / 480 | 0.121 | 0.080 | **1.52x** | 2560 | 2768 | 107.0 | 102.0 |
| `large_grid` | gw | 16384 / 32512 | 9.817 | 8.038 | **1.22x** | 16848 | 13952 | 7978.0 | 7983.0 |
| `repeated_queries` | gw | 2304 / 4512 | 1.357 | 1.097 | **1.24x** | 5552 | 5904 | 1136.0 | 1134.0 |
| `sparse_prizes` | gw | 16384 / 32512 | 9.994 | 9.148 | **1.09x** | 22384 | 15568 | 881.0 | 881.0 |
| `rooted_grid` | gw | 4096 / 8064 | 3.028 | 2.704 | **1.12x** | 6144 | 7632 | 2051.0 | 2069.0 |
| `forest_grid` | gw | 4096 / 8064 | 2.062 | 1.554 | **1.33x** | 6032 | 5472 | 1990.0 | 2009.0 |

Note: Small objective differences on integer-weighted grid workloads arise from legitimate pairing-heap tie-breaking among simultaneous equal-cost merges (for example, SteinerX finds lower-cost trees on `small_grid` and `repeated_queries` and exact-matches `sparse_prizes`). Perturbing those same six grids to break exact ties yields 12/12 exact parity with `pcst_fast`; see [Validate parity and solution quality](#validate-parity-and-solution-quality) below, alongside the exact-arithmetic dual invariant checks in `src/growth_tests.rs`.

### Strong pruning stage (`compare_strong_prune.py`, 7 alternating runs)

| Workload | Graph / Candidate Nodes | `pcst_fast` Median (ms) | SteinerX Median (ms) | Speedup | Objective |
|---|---:|---:|---:|---:|---:|
| `small_candidate` | 65536 / 256 | 0.069 | 0.004 | **15.54x** | 47383.0 |
| `full_candidate` | 65536 / 65536 | 2.658 | 0.729 | **3.64x** | 35471.0 |

### Python API (`compare_python.py --pruning strong`, Python 3.13.18 / NumPy 2.5.5, native C++ fallback)

| Workload | NumPy Prep (ms) | NumPy Warm (ms) | Labeled Warm (ms) | Labeled / NumPy | Native C++ `pcst_fast` (ms) | NumPy vs C++ |
|---|---:|---:|---:|---:|---:|---:|
| `small_grid` | 0.006 | 0.082 | 0.075 | 0.91x | 0.293 | **3.57x** |
| `large_grid` | 0.069 | 8.379 | 8.575 | 1.02x | 10.040 | **1.20x** |
| `repeated_queries` | 0.012 | 1.104 | 1.129 | 1.02x | 1.385 | **1.25x** |
| `sparse_prizes` | 0.061 | 9.433 | 9.462 | 1.00x | 10.215 | **1.08x** |
| `rooted_grid` | 0.017 | 2.776 | 2.794 | 1.01x | 3.024 | **1.09x** |
| `forest_grid` | 0.018 | 1.682 | 1.653 | 0.98x | 2.120 | **1.26x** |

## Validate parity and solution quality

```bash
python3 benchmarks/verify_parity.py
# or via Pixi:
pixi run verify-parity
```

Pass `--json` for machine-readable output or `--reference /path/to/pcst_fast` to point at a clean checkout of the pinned commit elsewhere.

The suite runs 440 batched comparisons (220 graphs × both `strong` and `gw` pruning) against pinned `pcst_fast` across three groups:

- **Continuous-weight parity (300 cases):** Perturbed versions of the six benchmark grids, Erdős–Rényi random graphs, Barabási–Albert scale-free hubs, continuous 2D grids (dense and sparse prizes), DIMACS-style 2D Euclidean k-NN geometric graphs, multi-community clustered-bridge graphs, and large sparse-terminal GraphRAG graphs (`n = 1000..2000`), spanning unrooted trees, rooted trees, and multi-tree forests. In this regime event times are distinct, so SteinerX is asserted to match `pcst_fast` identically on selected `node_ids`, selected `edge_ids`, `node_count`, `edge_count`, and `objective` (`rel_tol = 1e-9`).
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
| `tied_benchmarks` | tied | 2/12 | 2/12 | 4 | 6 | -0.5299% | 4.9020% |
| `tied_barabasi_albert` | tied | 23/60 | 31/60 | 12 | 17 | +0.0460% | 4.8387% |
| `tied_dimacs_geometric` | tied | 3/48 | 34/48 | 12 | 2 | -0.3022% | 2.0000% |

Result: **320/320** exact-regime cases match `pcst_fast` identically across both pruning modes, and all **120/120** tied discrete-weight cases are feasible with slightly lower mean objective on average.

## Compare strong pruning on identical inputs

```bash
python3 benchmarks/compare_strong_prune.py
```

From the SteinerX root, this builds both implementations in optimized mode and runs them seven times each, alternating which runs first. The Rust benchmark supplies the graph, costs, prizes, and candidate nodes and edges to the pinned C++ reference. Each JSON line records the toolchains, workload, matching objective, timings, and ratio of median latencies.

Both timers include candidate adjacency construction, dynamic programming, and result construction. Graph and candidate setup and objective scoring happen outside the timers. The Rust timer also includes validation of the problem through the public Rust entry point. The C++ driver exposes the original pruning stage in a temporary build so both implementations start after GW growth.

The runner requires Rust, Python 3, and a GNU-compatible C++ compiler. Set `CXX` to select the compiler or pass `--reference /path/to/pcst_fast` to use a clean checkout of the pinned commit elsewhere.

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

## Measure localized Mehlhorn Steiner trees

```bash
pixi run bench-mehlhorn-local
# or with JSON output / workload filter:
cargo bench --bench localized_mehlhorn --features bench-internals -- --bench --json --filter grid_102k

# Re-render the 3-panel README Mehlhorn figure (assets/benchmark_mehlhorn.png):
pixi run -e bench plot-mehlhorn
```

`benches/localized_mehlhorn.rs` measures mandatory-terminal `steiner_tree` workloads across four suites:

- **Grid size scaling** (`1k`, `16k`, `102k` nodes): `k = 2`, `5`, `10` localized terminals, plus medium-radius and corner-spread `k = 5` terminals.
- **Barabási–Albert scale-free graphs** (`16k`, `65k` nodes): localized low-degree, hub-centered, and random terminal sets.
- **Multi-community clustered graph** (`16k` nodes, 64 communities of 256 nodes): intra-community (`k = 2`, `5`, `10`), 2-community, and 5-community queries.
- **Edge-weight regimes** (`16k` grid, `k = 5` localized): continuous, tied integer, zero-cost mixed, and heavy-tailed weights.

For each workload it reports `settled_vertices` (`%n`), `scanned_edges` (single-pass Dijkstra, `%2m`), warm reused-`Solver` median/p95 latency, one-shot latency, and solution `objective` (`selected_nodes` / `selected_edges`). Graph generation, CSR warmup, and exploration-stat collection happen outside the timed loops.

### Verified early-terminating Mehlhorn results (Apple M5, `rustc 1.100.1 --release`)

Selected workloads comparing early-terminating online Kruskal Mehlhorn (`d1e25c1`) against the previous full-traversal baseline (`5e66e2e`, which settled 100% of vertices and scanned 200% of half-edges for all $k \ge 3$):

| Workload | Nodes | $k$ | Settled (`%n`) | Reused median | One-shot median | Previous baseline (reused) | Internal speedup | Objective |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `grid_102k_k2_local` | 102,400 | 2 | 3 (0.003%) | 0.13 µs | 8.21 µs | — (bidir. fast path) | — | 1.9884 |
| `grid_102k_k5_local` | 102,400 | 5 | 8 (0.008%) | 0.29 µs | 9.17 µs | 10,157.8 µs | ~34,800× | 5.4980 |
| `grid_102k_k10_local` | 102,400 | 10 | 29 (0.028%) | 0.96 µs | 11.08 µs | 10,223.0 µs | ~10,700× | 16.8370 |
| `grid_102k_k5_medium` | 102,400 | 5 | 13,704 (13.4%) | 1,156.9 µs | 1,164.8 µs | 11,861.7 µs | 10.3× | 283.9258 |
| `grid_102k_k5_spread` | 102,400 | 5 | 88,039 (86.0%) | 8,976.6 µs | 8,965.0 µs | 10,897.5 µs | 1.21× | 1102.7160 |
| `ba_65k_k5_local` | 65,536 | 5 | 50 (0.08%) | 5.50 µs | 38.92 µs | 12,225.9 µs | ~2,220× | 10.3945 |
| `ba_65k_k5_hub` | 65,536 | 5 | 111 (0.17%) | 48.83 µs | 79.17 µs | 12,700.7 µs | ~260× | 4.7739 |
| `ba_65k_k10_local` | 65,536 | 10 | 605 (0.92%) | 136.79 µs | 168.08 µs | 12,159.8 µs | ~89× | 28.5943 |
| `ba_65k_k5_random` | 65,536 | 5 | 2,293 (3.5%) | 677.75 µs | 724.83 µs | 12,326.5 µs | 18.2× | 26.6461 |
| `clustered_16k_k5_intra` | 16,384 | 5 | 57 (0.35%) | 2.79 µs | 14.25 µs | 1,843.6 µs | ~660× | 10.3601 |
| `clustered_16k_k5_2comm` | 16,384 | 5 | 512 (3.1%) | 18.88 µs | 30.67 µs | 1,867.8 µs | ~99× | 21.8713 |
| `clustered_16k_k5_5comm` | 16,384 | 5 | 2,334 (14.2%) | 139.13 µs | 149.38 µs | 1,915.3 µs | 13.8× | 89.3975 |
| `weights_16k_k5_tied_int` | 16,384 | 5 | 14 (0.09%) | 0.46 µs | 11.25 µs | 1,312.3 µs | ~2,860× | 9.0000 |
| `weights_16k_k5_zero_mixed` | 16,384 | 5 | 64 (0.39%) | 1.92 µs | 13.17 µs | 1,574.0 µs | ~820× | 3.0000 |

Note: The internal speedups above compare early-terminating Mehlhorn against SteinerX's previous full-traversal implementation on identical workloads (all 34 workloads match objectives). External comparisons against NetworkX (`benchmarks/bench_mehlhorn.py`) are reported separately in the root [README](../README.md) and Panel (a) of `assets/benchmark_mehlhorn.png`.
