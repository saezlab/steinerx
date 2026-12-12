# SteinerX benchmarks

Correctness tests answer whether a result satisfies the problem and has the expected objective. Run those with `cargo test` as the Rust core takes shape. Benchmarks report performance from optimized builds and run separately. [Cargo test documentation](https://doc.rust-lang.org/cargo/commands/cargo-test.html) · [Cargo bench documentation](https://doc.rust-lang.org/cargo/commands/cargo-bench.html)

## Compare strong pruning on identical inputs

```bash
python3 benchmarks/compare_strong_prune.py
```

From the SteinerX root, this builds both implementations in optimized mode and runs them seven times each, alternating which runs first. The Rust benchmark supplies the graph, costs, prizes, and candidate nodes and edges to the pinned C++ reference. Each JSON line records the toolchains, workload, matching objective, timings, and ratio of median latencies.

Both timers include candidate adjacency construction, dynamic programming, and result construction. Graph and candidate setup and objective scoring happen outside the timers. The Rust timer also includes validation of the prize vector through the public Rust entry point. The C++ driver exposes the original pruning stage in a temporary build so both implementations start after GW growth.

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

The timer covers `strong_prune`, including prize validation, candidate adjacency construction, dynamic programming, and result construction. Graph and candidate setup, warmup samples, and result destruction are outside the reported timings. Record the machine and `rustc -Vv` alongside saved results. Compare these numbers against other runs of the pruning benchmark.

## Extend the comparison to full solves

1. Implement GW growth and verify its event ordering against the [exact regression cases](../docs/design.md#gw-correctness-checks). Connect it to strong pruning for the first complete solve.
2. Give the Rust and C++ drivers the same inputs and run both with strong pruning in optimized builds on the same host. Record Rust graph preparation separately from solve time. Use GW pruning for a separate like-for-like comparison once that stage is available.
3. Add a Python benchmark once the Python entry points are ready. Measure repeated-solve throughput independently of one-shot latency.
