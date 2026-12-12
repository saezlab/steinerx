# SteinerX benchmarks

Correctness tests answer whether a result satisfies the problem and has the expected objective. Run those with `cargo test` as the Rust core takes shape. Benchmarks report performance from optimized builds and run separately. [Cargo test documentation](https://doc.rust-lang.org/cargo/commands/cargo-test.html) · [Cargo bench documentation](https://doc.rust-lang.org/cargo/commands/cargo-bench.html)

## Run the reference baseline

From the SteinerX repository root, with the workbench's pinned `pcst_fast` checkout next to it, run:

```bash
python3 benchmarks/run_reference.py
```

Use `--reference /path/to/pcst_fast` for a checkout elsewhere. The runner requires Python 3 and a GNU-compatible C++ compiler. Set `CXX` to select a different compiler executable. It checks the reference commit and builds the driver in a temporary directory.

Each JSON line reports a workload, reference commit, compiler, host, graph size, warmups, and sampled timings. The small and large grids each use one prize vector. The repeated-query grid cycles through several prize vectors on the same graph. All workloads use unrooted, single-component GW pruning.

The timed interval includes native solver construction, the solve, and solver destruction. Graph generation, input parsing, compilation, warmups, and printing are outside the timed interval. These measurements cover the native C++ solver. They provide no Python binding measurements.

## Add the Rust port to the comparison

1. Implement graph and forest validation, objective scoring, and strong pruning on known candidate forests. Check pruning against exhaustive subtree enumeration on small trees. This exercises a useful independent component before porting the event loop.
2. Port adaptive growth and GW pruning. Compare feasibility and objective against the reference on representative instances, using matching root, component, and pruning settings. Use structural comparisons where tie choices are fixed. Connect the high-level Python calls and experimental stages to the same core.
3. Give the Rust benchmark driver the same generated input as the C++ driver. Build in release mode and time equivalent work on the same host. Record Rust graph preparation separately. Add a Python benchmark once both Python entry points are ready, and measure repeated-solve throughput independently of one-shot latency.
