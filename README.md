# SteinerX

SteinerX provides fast graph construction and prize-collecting Steiner tree and forest routines backed by a Python-independent Rust core. The first target is parity with `pcst_fast` in behavior and single-threaded performance, with reusable graph handles and composable growth, pruning, and scoring stages.

## Layout

- `src/`: Pure-Rust `steinerx` crate (zero Python/NumPy dependencies).
- `crates/steinerx-py/`: PyO3 `0.23` (`abi3-py39`) + `rust-numpy` `0.23` extension module (`steinerx._core`).
- `python/steinerx/`: High-level Python API (`steinerx`) and composable stages (`steinerx.experimental`).
- `tests/`: Python API boundary and contract tests.
- `benches/` and `benchmarks/`: Parity benchmarks against pinned `pcst_fast`.

## Quick usage

```python
from steinerx import Graph, prize_collecting_forest, prize_collecting_tree

graph = Graph.from_edges([
    ("source", "junction", 2.0),
    ("junction", "target", 1.0),
])
prizes = {"source": 5.0, "target": 8.0}

tree = prize_collecting_tree(graph, prizes=prizes)  # default: pruning="strong"
gw_tree = prize_collecting_tree(graph, prizes=prizes, pruning="gw")
anchored = prize_collecting_tree(graph, prizes=prizes, required_node="source")
forest = prize_collecting_forest(graph, prizes=prizes, num_trees=2)
```

For building wheels, running tests, and running parity benchmarks with Pixi (`pixi.toml` provides Rust, Python, NumPy, `maturin`, and `pytest`):

```bash
pixi install
pixi run test-rust
pixi run test-py
pixi run build-wheel
pixi run verify-parity
pixi run bench-full

# Optional scalability benchmarks & plots (matplotlib + scipy in dedicated bench env):
pixi install -e bench
pixi run -e bench bench-scalability --preset quick --plot
```

## Benchmarks and parity

On Apple Silicon (`rustc 1.100.1` vs `pcst_fast` `25ab31a2` compiled with `Apple clang 21.0.0 -O3`), SteinerX achieves **1.09x–1.55x** full-solve speedups over C++ `pcst_fast` across all six grid/forest/sparse-prize workloads with matching or lower peak RSS (`14.0–15.6 MB` vs `16.8–22.4 MB` on 16k-node grids), and **3.6x–15.5x** speedups on standalone strong pruning. Both the NumPy and labeled Python warm-query paths also outperform the native C++ reference (`1.08x–3.57x`). Across the 440-case parity suite (`verify-parity`), SteinerX matches `pcst_fast` identically on **320/320** continuous-weight and structural edge cases (Erdős–Rényi, Barabási–Albert, grids, DIMACS-style geometric/clustered/sparse graphs, and edge cases across `strong` and `gw` pruning) and stays feasible and unbiased (`-0.53%` to `+0.05%` mean relative difference) on **120/120** tied integer-weight cases. See [benchmarks/README.md](benchmarks/README.md) for full tables and methodology.

## Attribution and license

The solver follows the [fast Goemans–Williamson variant by Hegde, Indyk, and Schmidt](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf). The upstream [`pcst_fast` project](https://github.com/fraenkel-lab/pcst_fast) (commit `25ab31a245b2278848b5a8814924cdb3039b4279`) is the reference implementation and benchmark baseline. Its [MIT license](https://github.com/fraenkel-lab/pcst_fast/blob/25ab31a245b2278848b5a8814924cdb3039b4279/LICENSE.txt) credits Ludwig Schmidt.

SteinerX is licensed under the [MIT License](LICENSE). See [NOTICE](NOTICE) for full upstream attribution.
