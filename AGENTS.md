# Developing SteinerX

Run commands from the SteinerX root, which has its own `pixi.toml`. Use the
[README](README.md) for public examples and [Pixi tasks](pixi.toml) for build commands.

If dependency edits are in progress, use `pixi run --frozen <task>` to test
against the existing lockfile without rewriting it.

## Where to start

- **Prize-collecting trees and forests** — Trace `src/solver.rs` through `src/growth/`, `src/forest/pruning.rs` and `src/score.rs`. Keep these stages callable independently. Growth regression tests live in `src/growth_tests.rs`.
- **Mandatory terminals and distances** — Mehlhorn's algorithm in `src/steiner_tree.rs` and multi-source distances share `src/shortest_path/dijkstra.rs`. Test both callers after changing Dijkstra.
- **Repeated and parallel queries** — See `src/solver.rs` for workspace reuse, `src/batch.rs` for the batch API and `src/execution/batch.rs` for scheduling. Share the immutable graph and keep scratch state per worker. Avoid full-graph clears on sparse queries.
- **Python** — Start in `python/steinerx/__init__.py` for labels, arrays and optional NetworkX conversion. Follow `_core` into `crates/steinerx-py/src/lib.rs` for PyO3 bindings. Low-level stages live in `python/steinerx/experimental.py`.

For API changes, check Rust re-exports in `src/lib.rs`, Python `__all__`, callers,
tests and README examples. For intentional replacements, remove the superseded
interface and migrate callers together.

## Focused checks

- **Rust** — Start with a test filter, e.g. `pixi run test-rust shortest_path`. Drop the filter for the full core suite. Keep the core dependency-free so `pixi run test-rust-core` can run directly with rustc without resolving PyO3.
- **Python** — `pixi run test-py -k multi_source_distances` rebuilds the native extension before pytest. Drop `-k multi_source_distances` for the full suite. For Python-only iterations after the first build, use `pixi run pytest`. Add boundary tests in `tests/test_python_api.py`.
- **Rust CI checks** — Run `pixi run fmt-check` and `pixi run 'cargo clippy -p steinerx --all-targets -- -D warnings'`. For release-only behavior use `pixi run test-rust --release`.

Check feasibility, required vertices, component counts and objective on small
graphs. For workspace changes, compare consecutive disjoint queries against
fresh solves. For batch changes, compare serial and parallel results in input order.

Use `pixi run verify-parity` for prize-collecting algorithm changes. It expects
the sibling `../pcst_fast` checkout pinned in `benchmarks/run_reference.py`.
Continuous cases check exact selections. Tied cases check feasibility and
quality because several selections may be valid.

For performance work, choose a matching [benchmark](benchmarks/README.md).
Measure optimized builds and separate setup, repeated solves and Python
conversion. Keep timings out of correctness assertions.

Credit algorithm sources and preserve applicable upstream notices when
adapting code. Keep private notes and benchmark outputs out of distributions.
