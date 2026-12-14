# Developing SteinerX

Run commands from the SteinerX root, which has its own `pixi.toml`. Use the
[README](README.md) for public examples and [Pixi tasks](pixi.toml) for build commands.

If dependency edits are in progress, use `pixi run --frozen <task>` to test
against the existing lockfile without rewriting it.

## Where to start

- **Prize-collecting trees and forests** — Trace `src/solver.rs` through `src/growth/`, `src/forest/pruning.rs` and `src/score.rs`. Keep these stages callable independently (re-exported in Rust via `steinerx::experimental`). Growth regression tests live in `src/growth_tests.rs`.
- **Mandatory terminals and distances** — Mehlhorn's algorithm in `src/steiner_tree.rs` and multi-source distances share `src/shortest_path/dijkstra.rs`. Internal Mehlhorn benchmark stats are gated behind the `bench-internals` Cargo feature. Test both callers after changing Dijkstra.
- **Repeated and parallel queries** — See `src/solver.rs` for workspace reuse, `src/batch.rs` for the batch API and `src/execution/batch.rs` for scheduling. Share the immutable graph and keep scratch state per worker. Avoid full-graph clears on sparse queries.
- **Optional `petgraph` adapter** — `src/petgraph_adapter.rs` (behind `--features petgraph`) provides `PetgraphSnapshot` and `PetgraphMapError` for undirected `Graph`/`StableGraph` snapshots without adding dependencies to the default Rust or Python builds.
- **Python & PyO3 bindings** — The Python facade lives in `python/steinerx/{__init__,_graph,_results,_solver,_batch,_validation,_networkx,_rustworkx,experimental}.py`. Native PyO3 bindings are modularized in `crates/steinerx-py/src/{lib,arrays,errors,graph,results,experimental,solver,batch}.rs`.

For API changes, check Rust re-exports in `src/lib.rs`, Python `__all__`, callers,
tests and README examples. For intentional replacements, remove the superseded
interface and migrate callers together.

## README & documentation style

Keep [README.md](README.md) written for human users, not as a technical report,
audit log, or formal specification:

- Focus on what the library does, why it is useful, clear runnable examples, and
  plain-language performance summaries.
- Do **not** add low-level numerical contracts (IEEE-754 rounding rules, ULP or
  cutoff edge cases, tie-breaking minutiae), internal data-structure jargon
  (generation stamps, scratch buffer layouts), or compiler/packaging trivia
  (`#[non_exhaustive]`, internal feature gates, error enum inventories) to
  `README.md`.
- Put exact edge-case contracts and error specifications in Rustdoc and Python
  docstrings, and put benchmark methodology and parity tolerances in
  [benchmarks/README.md](benchmarks/README.md).

## Focused checks

- **Rust** — Start with a test filter, e.g. `pixi run test-rust shortest_path`. Drop the filter for the full core suite. Keep the core dependency-free so `pixi run test-rust-core` can run directly with rustc without resolving PyO3.
- **Python** — `pixi run test-py -k multi_source_distances` rebuilds the native extension before pytest. Drop `-k multi_source_distances` for the full suite. For Python-only iterations after the first build, use `pixi run pytest`. Add boundary tests in `tests/test_python_api.py`.
- **Rust CI & MSRV** — Crate MSRV is `1.85` (enforced across the full workspace including PyO3 bindings in CI), while `pixi.toml` pins a newer local development toolchain. Run `pixi run fmt-check` and `pixi run 'cargo clippy -p steinerx --all-targets --all-features -- -D warnings'`. For release-only behavior use `pixi run test-rust --release`.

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
