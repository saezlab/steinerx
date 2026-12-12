# AGENTS.md

SteinerX is an early experimental research library. Its API and internals are provisional. Treat the [technical design](docs/design.md) and [API proposal](docs/api.md) as working documents and update them when experiments change the design.

## Development approach

- Start with the simplest implementation that exercises the algorithm. Add abstractions or configuration when a concrete use case needs them. Make prototypes easy to replace.
- Fail fast on invalid inputs, unsupported options, and violated assumptions. Report the specific error so the caller can fix it.
- Break the API when it makes the library clearer or faster. Replace superseded interfaces outright, remove any old aliases or compatibility shims, and update in-tree callers and examples in the same change.

## Project goals

- Start with prize-collecting Steiner trees and forests. Use `pcst_fast` as the solver behavior and performance reference. Single-threaded parity is the first performance milestone.
- Keep the solver usable as a component in other algorithms. Share immutable graph data and keep mutable state per solve when adding support for repeated or concurrent calls.
- Keep growth, pruning, and scoring callable as separate native stages. Use those stages in both the high-level solvers and the experimental Python API.

## Validation and packaging

- Prioritize a small set of Rust tests for algorithmic correctness. Check feasibility, objective values, required vertices, and component counts. Use small instances with known results or exhaustive checks where practical, and account for ties when comparing against the reference.
- Add Python tests for concrete correctness risks at the language boundary, such as array conversion or node and edge index mapping. Keep test assertions focused on behavior that matters to the computation.
- Run benchmarks separately from correctness tests. Use optimized builds, record the workload and environment, and report timings without wall-clock assertions in tests.
- For performance changes, measure single-solve latency, repeated-solve throughput, and memory as applicable. Measure Python input conversion separately from native solver time.
- Before releasing, smoke-test installation and import from prebuilt wheels on the supported platforms.

## Attribution

- Cite the relevant algorithm papers and credit `pcst_fast` as the upstream reference implementation.
- If upstream code is copied or adapted, preserve its copyright and license notices and include the applicable notices in distributed source and binary packages.
