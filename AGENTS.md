# AGENTS.md

## Project goals

- Start with prize-collecting Steiner trees and forests. Use `pcst_fast` as the behavioral and performance reference.
- Match the reference on single-threaded workloads before pursuing speedups, parallel execution, or additional graph construction methods.
- Keep the solver usable as a component in other algorithms. Share immutable graph data and keep mutable state per solve when adding support for repeated or concurrent calls.

## Validation and packaging

- Check feasibility and objective values against the reference on representative instances. Compare selected nodes and edges when checking compatibility, and account for ties between equally good solutions.
- For performance changes, measure single-solve latency, repeated-solve throughput, and memory as applicable. Measure Python input conversion separately from native solver time.
- Keep the Python package installable from prebuilt wheels on supported platforms. Smoke-test installation and import from the wheels before release.

## Attribution

- Cite the relevant algorithm papers and credit `pcst_fast` as the upstream reference implementation.
- If upstream code is copied or adapted, preserve its copyright and license notices and include the applicable notices in distributed source and binary packages.
