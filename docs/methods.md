# Methods and sources

[SteinerX](../README.md) · [Examples](guide.md) · [API](api.md) · [Methods](methods.md) · [Benchmarks](../benchmarks/README.md)

All methods use nonnegative costs. A prize-collecting solution pays for every selected edge or arc and every omitted prize. Lower is better.

$$
\mathrm{objective}(F) = \sum_{e \in E_F} c(e) + \sum_{v \in V \setminus V_F} p(v)
$$

With only mandatory terminals, the goal is to minimize connection cost while including every terminal.

## Prize-collecting trees and forests

**Published method.** The [Goemans–Williamson framework](https://doi.org/10.1137/S0097539793242618) grows regions around prized vertices. Regions merge when they can pay for a connecting edge and stop growing when they exhaust their prizes. The tree algorithm gives a 2-approximation. [Johnson, Minkoff and Phillips](https://dblp.org/rec/conf/soda/JohnsonMP00) describe the unrooted approach and strong pruning.

**In SteinerX.** The undirected growth and pruning code is adapted from [`pcst_fast`](https://github.com/fraenkel-lab/pcst_fast), using adaptive edge splitting by Hegde, Indyk and Schmidt ([2014](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf), [2015](https://proceedings.mlr.press/v37/hegde15.html)). Use `pruning="strong"` (default) to find the best subtree within each grown component, or `pruning="gw"` for classic reverse-delete pruning. For a forest, set `num_trees` to the desired component count.

**What the bound covers.** Compare against the best solution with the same constraints, including any required vertex or requested tree count. The factor of two applies to edge costs plus omitted prizes. [Hegde, Indyk and Schmidt, Theorem 5](https://proceedings.mlr.press/v37/hegde15.pdf#page=5) give the fixed-count forest bound. Strong pruning can only improve or preserve the objective of the classic pruning step on the same grown components. These guarantees apply to undirected problems.

## Mandatory terminals and distances

[`multi_source_distances` uses Dijkstra’s algorithm](https://www.cs.cornell.edu/courses/cs2110/2017sp/online/shortestPath/1959dijkstra.pdf) starting from all sources at once. It returns shortest distances and nearest sources. Use `targets` to ask about specific vertices or `cutoff` to limit the search radius.

For undirected trees, [Mehlhorn (1988)](https://doi.org/10.1016/0020-0190(88)90066-X) groups vertices by their nearest terminal, connects neighboring regions and expands the chosen connections into paths. For $k \ge 2$ terminals the cost is at most $2(1-1/k)$ times optimal. SteinerX discovers connections during the distance search and stops once unseen connections cannot improve the tree. Two terminals need only one shortest path.

## How directed solves work

With `orientation="out"`, the root must reach every selected vertex. With `orientation="in"`, every selected vertex must reach the root. Both modes produce one directed tree.

**Exact cases.** With no positive prizes and at most two terminals, SteinerX uses shortest paths directly. For two terminals it searches for the best point where their paths can branch. A fixed root can also be a terminal, in which case only the other terminals count toward this limit.

**General case.** SteinerX uses a heuristic. [Wong (1984)](https://doi.org/10.1007/BF02612335) uses directed dual ascent to bound the optimum and guide tree construction. [Leitner et al. (2018)](https://doi.org/10.1287/ijoc.2017.0788) extend this approach to prize collection and describe shortest-path construction followed by strong pruning. SteinerX uses these ideas without running the paper’s full branch-and-bound search.

```mermaid
flowchart TD
    A{Root choice} -->|Fixed| B[Use the given root]
    A -->|Candidates| C[Try the supplied roots]
    A -->|Automatic| D[Rank and shortlist roots]
    B --> E[For each root, keep paths to relevant vertices]
    C --> E
    D --> E
    E --> F[Dual ascent]
    F --> G[Build a candidate tree]
    F --> H[Fixed-root lower bound and reduced costs]
    G --> I[Prune branches and move the root when allowed]
    I --> J[Return the lowest-cost tree found]
```

**Root selection.** A fixed `root` stays in the tree. With `candidate_roots`, only listed vertices can be roots. If you omit both, SteinerX groups mutually reachable vertices, rules out roots that cannot connect all mandatory terminals and ranks the remaining candidates using reachable prizes and path costs. `top_k_roots` limits how many starting points it tries (default 64). A larger shortlist can improve quality at the cost of more solves.

**Dual ascent.** For each root, SteinerX focuses on paths that can connect it to prized or required vertices. It reduces the remaining cost of arcs entering a region until an arc becomes *tight* (zero remaining cost) or the region runs out of prize budget. SteinerX lets several vertices in a region contribute their remaining prizes. A region containing a mandatory terminal must be connected even if its prizes run out.

**Tree construction.** Choose an `extractor` when creating a `DiSolver` or calling a directed solve function.

| `extractor` | How it builds the candidate |
|---|---|
| `"reverse_sph"` (default) | Uses the order in which dual ascent processed targets to trace low-cost paths back to the growing tree along tight arcs. Switches to a forward search if repeated searches become expensive. |
| `"edmonds"` | Uses [Chu–Liu–Edmonds](https://www.cs.princeton.edu/~wayne/kleinberg-tardos/pdf/04GreedyAlgorithmsII-2x2.pdf#page=21) to span the useful tight subgraph at minimum cost before pruning. |
| `"shortest_path"` | Runs one forward search, preferring lower reduced cost and breaking ties by original path cost. |
| `"best"` | Evaluates both `"reverse_sph"` and `"edmonds"` on the same dual-ascent output (skipping `"edmonds"` when `"reverse_sph"` already matches a fixed-root dual bound) and keeps the lower-cost tree. |

**Pruning and bounds.** SteinerX finds the best feasible subtree of each candidate, including a cheaper allowed root when possible. This step is exact within the candidate. When a dual-guided candidate leaves a meaningful gap above the dual lower bound, SteinerX also checks an original-cost shortest-path arborescence inside the active cone and keeps it if it improves the objective. The full heuristic can still miss the global optimum.

### How close is my directed solution to optimal?

The general heuristic has no promised worst-case approximation factor. When `solution.dual_bound` is present, let $U$ be `solution.objective` and $L$ be `solution.dual_bound`. The optimal cost lies between them. The most you could save is $U-L$. For $L>0$, the percentage above optimum is at most $100(U-L)/L$.

For example, a tree costing 105 with a lower bound of 100 is at most 5% above optimal. It could already be optimal. If the bound is zero, use the absolute difference. If the bounds coincide, the objective is optimal.

For a fixed root, the bound applies to that root. When all non-dominated candidate roots are evaluated without error (`candidate_roots`, `top_k_roots=None`, or automatic root selection whose candidate set fits within `top_k_roots`), SteinerX returns the minimum per-root dual bound as a global lower bound; truncated shortlists return `None`. If you need to prove optimality and the bounds leave a gap, use an exact solver. For a fixed root, [`steinerx.experimental.dual_ascent`](../python/steinerx/experimental.py) exposes reduced costs and a gap threshold for filtering arcs before that solve. See [measured gaps against HiGHS](../benchmarks/README.md#directed-optimality-gaps).

## How to cite

Please cite SteinerX and the methods used in your analysis. For undirected prize collection, include `pcst_fast` and its papers. For undirected mandatory terminals, cite Mehlhorn (1988). For directed dual ascent, cite Wong (1984) and Leitner et al. (2018).

```bibtex
@software{steinerx,
  title        = {SteinerX: Fast Steiner Tree and Prize-Collecting Steiner Routines in Rust and Python},
  author       = {Rodriguez-Mier, Pablo},
  organization = {EMBL-EBI},
  note         = {Open Targets NetworkCommons (OTAR3096)},
  year         = {2026},
  url          = {https://github.com/saezlab/steinerx}
}

@software{pcst_fast,
  title  = {pcst\_fast: A Library for Solving the Prize-Collecting Steiner Forest Problem},
  author = {Schmidt, Ludwig and Hegde, Chinmay and Indyk, Piotr},
  url    = {https://github.com/fraenkel-lab/pcst_fast}
}

@inproceedings{hegde2015nearly,
  title     = {A Nearly-Linear Time Framework for Graph-Structured Sparsity},
  author    = {Hegde, Chinmay and Indyk, Piotr and Schmidt, Ludwig},
  booktitle = {Proceedings of the 32nd International Conference on Machine Learning (ICML)},
  pages     = {928--937},
  year      = {2015},
  volume    = {37},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v37/hegde15.html}
}

@inproceedings{hegde2014fast,
  title     = {A Fast, Adaptive Variant of the Goemans-Williamson Scheme for the Prize-Collecting Steiner Tree Problem},
  author    = {Hegde, Chinmay and Indyk, Piotr and Schmidt, Ludwig},
  booktitle = {Workshop of the 11th DIMACS Implementation Challenge: Steiner Tree Problems},
  year      = {2014},
  url       = {https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf}
}

@article{mehlhorn1988faster,
  title   = {A faster approximation algorithm for the Steiner problem in graphs},
  author  = {Mehlhorn, Kurt},
  journal = {Information Processing Letters},
  volume  = {27},
  number  = {3},
  pages   = {125--128},
  year    = {1988},
  doi     = {10.1016/0020-0190(88)90066-X}
}

@article{wong1984dual,
  title   = {A dual ascent approach for Steiner tree problems on a directed graph},
  author  = {Wong, Richard T.},
  journal = {Mathematical Programming},
  volume  = {28},
  number  = {3},
  pages   = {271--287},
  year    = {1984},
  doi     = {10.1007/BF02612335}
}

@article{leitner2018dual,
  title   = {A Dual Ascent-Based Branch-and-Bound Framework for the Prize-Collecting Steiner Tree and Related Problems},
  author  = {Leitner, Markus and Ljubi{\'c}, Ivana and Luipersbeck, Martin and Sinnl, Markus},
  journal = {INFORMS Journal on Computing},
  volume  = {30},
  number  = {2},
  pages   = {402--420},
  year    = {2018},
  doi     = {10.1287/ijoc.2017.0788}
}
```
