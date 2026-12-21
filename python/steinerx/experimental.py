"""Experimental composable solver stages for SteinerX."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Optional, Tuple, Union

import numpy as np

from steinerx import _core
from steinerx._directed import (
    Arborescence,
    DiGraph,
    _resolve_optional_terminals,
    _resolve_root_args,
)
from steinerx._graph import Graph
from steinerx._results import Forest
from steinerx._validation import (
    ExtractorMode,
    OrientationMode,
    _coerce_nonneg_int,
    _validate_extractor,
    _validate_orientation,
    coerce_nonneg_finite_float,
)

__all__ = [
    "Arborescence",
    "DirectedProblem",
    "DualAscentResult",
    "GrowthResult",
    "PrizeCollectingProblem",
    "directed_strong_prune",
    "dual_ascent",
    "extract_arborescence",
    "grow_moats",
    "gw_prune",
    "score",
    "score_directed",
    "strong_prune",
]


class PrizeCollectingProblem:
    """Immutable prize-collecting Steiner problem bound to a :class:`Graph`."""

    __slots__ = ("_graph", "_core")

    def __init__(self, graph: Graph, core_problem: _core.Problem) -> None:
        self._graph = graph
        self._core = core_problem

    @classmethod
    def tree(
        cls,
        graph: Graph,
        *,
        prizes: Union[Mapping[Any, Any], Any],
        required_node: Any = None,
    ) -> PrizeCollectingProblem:
        """Create a single-tree problem with an optional required vertex."""
        if not isinstance(graph, Graph):
            raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
        prize_arr = graph._resolve_prizes(prizes)
        req_idx = graph._resolve_required_node(required_node)
        core_prob = _core.Problem.tree(graph._core, prize_arr, req_idx)
        return cls(graph, core_prob)

    @classmethod
    def forest(
        cls,
        graph: Graph,
        *,
        prizes: Union[Mapping[Any, Any], Any],
        num_trees: int,
    ) -> PrizeCollectingProblem:
        """Create a forest problem requiring exactly ``num_trees`` components."""
        if not isinstance(graph, Graph):
            raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
        k = _coerce_nonneg_int(num_trees, "num_trees")
        prize_arr = graph._resolve_prizes(prizes)
        core_prob = _core.Problem.forest(graph._core, prize_arr, k)
        return cls(graph, core_prob)

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def required_node(self) -> Optional[Any]:
        idx = self._core.required_node
        if idx is None:
            return None
        return self._graph._node_label(idx)

    @property
    def num_trees(self) -> int:
        return self._core.num_trees


class GrowthResult:
    """Immutable output of adaptive Goemans-Williamson moat growth."""

    __slots__ = ("_graph", "_core", "_candidate")

    def __init__(self, graph: Graph, core_growth: _core.GrowthResult) -> None:
        self._graph = graph
        self._core = core_growth
        self._candidate: Optional[Forest] = None

    @property
    def candidate(self) -> Forest:
        """Candidate forest formed by the surviving GW components."""
        if self._candidate is None:
            self._candidate = Forest(self._graph, self._core.candidate)
        return self._candidate


def grow_moats(problem: PrizeCollectingProblem) -> GrowthResult:
    """Run event-driven adaptive Goemans-Williamson moat growth."""
    if not isinstance(problem, PrizeCollectingProblem):
        raise TypeError(
            f"problem must be a PrizeCollectingProblem, got {type(problem).__name__}"
        )
    core_growth = _core.grow_moats(problem._core)
    return GrowthResult(problem._graph, core_growth)


def gw_prune(growth: GrowthResult) -> Forest:
    """Apply Goemans-Williamson reverse-delete pruning to a :class:`GrowthResult`."""
    if not isinstance(growth, GrowthResult):
        raise TypeError(
            f"growth must be a GrowthResult, got {type(growth).__name__}"
        )
    core_forest = _core.gw_prune(growth._core)
    return Forest(growth._graph, core_forest)


def strong_prune(candidate: Forest, *, problem: PrizeCollectingProblem) -> Forest:
    """Find the optimal nonempty subtree in each component of ``candidate``."""
    if not isinstance(candidate, Forest):
        raise TypeError(f"candidate must be a Forest, got {type(candidate).__name__}")
    if not isinstance(problem, PrizeCollectingProblem):
        raise TypeError(
            f"problem must be a PrizeCollectingProblem, got {type(problem).__name__}"
        )
    core_forest = _core.strong_prune(candidate._core, problem._core)
    return Forest(problem._graph, core_forest)


def score(selection: Forest, *, problem: PrizeCollectingProblem) -> float:
    """Compute selected edge costs plus prizes of omitted vertices."""
    if not isinstance(selection, Forest):
        raise TypeError(f"selection must be a Forest, got {type(selection).__name__}")
    if not isinstance(problem, PrizeCollectingProblem):
        raise TypeError(
            f"problem must be a PrizeCollectingProblem, got {type(problem).__name__}"
        )
    return float(_core.score(selection._core, problem._core))


class DirectedProblem:
    """Immutable directed Steiner arborescence problem bound to a :class:`DiGraph`."""

    __slots__ = ("_graph", "_core")

    def __init__(
        self,
        graph: DiGraph,
        *,
        prizes: Union[Mapping[Any, Any], Any, None] = None,
        required_terminals: Optional[Iterable[Any]] = None,
        root: Any = None,
        candidate_roots: Optional[Iterable[Any]] = None,
        orientation: OrientationMode = "out",
    ) -> None:
        if not isinstance(graph, DiGraph):
            raise TypeError(f"graph must be a DiGraph, got {type(graph).__name__}")
        orient = _validate_orientation(orientation)
        root_idx, cand_arr = _resolve_root_args(graph, root, candidate_roots)
        req_arr = _resolve_optional_terminals(graph, required_terminals)
        if prizes is None:
            prize_arr = np.zeros(graph.num_nodes, dtype=np.float64)
        else:
            prize_arr = graph._resolve_prizes(prizes)
        self._graph = graph
        self._core = _core.DirectedProblem(
            graph._core, prize_arr, req_arr, root_idx, cand_arr, orient
        )

    @property
    def graph(self) -> DiGraph:
        return self._graph

    @property
    def orientation(self) -> str:
        return self._core.orientation

    @property
    def root(self) -> Optional[Any]:
        idx = self._core.fixed_root
        if idx is None:
            return None
        return self._graph._node_label(idx)

    @property
    def candidate_roots(self) -> Optional[Tuple[Any, ...]]:
        arr = self._core.candidate_roots
        if arr is None:
            return None
        return tuple(self._graph._node_label(int(i)) for i in arr)

    @property
    def required_terminals(self) -> Tuple[Any, ...]:
        return tuple(
            self._graph._node_label(int(i)) for i in self._core.required_terminals
        )


class DualAscentResult:
    """Immutable certified output of causal-diamond Wong dual ascent."""

    __slots__ = (
        "_graph",
        "_core",
        "_reduced_costs_cache",
        "_satisfied_cache",
        "_deactivated_cache",
    )

    def __init__(
        self, graph: DiGraph, core_dual: _core.DualAscentResult
    ) -> None:
        self._graph = graph
        self._core = core_dual
        self._reduced_costs_cache: Optional[np.ndarray] = None
        self._satisfied_cache: Optional[np.ndarray] = None
        self._deactivated_cache: Optional[np.ndarray] = None

    @property
    def graph(self) -> DiGraph:
        return self._graph

    @property
    def root_index(self) -> int:
        return self._core.root

    @property
    def root(self) -> Any:
        return self._graph._node_label(self._core.root)

    @property
    def orientation(self) -> str:
        return self._core.orientation

    @property
    def reduced_costs(self) -> np.ndarray:
        """Read-only ``float64`` NumPy array aligned with ``digraph`` arc rows."""
        if self._reduced_costs_cache is None:
            self._reduced_costs_cache = self._core.reduced_costs
        return self._reduced_costs_cache

    @property
    def dual_bound(self) -> float:
        """Certified lower bound on the fixed-root prize-collecting objective."""
        return float(self._core.dual_bound)

    @property
    def satisfied_terminals(self) -> np.ndarray:
        if self._satisfied_cache is None:
            self._satisfied_cache = self._core.satisfied_terminals
        return self._satisfied_cache

    @property
    def deactivated_terminals(self) -> np.ndarray:
        if self._deactivated_cache is None:
            self._deactivated_cache = self._core.deactivated_terminals
        return self._deactivated_cache

    def gap_upper_bound(self, upper_bound: float) -> float:
        """Return a directed-rounding-safe upper bound on ``UB_exact - LB_exact``."""
        ub = coerce_nonneg_finite_float(upper_bound, "upper_bound")
        return float(self._core.gap_upper_bound(ub))


def dual_ascent(problem: DirectedProblem) -> DualAscentResult:
    """Run causal-diamond prize-collecting Wong dual ascent on a fixed-root problem."""
    if not isinstance(problem, DirectedProblem):
        raise TypeError(
            f"problem must be a DirectedProblem, got {type(problem).__name__}"
        )
    return DualAscentResult(problem._graph, _core.dual_ascent(problem._core))


def extract_arborescence(
    dual: DualAscentResult,
    *,
    problem: DirectedProblem,
    extractor: ExtractorMode = "reverse_sph",
) -> Arborescence:
    """Extract a feasible candidate :class:`Arborescence` from ``dual``."""
    if not isinstance(dual, DualAscentResult):
        raise TypeError(
            f"dual must be a DualAscentResult, got {type(dual).__name__}"
        )
    if not isinstance(problem, DirectedProblem):
        raise TypeError(
            f"problem must be a DirectedProblem, got {type(problem).__name__}"
        )
    ext = _validate_extractor(extractor)
    core_arb = _core.extract_arborescence(dual._core, problem._core, ext)
    return Arborescence(problem._graph, core_arb)


def directed_strong_prune(
    candidate: Arborescence,
    *,
    problem: DirectedProblem,
) -> Arborescence:
    """Find the exact optimal feasible sub-arborescence of ``candidate`` for ``problem``."""
    if not isinstance(candidate, Arborescence):
        raise TypeError(
            f"candidate must be an Arborescence, got {type(candidate).__name__}"
        )
    if not isinstance(problem, DirectedProblem):
        raise TypeError(
            f"problem must be a DirectedProblem, got {type(problem).__name__}"
        )
    core_arb = _core.directed_strong_prune(candidate._core, problem._core)
    return Arborescence(problem._graph, core_arb)


def score_directed(
    selection: Arborescence,
    *,
    problem: DirectedProblem,
) -> float:
    """Compute exact selected arc costs plus omitted vertex prizes."""
    if not isinstance(selection, Arborescence):
        raise TypeError(
            f"selection must be an Arborescence, got {type(selection).__name__}"
        )
    if not isinstance(problem, DirectedProblem):
        raise TypeError(
            f"problem must be a DirectedProblem, got {type(problem).__name__}"
        )
    return float(_core.score_directed(selection._core, problem._core))
