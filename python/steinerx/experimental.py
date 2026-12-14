"""Experimental composable solver stages for SteinerX."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Union

from steinerx import _core
from steinerx._graph import Graph
from steinerx._results import Forest
from steinerx._validation import _coerce_nonneg_int

__all__ = [
    "GrowthResult",
    "PrizeCollectingProblem",
    "grow_moats",
    "gw_prune",
    "score",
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
