"""Reusable Solver and top-level solve entrypoints for SteinerX."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Optional, Tuple, Union

import numpy as np

from steinerx import _core
from steinerx._directed import DiGraph
from steinerx._graph import Graph, _use_one_shot_sparse_mapping
from steinerx._results import Solution
from steinerx._validation import (
    OrientationMode,
    PruningMethod,
    _coerce_nonneg_int,
    _coerce_optional_edge_costs_1d,
    _extract_selected_edge_costs,
    _validate_orientation,
    _validate_pruning,
    prepare_distance_inputs,
)


class Solver:
    """Reusable solver workspace bound to an immutable :class:`Graph`.

    Retains generation-stamped native scratch buffers across repeated queries so
    sparse-prize solves (especially with ``dict`` prize mappings) avoid
    per-query O(n + m) allocation and dense zeroing.
    """

    __slots__ = ("_graph", "_core")

    def __init__(self, graph: Graph) -> None:
        if not isinstance(graph, Graph):
            raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
        self._graph = graph
        self._core = _core.Solver(graph._core)

    @property
    def graph(self) -> Graph:
        return self._graph

    def prize_collecting_tree(
        self,
        *,
        prizes: Union[Mapping[Any, Any], Any],
        required_node: Any = None,
        pruning: PruningMethod = "strong",
        edge_costs: Any = None,
    ) -> Solution:
        """Solve the prize-collecting Steiner tree problem using the reusable workspace."""
        pruning_mode = _validate_pruning(pruning)
        req_idx = self._graph._resolve_required_node(required_node)
        cost_arr = _coerce_optional_edge_costs_1d(edge_costs)
        if isinstance(prizes, Mapping):
            sparse = self._graph._resolve_sparse_prizes(prizes)
            core_sol = self._core.prize_collecting_tree_sparse(
                sparse, req_idx, pruning_mode, cost_arr
            )
        else:
            prize_arr = self._graph._resolve_prizes(prizes)
            core_sol = self._core.prize_collecting_tree(
                prize_arr, req_idx, pruning_mode, cost_arr
            )
        return Solution(
            self._graph,
            core_sol,
            _selected_edge_costs=_extract_selected_edge_costs(
                cost_arr, core_sol.edge_indices
            ),
        )

    def prize_collecting_forest(
        self,
        *,
        prizes: Union[Mapping[Any, Any], Any],
        num_trees: int,
        pruning: PruningMethod = "strong",
        edge_costs: Any = None,
    ) -> Solution:
        """Solve the prize-collecting Steiner forest problem using the reusable workspace."""
        pruning_mode = _validate_pruning(pruning)
        k = _coerce_nonneg_int(num_trees, "num_trees")
        cost_arr = _coerce_optional_edge_costs_1d(edge_costs)
        if isinstance(prizes, Mapping):
            sparse = self._graph._resolve_sparse_prizes(prizes)
            core_sol = self._core.prize_collecting_forest_sparse(
                sparse, k, pruning_mode, cost_arr
            )
        else:
            prize_arr = self._graph._resolve_prizes(prizes)
            core_sol = self._core.prize_collecting_forest(
                prize_arr, k, pruning_mode, cost_arr
            )
        return Solution(
            self._graph,
            core_sol,
            _selected_edge_costs=_extract_selected_edge_costs(
                cost_arr, core_sol.edge_indices
            ),
        )

    def steiner_tree(
        self,
        *,
        terminals: Iterable[Any],
        edge_costs: Any = None,
    ) -> Solution:
        """Compute a Mehlhorn 2-approximate Steiner tree spanning ``terminals``."""
        term_arr = self._graph._resolve_node_sequence(terminals, "terminals")
        cost_arr = _coerce_optional_edge_costs_1d(edge_costs)
        core_sol = self._core.steiner_tree(term_arr, cost_arr)
        return Solution(
            self._graph,
            core_sol,
            _selected_edge_costs=_extract_selected_edge_costs(
                cost_arr, core_sol.edge_indices
            ),
        )

    def multi_source_distances(
        self,
        *,
        sources: Iterable[Any],
        targets: Optional[Iterable[Any]] = None,
        cutoff: Optional[float] = None,
        edge_costs: Any = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute shortest distances and nearest-source Voronoi indices from ``sources``.

        Distances are resolved using exact path-cost ordering and exported as
        correctly rounded IEEE-754 ``float64`` values (matching two-terminal
        :meth:`steiner_tree` objectives). When ``targets`` is provided, stops
        early once all targets settle and returns arrays aligned with
        ``targets``. When ``cutoff`` is provided, vertices are included if and
        only if ``rounded_distance <= cutoff`` so a returned distance
        round-trips cleanly as a subsequent ``cutoff``; vertices beyond the
        cutoff (or unreachable) have distance ``inf`` and nearest source ``-1``.
        """
        src_arr, tgt_arr, limit = prepare_distance_inputs(
            self._graph, sources=sources, targets=targets, cutoff=cutoff
        )
        cost_arr = _coerce_optional_edge_costs_1d(edge_costs)
        return self._core.multi_source_distances(src_arr, tgt_arr, limit, cost_arr)


def prize_collecting_tree(
    graph: Graph,
    *,
    prizes: Union[Mapping[Any, Any], Any],
    required_node: Any = None,
    pruning: PruningMethod = "strong",
) -> Solution:
    """Solve the prize-collecting Steiner tree problem."""
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
    pruning_mode = _validate_pruning(pruning)
    if _use_one_shot_sparse_mapping(graph, prizes):
        sparse = graph._resolve_sparse_prizes(prizes)
        req_idx = graph._resolve_required_node(required_node)
        core_sol = _core.prize_collecting_tree_sparse(
            graph._core, sparse, req_idx, pruning_mode
        )
    else:
        prize_arr = graph._resolve_prizes(prizes)
        req_idx = graph._resolve_required_node(required_node)
        core_sol = _core.prize_collecting_tree(
            graph._core, prize_arr, req_idx, pruning_mode
        )
    return Solution(graph, core_sol)


def prize_collecting_forest(
    graph: Graph,
    *,
    prizes: Union[Mapping[Any, Any], Any],
    num_trees: int,
    pruning: PruningMethod = "strong",
) -> Solution:
    """Solve the prize-collecting Steiner forest problem."""
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
    pruning_mode = _validate_pruning(pruning)
    k = _coerce_nonneg_int(num_trees, "num_trees")
    if _use_one_shot_sparse_mapping(graph, prizes):
        sparse = graph._resolve_sparse_prizes(prizes)
        core_sol = _core.prize_collecting_forest_sparse(
            graph._core, sparse, k, pruning_mode
        )
    else:
        prize_arr = graph._resolve_prizes(prizes)
        core_sol = _core.prize_collecting_forest(
            graph._core, prize_arr, k, pruning_mode
        )
    return Solution(graph, core_sol)


def steiner_tree(
    graph: Graph,
    *,
    terminals: Iterable[Any],
) -> Solution:
    """Compute an early-terminating Mehlhorn 2-approximate Steiner tree spanning ``terminals``.

    Selection is deterministic and independent of terminal order. For two
    distinct terminals the returned path has exact minimum cost (equal-cost
    optimal ties may differ from a full traversal); for three or more terminals
    positive-weight ties match full Mehlhorn, while zero-cost ties may stop
    early once zero-cost connectivity is reached.
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
    term_arr = graph._resolve_node_sequence(terminals, "terminals")
    core_sol = _core.steiner_tree(graph._core, term_arr)
    return Solution(graph, core_sol)


def multi_source_distances(
    graph: Union[Graph, DiGraph],
    *,
    sources: Iterable[Any],
    targets: Optional[Iterable[Any]] = None,
    cutoff: Optional[float] = None,
    orientation: Optional[OrientationMode] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute shortest distances and nearest-source (Voronoi) dense indices from ``sources``.

    Accepts either an undirected :class:`Graph` or a directed :class:`DiGraph`.
    For :class:`DiGraph`, ``orientation=None`` defaults to ``"out"`` (forward
    paths from ``sources``); pass ``orientation="in"`` for reverse distances to
    ``sources``. Passing a non-``None`` ``orientation`` for an undirected
    :class:`Graph` raises ``ValueError``.
    """
    if isinstance(graph, Graph):
        if orientation is not None:
            raise ValueError(
                "orientation is only supported for DiGraph, not undirected Graph"
            )
        src_arr, tgt_arr, limit = prepare_distance_inputs(
            graph, sources=sources, targets=targets, cutoff=cutoff
        )
        return _core.multi_source_distances(graph._core, src_arr, tgt_arr, limit)
    if isinstance(graph, DiGraph):
        orient = "out" if orientation is None else _validate_orientation(orientation)
        src_arr, tgt_arr, limit = prepare_distance_inputs(
            graph, sources=sources, targets=targets, cutoff=cutoff
        )
        return _core.directed_multi_source_distances(
            graph._core, src_arr, tgt_arr, limit, orient
        )
    raise TypeError(
        f"graph must be a Graph or DiGraph, got {type(graph).__name__}"
    )
