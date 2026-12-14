"""Native parallel BatchSolver wrapper for SteinerX."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Tuple, Union

import numpy as np

from steinerx import _core
from steinerx._graph import Graph
from steinerx._results import BatchSummary, Solution
from steinerx._validation import (
    PruningMethod,
    _coerce_float_1d,
    _coerce_float_2d,
    _coerce_int_1d,
    _coerce_nonneg_int,
    _validate_pruning,
)


def _is_mapping_batch(prizes: Any) -> bool:
    if isinstance(prizes, (np.ndarray, str, bytes, bytearray, memoryview, range)):
        return False
    if isinstance(prizes, Sequence):
        return len(prizes) == 0 or isinstance(prizes[0], Mapping)
    return False


def _prepare_csr_prize_inputs(
    offsets: Any,
    nodes: Any,
    prizes: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        _coerce_int_1d(offsets, "offsets"),
        _coerce_int_1d(nodes, "nodes"),
        _coerce_float_1d(prizes, "prizes"),
    )


class BatchSolver:
    """Reusable native batch solver with configurable parallel worker workspaces.

    Owns exactly ``workers`` independent Stage B workspaces sharing one immutable
    :class:`Graph`. Releases the Python GIL for the entire batch and preserves
    deterministic input ordering across any worker count.
    """

    __slots__ = ("_graph", "_core")

    def __init__(self, graph: Graph, workers: int = 1) -> None:
        if not isinstance(graph, Graph):
            raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
        w = _coerce_nonneg_int(workers, "workers")
        self._graph = graph
        self._core = _core.BatchSolver(graph._core, w)

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def workers(self) -> int:
        return self._core.workers

    def _wrap_batch_result(
        self,
        raw: Any,
        *,
        return_solution: bool,
    ) -> Union[list[Solution], BatchSummary]:
        if return_solution:
            return [Solution(self._graph, s) for s in raw]
        return BatchSummary(raw)

    def _run_tree_sparse(
        self,
        offsets: np.ndarray,
        nodes: np.ndarray,
        values: np.ndarray,
        req_idx: Any,
        pruning_mode: str,
        *,
        return_solution: bool,
    ) -> Union[list[Solution], BatchSummary]:
        fn = (
            self._core.prize_collecting_trees_sparse
            if return_solution
            else self._core.summarize_trees_sparse
        )
        return self._wrap_batch_result(
            fn(offsets, nodes, values, req_idx, pruning_mode),
            return_solution=return_solution,
        )

    def _run_forest_sparse(
        self,
        offsets: np.ndarray,
        nodes: np.ndarray,
        values: np.ndarray,
        num_trees: int,
        pruning_mode: str,
        *,
        return_solution: bool,
    ) -> Union[list[Solution], BatchSummary]:
        fn = (
            self._core.prize_collecting_forests_sparse
            if return_solution
            else self._core.summarize_forests_sparse
        )
        return self._wrap_batch_result(
            fn(offsets, nodes, values, num_trees, pruning_mode),
            return_solution=return_solution,
        )

    def _run_steiner_sparse(
        self,
        offsets: np.ndarray,
        terminals: np.ndarray,
        *,
        return_solution: bool,
    ) -> Union[list[Solution], BatchSummary]:
        fn = (
            self._core.steiner_trees
            if return_solution
            else self._core.summarize_steiner_trees
        )
        return self._wrap_batch_result(
            fn(offsets, terminals),
            return_solution=return_solution,
        )

    def prize_collecting_tree(
        self,
        *,
        prizes: Union[Sequence[Mapping[Any, Any]], Any],
        required_node: Any = None,
        pruning: PruningMethod = "strong",
        return_solution: bool = True,
    ) -> Union[list[Solution], BatchSummary]:
        """Solve a batch of prize-collecting Steiner tree problems.

        ``prizes`` may be a sequence of per-query ``dict`` prize mappings or a
        2D array of shape ``(num_queries, num_nodes)``. Set
        ``return_solution=False`` to return compact :class:`BatchSummary` arrays
        without allocating per-query :class:`Solution` objects.
        """
        pruning_mode = _validate_pruning(pruning)
        req_idx = self._graph._resolve_required_node(required_node)
        if _is_mapping_batch(prizes):
            offsets, nodes, vals = self._graph._resolve_sparse_batch(prizes)
            return self._run_tree_sparse(
                offsets,
                nodes,
                vals,
                req_idx,
                pruning_mode,
                return_solution=return_solution,
            )
        mat = _coerce_float_2d(prizes, "prizes")
        fn = (
            self._core.prize_collecting_trees_dense
            if return_solution
            else self._core.summarize_trees_dense
        )
        return self._wrap_batch_result(
            fn(mat, req_idx, pruning_mode),
            return_solution=return_solution,
        )

    def prize_collecting_tree_sparse(
        self,
        *,
        offsets: Any,
        nodes: Any,
        prizes: Any,
        required_node: Any = None,
        pruning: PruningMethod = "strong",
        return_solution: bool = True,
    ) -> Union[list[Solution], BatchSummary]:
        """Solve a CSR-encoded sparse batch ``(offsets, nodes, prizes)`` of tree problems."""
        pruning_mode = _validate_pruning(pruning)
        req_idx = self._graph._resolve_required_node(required_node)
        off_arr, node_arr, val_arr = _prepare_csr_prize_inputs(offsets, nodes, prizes)
        return self._run_tree_sparse(
            off_arr,
            node_arr,
            val_arr,
            req_idx,
            pruning_mode,
            return_solution=return_solution,
        )

    def prize_collecting_forest(
        self,
        *,
        prizes: Union[Sequence[Mapping[Any, Any]], Any],
        num_trees: int,
        pruning: PruningMethod = "strong",
        return_solution: bool = True,
    ) -> Union[list[Solution], BatchSummary]:
        """Solve a batch of prize-collecting Steiner forest problems."""
        pruning_mode = _validate_pruning(pruning)
        k = _coerce_nonneg_int(num_trees, "num_trees")
        if _is_mapping_batch(prizes):
            offsets, nodes, vals = self._graph._resolve_sparse_batch(prizes)
            return self._run_forest_sparse(
                offsets,
                nodes,
                vals,
                k,
                pruning_mode,
                return_solution=return_solution,
            )
        mat = _coerce_float_2d(prizes, "prizes")
        fn = (
            self._core.prize_collecting_forests_dense
            if return_solution
            else self._core.summarize_forests_dense
        )
        return self._wrap_batch_result(
            fn(mat, k, pruning_mode),
            return_solution=return_solution,
        )

    def prize_collecting_forest_sparse(
        self,
        *,
        offsets: Any,
        nodes: Any,
        prizes: Any,
        num_trees: int,
        pruning: PruningMethod = "strong",
        return_solution: bool = True,
    ) -> Union[list[Solution], BatchSummary]:
        """Solve a CSR-encoded sparse batch ``(offsets, nodes, prizes)`` of forest problems."""
        pruning_mode = _validate_pruning(pruning)
        k = _coerce_nonneg_int(num_trees, "num_trees")
        off_arr, node_arr, val_arr = _prepare_csr_prize_inputs(offsets, nodes, prizes)
        return self._run_forest_sparse(
            off_arr,
            node_arr,
            val_arr,
            k,
            pruning_mode,
            return_solution=return_solution,
        )

    def steiner_tree(
        self,
        *,
        terminals: Sequence[Iterable[Any]],
        return_solution: bool = True,
    ) -> Union[list[Solution], BatchSummary]:
        """Solve a batch of mandatory-terminal Steiner tree queries via Mehlhorn's algorithm."""
        offsets, flat_terminals = self._graph._resolve_terminal_batch(terminals)
        return self._run_steiner_sparse(
            offsets, flat_terminals, return_solution=return_solution
        )

    def steiner_tree_sparse(
        self,
        *,
        offsets: Any,
        terminals: Any,
        return_solution: bool = True,
    ) -> Union[list[Solution], BatchSummary]:
        """Solve a CSR-encoded ``(offsets, terminals)`` batch of Steiner tree queries."""
        off_arr = _coerce_int_1d(offsets, "offsets")
        term_arr = _coerce_int_1d(terminals, "terminals")
        return self._run_steiner_sparse(
            off_arr, term_arr, return_solution=return_solution
        )
