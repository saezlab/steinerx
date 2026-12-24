"""Native parallel BatchSolver wrapper for SteinerX."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Tuple, Union

import numpy as np

from steinerx import _core
from steinerx._graph import Graph
from steinerx._results import BatchCounts, BatchMasks, BatchSummary, Solution
from steinerx._validation import (
    PruningMethod,
    _coerce_float_1d,
    _coerce_float_2d,
    _coerce_int_1d,
    _coerce_nonneg_int,
    _coerce_optional_batch_edge_costs,
    _extract_selected_edge_costs,
    _validate_batch_return_mode,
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
        cost_arr: Any,
        return_solution: bool,
        return_masks: bool,
        return_counts: bool,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        if return_counts:
            return BatchCounts(raw)
        if return_masks:
            return BatchMasks(raw)
        if return_solution:
            if cost_arr is None:
                return [Solution(self._graph, s) for s in raw]
            return [
                Solution(
                    self._graph,
                    s,
                    _selected_edge_costs=_extract_selected_edge_costs(
                        cost_arr, s.edge_indices, query_index=q
                    ),
                )
                for q, s in enumerate(raw)
            ]
        return BatchSummary(raw)

    def _run_tree_sparse(
        self,
        offsets: np.ndarray,
        nodes: np.ndarray,
        values: np.ndarray,
        req_idx: Any,
        pruning_mode: str,
        cost_arr: Any,
        *,
        return_solution: bool,
        return_masks: bool,
        return_counts: bool,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        if return_counts:
            fn = self._core.counts_trees_sparse
        elif return_masks:
            fn = self._core.masks_trees_sparse
        elif return_solution:
            fn = self._core.prize_collecting_trees_sparse
        else:
            fn = self._core.summarize_trees_sparse
        return self._wrap_batch_result(
            fn(offsets, nodes, values, req_idx, pruning_mode, cost_arr),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def _run_forest_sparse(
        self,
        offsets: np.ndarray,
        nodes: np.ndarray,
        values: np.ndarray,
        num_trees: int,
        pruning_mode: str,
        cost_arr: Any,
        *,
        return_solution: bool,
        return_masks: bool,
        return_counts: bool,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        if return_counts:
            fn = self._core.counts_forests_sparse
        elif return_masks:
            fn = self._core.masks_forests_sparse
        elif return_solution:
            fn = self._core.prize_collecting_forests_sparse
        else:
            fn = self._core.summarize_forests_sparse
        return self._wrap_batch_result(
            fn(offsets, nodes, values, num_trees, pruning_mode, cost_arr),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def _run_steiner_sparse(
        self,
        offsets: np.ndarray,
        terminals: np.ndarray,
        cost_arr: Any,
        *,
        return_solution: bool,
        return_masks: bool,
        return_counts: bool,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        if return_counts:
            fn = self._core.counts_steiner_trees
        elif return_masks:
            fn = self._core.masks_steiner_trees
        elif return_solution:
            fn = self._core.steiner_trees
        else:
            fn = self._core.summarize_steiner_trees
        return self._wrap_batch_result(
            fn(offsets, terminals, cost_arr),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def prize_collecting_tree(
        self,
        *,
        prizes: Union[Sequence[Mapping[Any, Any]], Any],
        required_node: Any = None,
        pruning: PruningMethod = "strong",
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        """Solve a batch of prize-collecting Steiner tree problems.

        ``prizes`` may be a sequence of per-query ``dict`` prize mappings or a
        2D array of shape ``(num_queries, num_nodes)``. ``edge_costs`` may be
        ``None`` (graph defaults), a 1D array of shape ``(num_edges,)`` shared
        across all queries, or a 2D array of shape ``(num_queries, num_edges)``.
        Set ``return_counts=True`` to stream per-vertex and per-edge selection
        counts into :class:`BatchCounts` without materializing per-query masks,
        ``return_masks=True`` to return dense binary :class:`BatchMasks` arrays,
        or ``return_solution=False`` to return compact :class:`BatchSummary`
        arrays. These alternative return modes are mutually exclusive.
        """
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        pruning_mode = _validate_pruning(pruning)
        req_idx = self._graph._resolve_required_node(required_node)
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        if _is_mapping_batch(prizes):
            offsets, nodes, vals = self._graph._resolve_sparse_batch(prizes)
            return self._run_tree_sparse(
                offsets,
                nodes,
                vals,
                req_idx,
                pruning_mode,
                cost_arr,
                return_solution=return_solution,
                return_masks=return_masks,
                return_counts=return_counts,
            )
        mat = _coerce_float_2d(prizes, "prizes")
        if return_counts:
            fn = self._core.counts_trees_dense
        elif return_masks:
            fn = self._core.masks_trees_dense
        elif return_solution:
            fn = self._core.prize_collecting_trees_dense
        else:
            fn = self._core.summarize_trees_dense
        return self._wrap_batch_result(
            fn(mat, req_idx, pruning_mode, cost_arr),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def prize_collecting_tree_sparse(
        self,
        *,
        offsets: Any,
        nodes: Any,
        prizes: Any,
        required_node: Any = None,
        pruning: PruningMethod = "strong",
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        """Solve a CSR-encoded sparse batch ``(offsets, nodes, prizes)`` of tree problems."""
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        pruning_mode = _validate_pruning(pruning)
        req_idx = self._graph._resolve_required_node(required_node)
        off_arr, node_arr, val_arr = _prepare_csr_prize_inputs(offsets, nodes, prizes)
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        return self._run_tree_sparse(
            off_arr,
            node_arr,
            val_arr,
            req_idx,
            pruning_mode,
            cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def prize_collecting_forest(
        self,
        *,
        prizes: Union[Sequence[Mapping[Any, Any]], Any],
        num_trees: int,
        pruning: PruningMethod = "strong",
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        """Solve a batch of prize-collecting Steiner forest problems."""
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        pruning_mode = _validate_pruning(pruning)
        k = _coerce_nonneg_int(num_trees, "num_trees")
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        if _is_mapping_batch(prizes):
            offsets, nodes, vals = self._graph._resolve_sparse_batch(prizes)
            return self._run_forest_sparse(
                offsets,
                nodes,
                vals,
                k,
                pruning_mode,
                cost_arr,
                return_solution=return_solution,
                return_masks=return_masks,
                return_counts=return_counts,
            )
        mat = _coerce_float_2d(prizes, "prizes")
        if return_counts:
            fn = self._core.counts_forests_dense
        elif return_masks:
            fn = self._core.masks_forests_dense
        elif return_solution:
            fn = self._core.prize_collecting_forests_dense
        else:
            fn = self._core.summarize_forests_dense
        return self._wrap_batch_result(
            fn(mat, k, pruning_mode, cost_arr),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def prize_collecting_forest_sparse(
        self,
        *,
        offsets: Any,
        nodes: Any,
        prizes: Any,
        num_trees: int,
        pruning: PruningMethod = "strong",
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        """Solve a CSR-encoded sparse batch ``(offsets, nodes, prizes)`` of forest problems."""
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        pruning_mode = _validate_pruning(pruning)
        k = _coerce_nonneg_int(num_trees, "num_trees")
        off_arr, node_arr, val_arr = _prepare_csr_prize_inputs(offsets, nodes, prizes)
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        return self._run_forest_sparse(
            off_arr,
            node_arr,
            val_arr,
            k,
            pruning_mode,
            cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def steiner_tree(
        self,
        *,
        terminals: Sequence[Iterable[Any]],
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        """Solve a batch of mandatory-terminal Steiner tree queries via Mehlhorn's algorithm."""
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        offsets, flat_terminals = self._graph._resolve_terminal_batch(terminals)
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        return self._run_steiner_sparse(
            offsets,
            flat_terminals,
            cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def steiner_tree_sparse(
        self,
        *,
        offsets: Any,
        terminals: Any,
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[list[Solution], BatchSummary, BatchMasks, BatchCounts]:
        """Solve a CSR-encoded ``(offsets, terminals)`` batch of Steiner tree queries."""
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        off_arr = _coerce_int_1d(offsets, "offsets")
        term_arr = _coerce_int_1d(terminals, "terminals")
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        return self._run_steiner_sparse(
            off_arr,
            term_arr,
            cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
