"""Graph container and label/input resolution for SteinerX."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Optional, Tuple, Union

import numpy as np

from steinerx import _core, _networkx, _rustworkx
from steinerx._validation import (
    _coerce_float_1d,
    _coerce_int_2d,
    _coerce_nonneg_int,
    _validate_source_edge_ids,
    iter_validated_prize_items,
    resolve_node_sequence,
    resolve_prizes,
    resolve_required_node,
    resolve_sparse_batch,
    resolve_sparse_prizes,
    resolve_terminal_batch,
)

# One-shot mapping dispatch threshold: below ~1/16 vertex density on non-trivial
# graphs, routing through the generation-stamped sparse solver avoids dense O(n)
# prize materialization and dense singleton initialization without regressing on
# moderate/dense mappings where the compact one-shot dense solver is faster.
_ONE_SHOT_SPARSE_MIN_NODES = 64
_ONE_SHOT_SPARSE_INV_DENSITY = 16


def _use_one_shot_sparse_mapping(graph: Graph, prizes: Any) -> bool:
    return (
        isinstance(prizes, Mapping)
        and graph.num_nodes >= _ONE_SHOT_SPARSE_MIN_NODES
        and len(prizes) * _ONE_SHOT_SPARSE_INV_DENSITY <= graph.num_nodes
    )


class Graph:
    """Immutable weighted undirected multigraph backed by native Rust storage."""

    __slots__ = (
        "_core",
        "_node_labels",
        "_label_to_index",
        "_source_edge_ids",
        "_strict_int_labels",
        "_degrees_cache",
    )

    def __init__(
        self,
        core_graph: _core.Graph,
        *,
        node_labels: Optional[Tuple[Any, ...]] = None,
        label_to_index: Optional[dict[Any, int]] = None,
        source_edge_ids: Optional[Tuple[Any, ...]] = None,
        strict_int_labels: bool = False,
    ) -> None:
        self._core = core_graph
        self._node_labels = node_labels
        self._label_to_index = label_to_index
        self._source_edge_ids = source_edge_ids
        self._strict_int_labels = strict_int_labels
        self._degrees_cache: Optional[np.ndarray] = None

    @classmethod
    def from_arrays(
        cls,
        edges: Any,
        *,
        edge_costs: Any,
        num_nodes: int,
        source_edge_ids: Optional[Iterable[Any]] = None,
    ) -> Graph:
        """Build a graph directly from dense integer endpoint and float64 cost arrays."""
        n = _coerce_nonneg_int(num_nodes, "num_nodes")
        edges_arr = _coerce_int_2d(edges, "edges")
        costs_arr = _coerce_float_1d(edge_costs, "edge_costs")
        src_ids = _validate_source_edge_ids(source_edge_ids, int(edges_arr.shape[0]))
        core_graph = _core.Graph.from_arrays(edges_arr, costs_arr, n)
        return cls(core_graph, source_edge_ids=src_ids)

    @classmethod
    def _from_edges(
        cls,
        edges: Iterable[Tuple[Any, Any, Any]],
        *,
        nodes: Optional[Iterable[Any]] = None,
        source_edge_ids: Optional[Iterable[Any]] = None,
        strict_int_labels: bool = False,
    ) -> Graph:
        core_graph, node_labels, label_to_index = _core.Graph.from_labeled_edges(
            edges, nodes
        )
        src_ids = _validate_source_edge_ids(source_edge_ids, core_graph.num_edges)
        return cls(
            core_graph,
            node_labels=node_labels,
            label_to_index=label_to_index,
            source_edge_ids=src_ids,
            strict_int_labels=strict_int_labels,
        )

    @classmethod
    def from_edges(
        cls,
        edges: Iterable[Tuple[Any, Any, Any]],
        *,
        nodes: Optional[Iterable[Any]] = None,
        source_edge_ids: Optional[Iterable[Any]] = None,
    ) -> Graph:
        """Build a graph from weighted ``(u, v, cost)`` triples with non-``None`` hashable labels.

        Vertex labels are assigned dense integer IDs deterministically in
        first-seen order: vertices from ``nodes`` first (preserving isolated
        vertices), then edge endpoints in input order. ``None`` is reserved as
        the sentinel for omitted node arguments (such as ``required_node=None``)
        and raises ``ValueError``.
        """
        return cls._from_edges(
            edges,
            nodes=nodes,
            source_edge_ids=source_edge_ids,
            strict_int_labels=False,
        )

    @classmethod
    def from_networkx(
        cls,
        graph: Any,
        *,
        weight: Optional[str] = "weight",
        default_cost: Optional[float] = 1.0,
    ) -> Graph:
        """Build a graph from an undirected NetworkX ``Graph`` or ``MultiGraph``.

        Node labels and isolated nodes are preserved in ``graph.nodes`` order.
        ``source_edge_ids`` stores ``(u, v)`` for ``Graph`` and ``(u, v, key)``
        for ``MultiGraph``.
        """
        return _networkx.from_networkx(
            cls,
            graph,
            weight=weight,
            default_cost=default_cost,
        )

    @classmethod
    def from_rustworkx(
        cls,
        graph: Any,
        *,
        weight_fn: Optional[Callable[[Any], Any]] = None,
        default_cost: Optional[float] = 1.0,
    ) -> Graph:
        """Build an immutable graph snapshot from an undirected rustworkx ``PyGraph``.

        Original ``rustworkx`` integer node indices (including isolated nodes
        and any non-contiguous surviving indices after node deletions) are
        preserved as SteinerX node labels. ``source_edge_ids`` stores the
        original ``rustworkx`` integer edge indices for exact parallel-edge
        recovery in :meth:`Forest.to_rustworkx` / :meth:`Solution.to_rustworkx`.

        When surviving node indices are contiguous ``0..num_nodes-1``, the
        graph is constructed via the dense array fast path without label
        mapping overhead. When holes exist (e.g. ``[0, 2, 5]``), label-based
        inputs (``prizes`` dicts, ``terminals``, ``required_node``,
        ``sources``/``targets``, ``solution.nodes``) use the original
        ``rustworkx`` node indices, while positional numeric inputs and outputs
        (NumPy prize arrays, CSR sparse batch node arrays,
        ``solution.node_indices``, dense distance arrays) use SteinerX's
        internal dense ``0..num_nodes-1`` indices.

        Conversion is a point-in-time snapshot; mutating the source
        ``PyGraph`` afterward can invalidate payload recovery in
        ``to_rustworkx(graph)``.
        """
        return _rustworkx.from_rustworkx(
            cls,
            graph,
            weight_fn=weight_fn,
            default_cost=default_cost,
        )

    @property
    def num_nodes(self) -> int:
        return self._core.num_nodes

    @property
    def num_edges(self) -> int:
        return self._core.num_edges

    @property
    def node_labels(self) -> Sequence[Any]:
        if self._node_labels is None:
            return range(self._core.num_nodes)
        return self._node_labels

    @property
    def source_edge_ids(self) -> Optional[Tuple[Any, ...]]:
        return self._source_edge_ids

    def degree(self, node: Any) -> int:
        """Return the non-self-loop degree of ``node``."""
        if node is None:
            raise KeyError(None)
        idx = self._resolve_required_node(node)
        assert idx is not None
        return self._core.degree(idx)

    @property
    def degrees(self) -> np.ndarray:
        """Read-only ``int64`` array of non-self-loop degrees aligned with dense vertex IDs."""
        if self._degrees_cache is None:
            self._degrees_cache = self._core.degrees
        return self._degrees_cache

    def _node_label(self, index: int) -> Any:
        if self._node_labels is None:
            return index
        return self._node_labels[index]

    def _iter_validated_prize_items(
        self,
        prizes: Mapping[Any, Any],
    ) -> Iterable[Tuple[int, float]]:
        return iter_validated_prize_items(
            prizes,
            num_nodes=self.num_nodes,
            label_to_index=self._label_to_index,
            strict_int_labels=self._strict_int_labels,
        )

    def _resolve_sparse_batch(
        self,
        prizes: Sequence[Mapping[Any, Any]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return resolve_sparse_batch(
            prizes,
            num_nodes=self.num_nodes,
            label_to_index=self._label_to_index,
            strict_int_labels=self._strict_int_labels,
        )

    def _resolve_sparse_prizes(
        self, prizes: Mapping[Any, Any]
    ) -> list[Tuple[int, float]]:
        return resolve_sparse_prizes(
            prizes,
            num_nodes=self.num_nodes,
            label_to_index=self._label_to_index,
            strict_int_labels=self._strict_int_labels,
        )

    def _resolve_prizes(self, prizes: Union[Mapping[Any, Any], Any]) -> np.ndarray:
        return resolve_prizes(
            prizes,
            num_nodes=self.num_nodes,
            label_to_index=self._label_to_index,
            strict_int_labels=self._strict_int_labels,
        )

    def _resolve_required_node(self, required_node: Any) -> Optional[int]:
        return resolve_required_node(
            required_node,
            num_nodes=self.num_nodes,
            label_to_index=self._label_to_index,
            strict_int_labels=self._strict_int_labels,
        )

    def _resolve_node_sequence(self, nodes: Any, name: str) -> np.ndarray:
        return resolve_node_sequence(
            nodes,
            name,
            label_to_index=self._label_to_index,
            strict_int_labels=self._strict_int_labels,
        )

    def _resolve_terminal_batch(
        self,
        batches: Sequence[Iterable[Any]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        return resolve_terminal_batch(
            batches,
            label_to_index=self._label_to_index,
            strict_int_labels=self._strict_int_labels,
        )
