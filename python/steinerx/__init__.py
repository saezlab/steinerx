"""SteinerX: fast prize-collecting Steiner tree and forest routines backed by Rust."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from steinerx import _core

__all__ = [
    "Forest",
    "Graph",
    "Solution",
    "prize_collecting_forest",
    "prize_collecting_tree",
]

_INT64_MAX = np.iinfo(np.int64).max


def _coerce_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be nonnegative, got {ival}")
    return ival


def _coerce_int_2d(edges: Any, name: str = "edges") -> np.ndarray:
    if isinstance(edges, (list, tuple)) and len(edges) == 0:
        return np.empty((0, 2), dtype=np.int64)
    arr = np.asarray(edges)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (m, 2), got {arr.shape}")
    if (
        arr.shape[0] == 0
        and arr.dtype != np.bool_
        and (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating))
    ):
        return np.empty((0, 2), dtype=np.int64)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {arr.dtype}")
    if arr.dtype == np.uint64 and arr.size > 0 and int(arr.max()) > _INT64_MAX:
        raise OverflowError(f"{name} contains values exceeding signed 64-bit integer range")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _coerce_int_1d(values: Any, name: str) -> np.ndarray:
    if isinstance(values, (list, tuple)) and len(values) == 0:
        return np.empty(0, dtype=np.int64)
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {arr.dtype}")
    if arr.dtype == np.uint64 and arr.size > 0 and int(arr.max()) > _INT64_MAX:
        raise OverflowError(f"{name} contains values exceeding signed 64-bit integer range")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _coerce_float_1d(values: Any, name: str) -> np.ndarray:
    if isinstance(values, (list, tuple)) and len(values) == 0:
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{name} must have a real numeric dtype, got {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _coerce_nonneg_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {fval}")
    return fval


def _validate_source_edge_ids(
    source_edge_ids: Optional[Iterable[Any]],
    num_edges: int,
) -> Optional[Tuple[Any, ...]]:
    if source_edge_ids is None:
        return None
    ids = tuple(source_edge_ids)
    if len(ids) != num_edges:
        raise ValueError(
            f"source_edge_ids has length {len(ids)}, expected {num_edges} to match edges"
        )
    return ids


class Graph:
    """Immutable weighted undirected multigraph backed by native Rust storage."""

    __slots__ = ("_core", "_node_labels", "_label_to_index", "_source_edge_ids")

    def __init__(
        self,
        core_graph: _core.Graph,
        *,
        node_labels: Optional[Tuple[Any, ...]] = None,
        label_to_index: Optional[dict[Any, int]] = None,
        source_edge_ids: Optional[Tuple[Any, ...]] = None,
    ) -> None:
        self._core = core_graph
        self._node_labels = node_labels
        self._label_to_index = label_to_index
        self._source_edge_ids = source_edge_ids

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
    def from_edges(
        cls,
        edges: Iterable[Tuple[Any, Any, Any]],
        *,
        nodes: Optional[Iterable[Any]] = None,
        source_edge_ids: Optional[Iterable[Any]] = None,
    ) -> Graph:
        """Build a graph from weighted ``(u, v, cost)`` triples with hashable labels.

        Vertex labels are assigned dense integer IDs deterministically in
        first-seen order: vertices from ``nodes`` first (preserving isolated
        vertices), then edge endpoints in input order.
        """
        labels: list[Any] = []
        label_to_index: dict[Any, int] = {}

        def intern(label: Any) -> int:
            idx = label_to_index.get(label)
            if idx is None:
                idx = len(labels)
                label_to_index[label] = idx
                labels.append(label)
            return idx

        if nodes is not None:
            for node in nodes:
                intern(node)

        endpoints: list[Tuple[int, int]] = []
        costs: list[float] = []
        for edge_idx, triple in enumerate(edges):
            if not isinstance(triple, (tuple, list)) or len(triple) != 3:
                raise ValueError(
                    f"edge {edge_idx} must be a (u, v, cost) triple, got {triple!r}"
                )
            u_label, v_label, raw_cost = triple
            cost = _coerce_nonneg_finite_float(raw_cost, f"edge {edge_idx} cost")
            u_idx = intern(u_label)
            v_idx = intern(v_label)
            endpoints.append((u_idx, v_idx))
            costs.append(cost)

        num_edges = len(endpoints)
        src_ids = _validate_source_edge_ids(source_edge_ids, num_edges)

        if num_edges == 0:
            edges_arr = np.empty((0, 2), dtype=np.int64)
            costs_arr = np.empty(0, dtype=np.float64)
        else:
            edges_arr = np.asarray(endpoints, dtype=np.int64)
            costs_arr = np.asarray(costs, dtype=np.float64)

        core_graph = _core.Graph.from_arrays(edges_arr, costs_arr, len(labels))
        return cls(
            core_graph,
            node_labels=tuple(labels),
            label_to_index=label_to_index,
            source_edge_ids=src_ids,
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

    def _node_label(self, index: int) -> Any:
        if self._node_labels is None:
            return index
        return self._node_labels[index]

    def _resolve_prizes(self, prizes: Union[Mapping[Any, Any], Any]) -> np.ndarray:
        if isinstance(prizes, Mapping):
            out = np.zeros(self.num_nodes, dtype=np.float64)
            label_to_index = self._label_to_index
            num_nodes = self.num_nodes
            for label, raw_value in prizes.items():
                if label_to_index is None:
                    if isinstance(label, bool) or not isinstance(label, numbers.Integral):
                        raise KeyError(label)
                    idx = int(label)
                    if idx < 0 or idx >= num_nodes:
                        raise KeyError(label)
                else:
                    idx = label_to_index[label]
                out[idx] = _coerce_nonneg_finite_float(raw_value, f"prize[{label!r}]")
            return out
        arr = _coerce_float_1d(prizes, "prizes")
        if arr.shape[0] != self.num_nodes:
            raise ValueError(
                f"received {arr.shape[0]} prizes for {self.num_nodes} vertices"
            )
        return arr

    def _resolve_required_node(self, required_node: Any) -> Optional[int]:
        if required_node is None:
            return None
        if self._label_to_index is not None:
            return self._label_to_index[required_node]
        if isinstance(required_node, bool) or not isinstance(
            required_node, numbers.Integral
        ):
            raise KeyError(required_node)
        idx = int(required_node)
        if idx < 0 or idx >= self.num_nodes:
            raise KeyError(required_node)
        return idx


class Forest:
    """Validated acyclic selection of vertices and edges in a :class:`Graph`."""

    __slots__ = (
        "_graph",
        "_core",
        "_node_indices_cache",
        "_edge_indices_cache",
        "_nodes_cache",
        "_edges_cache",
    )

    def __init__(self, graph: Graph, core_forest: _core.Forest) -> None:
        self._graph = graph
        self._core = core_forest
        self._node_indices_cache: Optional[np.ndarray] = None
        self._edge_indices_cache: Optional[np.ndarray] = None
        self._nodes_cache: Optional[Tuple[Any, ...]] = None
        self._edges_cache: Optional[Tuple[Tuple[Any, Any, float], ...]] = None

    @classmethod
    def from_indices(
        cls,
        graph: Graph,
        *,
        node_indices: Any,
        edge_indices: Any,
    ) -> Forest:
        """Create a validated forest selection from dense node and edge indices."""
        if not isinstance(graph, Graph):
            raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
        nodes_arr = _coerce_int_1d(node_indices, "node_indices")
        edges_arr = _coerce_int_1d(edge_indices, "edge_indices")
        core_forest = _core.Forest.from_indices(graph._core, nodes_arr, edges_arr)
        return cls(graph, core_forest)

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def node_indices(self) -> np.ndarray:
        """Read-only ``int64`` NumPy array of selected dense vertex IDs."""
        if self._node_indices_cache is None:
            self._node_indices_cache = self._core.node_indices
        return self._node_indices_cache

    @property
    def edge_indices(self) -> np.ndarray:
        """Read-only ``int64`` NumPy array of selected dense edge IDs."""
        if self._edge_indices_cache is None:
            self._edge_indices_cache = self._core.edge_indices
        return self._edge_indices_cache

    @property
    def num_components(self) -> int:
        return self._core.num_components

    @property
    def nodes(self) -> Tuple[Any, ...]:
        """Lazily materialized tuple of selected vertex labels."""
        if self._nodes_cache is None:
            graph = self._graph
            self._nodes_cache = tuple(
                graph._node_label(int(i)) for i in self.node_indices
            )
        return self._nodes_cache

    @property
    def edges(self) -> Tuple[Tuple[Any, Any, float], ...]:
        """Lazily materialized tuple of selected ``(u, v, cost)`` triples."""
        if self._edges_cache is None:
            graph = self._graph
            core_graph = graph._core
            items: list[Tuple[Any, Any, float]] = []
            for raw_idx in self.edge_indices:
                u, v, cost = core_graph.edge_triple(int(raw_idx))
                items.append((graph._node_label(u), graph._node_label(v), cost))
            self._edges_cache = tuple(items)
        return self._edges_cache


class Solution:
    """Result returned by high-level prize-collecting Steiner solvers."""

    __slots__ = ("_graph", "_core", "_forest")

    def __init__(self, graph: Graph, core_solution: _core.Solution) -> None:
        self._graph = graph
        self._core = core_solution
        self._forest: Optional[Forest] = None

    @property
    def objective(self) -> float:
        return self._core.objective

    @property
    def forest(self) -> Forest:
        if self._forest is None:
            self._forest = Forest(self._graph, self._core.forest)
        return self._forest

    @property
    def node_indices(self) -> np.ndarray:
        """Read-only ``int64`` NumPy array of selected dense vertex IDs."""
        return self.forest.node_indices

    @property
    def edge_indices(self) -> np.ndarray:
        """Read-only ``int64`` NumPy array of selected dense edge IDs."""
        return self.forest.edge_indices

    @property
    def num_components(self) -> int:
        return self._core.num_components

    @property
    def nodes(self) -> Tuple[Any, ...]:
        """Lazily materialized tuple of selected vertex labels."""
        return self.forest.nodes

    @property
    def edges(self) -> Tuple[Tuple[Any, Any, float], ...]:
        """Lazily materialized tuple of selected ``(u, v, cost)`` triples."""
        return self.forest.edges


def prize_collecting_tree(
    graph: Graph,
    *,
    prizes: Union[Mapping[Any, Any], Any],
    required_node: Any = None,
) -> Solution:
    """Solve the prize-collecting Steiner tree problem with strong pruning."""
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
    prize_arr = graph._resolve_prizes(prizes)
    req_idx = graph._resolve_required_node(required_node)
    core_sol = _core.prize_collecting_tree(graph._core, prize_arr, req_idx)
    return Solution(graph, core_sol)


def prize_collecting_forest(
    graph: Graph,
    *,
    prizes: Union[Mapping[Any, Any], Any],
    num_trees: int,
) -> Solution:
    """Solve the prize-collecting Steiner forest problem with strong pruning."""
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
    k = _coerce_nonneg_int(num_trees, "num_trees")
    prize_arr = graph._resolve_prizes(prizes)
    core_sol = _core.prize_collecting_forest(graph._core, prize_arr, k)
    return Solution(graph, core_sol)
