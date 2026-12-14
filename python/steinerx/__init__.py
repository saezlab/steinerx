"""SteinerX: fast Steiner tree, prize-collecting Steiner, and shortest-path routines implemented in Rust."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping
from typing import Any, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from steinerx import _core

PruningMethod = Literal["strong", "gw"]

__all__ = [
    "BatchSolver",
    "BatchSummary",
    "Forest",
    "Graph",
    "Solution",
    "Solver",
    "multi_source_distances",
    "prize_collecting_forest",
    "prize_collecting_tree",
    "steiner_tree",
]

_INT64_MAX = np.iinfo(np.int64).max
_MISSING = object()


def _import_networkx() -> Any:
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError(
            "networkx is required for NetworkX conversion; install it with `pip install networkx`"
        ) from exc
    return nx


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


def _coerce_float_2d(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array of shape (q, num_nodes), got shape {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{name} must have a real numeric dtype, got {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.float64)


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
        core_graph, node_labels, label_to_index = _core.Graph.from_labeled_edges(
            edges, nodes
        )
        src_ids = _validate_source_edge_ids(source_edge_ids, core_graph.num_edges)
        return cls(
            core_graph,
            node_labels=node_labels,
            label_to_index=label_to_index,
            source_edge_ids=src_ids,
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
        nx = _import_networkx()
        if not isinstance(graph, nx.Graph):
            raise TypeError(
                f"graph must be a NetworkX Graph or MultiGraph, got {type(graph).__name__}"
            )
        if graph.is_directed():
            raise TypeError(
                "directed NetworkX graphs are not supported; pass an undirected Graph or MultiGraph"
            )
        if weight is None and default_cost is None:
            raise ValueError("default_cost cannot be None when weight is None")
        fallback_cost = (
            None
            if default_cost is None
            else _coerce_nonneg_finite_float(default_cost, "default_cost")
        )

        edge_triples: list[Tuple[Any, Any, Any]] = []
        source_ids: list[Tuple[Any, ...]] = []

        if graph.is_multigraph():
            for u, v, key, data in graph.edges(keys=True, data=True):
                edge_id = (u, v, key)
                if weight is None:
                    cost = fallback_cost
                else:
                    cost = data.get(weight, _MISSING)
                    if cost is _MISSING:
                        if fallback_cost is None:
                            raise KeyError(
                                f"edge {edge_id!r} is missing weight attribute {weight!r}"
                            )
                        cost = fallback_cost
                edge_triples.append((u, v, cost))
                source_ids.append(edge_id)
        else:
            for u, v, data in graph.edges(data=True):
                edge_id = (u, v)
                if weight is None:
                    cost = fallback_cost
                else:
                    cost = data.get(weight, _MISSING)
                    if cost is _MISSING:
                        if fallback_cost is None:
                            raise KeyError(
                                f"edge {edge_id!r} is missing weight attribute {weight!r}"
                            )
                        cost = fallback_cost
                edge_triples.append((u, v, cost))
                source_ids.append(edge_id)

        return cls.from_edges(
            edge_triples,
            nodes=graph.nodes,
            source_edge_ids=source_ids,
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

    def _resolve_sparse_batch(
        self,
        prizes: Sequence[Mapping[Any, Any]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        label_to_index = self._label_to_index
        num_nodes = self.num_nodes
        isfinite = math.isfinite
        offsets: list[int] = [0]
        nodes: list[int] = []
        values: list[float] = []
        for query in prizes:
            if not isinstance(query, Mapping):
                raise TypeError(
                    f"sparse prize batch elements must be mappings, got {type(query).__name__}"
                )
            for label, raw_value in query.items():
                if label_to_index is None:
                    if isinstance(label, bool) or not isinstance(label, numbers.Integral):
                        raise KeyError(label)
                    idx = int(label)
                    if idx < 0 or idx >= num_nodes:
                        raise KeyError(label)
                else:
                    idx = label_to_index[label]
                val_type = type(raw_value)
                if val_type is float:
                    if not isfinite(raw_value) or raw_value < 0.0:
                        raise ValueError(
                            f"prize[{label!r}] must be finite and nonnegative, got {raw_value}"
                        )
                    val = raw_value
                elif val_type is int:
                    if raw_value < 0:
                        raise ValueError(
                            f"prize[{label!r}] must be finite and nonnegative, got {float(raw_value)}"
                        )
                    val = float(raw_value)
                else:
                    val = _coerce_nonneg_finite_float(raw_value, f"prize[{label!r}]")
                if val > 0.0:
                    nodes.append(idx)
                    values.append(val)
            offsets.append(len(nodes))
        return (
            np.asarray(offsets, dtype=np.int64),
            np.asarray(nodes, dtype=np.int64),
            np.asarray(values, dtype=np.float64),
        )

    def _resolve_sparse_prizes(self, prizes: Mapping[Any, Any]) -> list[Tuple[int, float]]:
        label_to_index = self._label_to_index
        num_nodes = self.num_nodes
        isfinite = math.isfinite
        entries: list[Tuple[int, float]] = []
        for label, raw_value in prizes.items():
            if label_to_index is None:
                if isinstance(label, bool) or not isinstance(label, numbers.Integral):
                    raise KeyError(label)
                idx = int(label)
                if idx < 0 or idx >= num_nodes:
                    raise KeyError(label)
            else:
                idx = label_to_index[label]
            val_type = type(raw_value)
            if val_type is float:
                if not isfinite(raw_value) or raw_value < 0.0:
                    raise ValueError(
                        f"prize[{label!r}] must be finite and nonnegative, got {raw_value}"
                    )
                val = raw_value
            elif val_type is int:
                if raw_value < 0:
                    raise ValueError(
                        f"prize[{label!r}] must be finite and nonnegative, got {float(raw_value)}"
                    )
                val = float(raw_value)
            else:
                val = _coerce_nonneg_finite_float(raw_value, f"prize[{label!r}]")
            if val > 0.0:
                entries.append((idx, val))
        return entries

    def _resolve_prizes(self, prizes: Union[Mapping[Any, Any], Any]) -> np.ndarray:
        if isinstance(prizes, Mapping):
            out = np.zeros(self.num_nodes, dtype=np.float64)
            label_to_index = self._label_to_index
            num_nodes = self.num_nodes
            isfinite = math.isfinite
            for label, raw_value in prizes.items():
                if label_to_index is None:
                    if isinstance(label, bool) or not isinstance(label, numbers.Integral):
                        raise KeyError(label)
                    idx = int(label)
                    if idx < 0 or idx >= num_nodes:
                        raise KeyError(label)
                else:
                    idx = label_to_index[label]
                val_type = type(raw_value)
                if val_type is float:
                    if not isfinite(raw_value) or raw_value < 0.0:
                        raise ValueError(
                            f"prize[{label!r}] must be finite and nonnegative, got {raw_value}"
                        )
                    out[idx] = raw_value
                elif val_type is int:
                    if raw_value < 0:
                        raise ValueError(
                            f"prize[{label!r}] must be finite and nonnegative, got {float(raw_value)}"
                        )
                    out[idx] = float(raw_value)
                else:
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

    def _resolve_node_sequence(self, nodes: Any, name: str) -> np.ndarray:
        label_to_index = self._label_to_index
        if label_to_index is None:
            if isinstance(nodes, np.ndarray):
                return _coerce_int_1d(nodes, name)
            resolved: list[int] = []
            for item in nodes:
                if isinstance(item, bool) or not isinstance(item, numbers.Integral):
                    raise ValueError(
                        f"{name} must contain integer vertex IDs, got {item!r}"
                    )
                ival = int(item)
                if ival > _INT64_MAX:
                    raise OverflowError(
                        f"{name} contains values exceeding signed 64-bit integer range"
                    )
                resolved.append(ival)
            if not resolved:
                return np.empty(0, dtype=np.int64)
            return np.asarray(resolved, dtype=np.int64)
        resolved = [label_to_index[label] for label in nodes]
        if not resolved:
            return np.empty(0, dtype=np.int64)
        return np.asarray(resolved, dtype=np.int64)

    def _resolve_terminal_batch(
        self,
        batches: Sequence[Iterable[Any]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        offsets: list[int] = [0]
        chunks: list[np.ndarray] = []
        total = 0
        for query in batches:
            arr = self._resolve_node_sequence(query, "terminals")
            chunks.append(arr)
            total += int(arr.shape[0])
            offsets.append(total)
        flat = (
            np.concatenate(chunks)
            if chunks
            else np.empty(0, dtype=np.int64)
        )
        return np.asarray(offsets, dtype=np.int64), flat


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

    def to_networkx(
        self,
        graph: Any = None,
        *,
        weight: Optional[str] = "weight",
    ) -> Any:
        """Convert this forest to a NetworkX graph.

        When ``graph`` is provided, returns a new graph of the same undirected
        NetworkX type containing the selected nodes and edges with their
        original node, edge, and graph attributes (preserving isolated selected
        nodes). When ``graph`` is omitted, builds a fresh ``nx.Graph`` from
        :attr:`nodes` and :attr:`edges`.
        """
        nx = _import_networkx()
        if graph is None:
            out = nx.Graph()
            out.add_nodes_from(self.nodes)
            if weight is None:
                out.add_edges_from((u, v) for u, v, _ in self.edges)
            else:
                for u, v, cost in self.edges:
                    out.add_edge(u, v)
                    out.edges[u, v][weight] = cost
            return out

        if not isinstance(graph, nx.Graph):
            raise TypeError(
                f"graph must be a NetworkX Graph or MultiGraph, got {type(graph).__name__}"
            )
        if graph.is_directed():
            raise TypeError(
                "directed NetworkX graphs are not supported; pass an undirected Graph or MultiGraph"
            )

        out = graph.__class__()
        out.graph.update(graph.graph)
        for node in self.nodes:
            out.add_node(node)
            out.nodes[node].update(graph.nodes[node])

        if graph.is_multigraph():
            src_ids = self._graph.source_edge_ids
            if src_ids is not None:
                for raw_idx in self.edge_indices:
                    src_id = src_ids[int(raw_idx)]
                    if isinstance(src_id, tuple) and len(src_id) == 3:
                        u, v, key = src_id
                        out.add_edge(u, v, key=key)
                        out.edges[u, v, key].update(graph.edges[u, v, key])
                    else:
                        u, v, cost = self._graph._core.edge_triple(int(raw_idx))
                        lu, lv = self._graph._node_label(u), self._graph._node_label(v)
                        if weight is None:
                            out.add_edge(lu, lv)
                        else:
                            edge_key = out.add_edge(lu, lv)
                            out.edges[lu, lv, edge_key][weight] = cost
            else:
                for u, v, cost in self.edges:
                    edge_dict = graph.get_edge_data(u, v)
                    if edge_dict is None:
                        raise KeyError((u, v))
                    matched_key = None
                    if weight is not None:
                        for key, data in edge_dict.items():
                            if data.get(weight) == cost:
                                matched_key = key
                                break
                    if matched_key is None:
                        matched_key = next(iter(edge_dict))
                    out.add_edge(u, v, key=matched_key)
                    out.edges[u, v, matched_key].update(edge_dict[matched_key])
        else:
            for u, v, _ in self.edges:
                out.add_edge(u, v)
                out.edges[u, v].update(graph.edges[u, v])

        return out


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

    def to_networkx(
        self,
        graph: Any = None,
        *,
        weight: Optional[str] = "weight",
    ) -> Any:
        """Convert this solution to a NetworkX graph (or subgraph of ``graph``)."""
        return self.forest.to_networkx(graph, weight=weight)


def _validate_pruning(pruning: Any) -> str:
    if not isinstance(pruning, str):
        raise TypeError(f"pruning must be 'strong' or 'gw', got {type(pruning).__name__}")
    if pruning not in ("strong", "gw"):
        raise ValueError(f"pruning must be 'strong' or 'gw', got {pruning!r}")
    return pruning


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
    ) -> Solution:
        """Solve the prize-collecting Steiner tree problem using the reusable workspace."""
        pruning_mode = _validate_pruning(pruning)
        req_idx = self._graph._resolve_required_node(required_node)
        if isinstance(prizes, Mapping):
            sparse = self._graph._resolve_sparse_prizes(prizes)
            core_sol = self._core.prize_collecting_tree_sparse(
                sparse, req_idx, pruning_mode
            )
        else:
            prize_arr = self._graph._resolve_prizes(prizes)
            core_sol = self._core.prize_collecting_tree(
                prize_arr, req_idx, pruning_mode
            )
        return Solution(self._graph, core_sol)

    def prize_collecting_forest(
        self,
        *,
        prizes: Union[Mapping[Any, Any], Any],
        num_trees: int,
        pruning: PruningMethod = "strong",
    ) -> Solution:
        """Solve the prize-collecting Steiner forest problem using the reusable workspace."""
        pruning_mode = _validate_pruning(pruning)
        k = _coerce_nonneg_int(num_trees, "num_trees")
        if isinstance(prizes, Mapping):
            sparse = self._graph._resolve_sparse_prizes(prizes)
            core_sol = self._core.prize_collecting_forest_sparse(
                sparse, k, pruning_mode
            )
        else:
            prize_arr = self._graph._resolve_prizes(prizes)
            core_sol = self._core.prize_collecting_forest(
                prize_arr, k, pruning_mode
            )
        return Solution(self._graph, core_sol)

    def steiner_tree(self, *, terminals: Iterable[Any]) -> Solution:
        """Compute a Mehlhorn 2-approximate Steiner tree spanning ``terminals``."""
        term_arr = self._graph._resolve_node_sequence(terminals, "terminals")
        core_sol = self._core.steiner_tree(term_arr)
        return Solution(self._graph, core_sol)

    def multi_source_distances(
        self,
        *,
        sources: Iterable[Any],
        targets: Optional[Iterable[Any]] = None,
        cutoff: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute shortest distances and nearest-source Voronoi indices from ``sources``.

        When ``targets`` is provided, stops early once all targets settle and
        returns arrays aligned with ``targets``.
        """
        src_arr = self._graph._resolve_node_sequence(sources, "sources")
        tgt_arr = (
            None
            if targets is None
            else self._graph._resolve_node_sequence(targets, "targets")
        )
        limit = (
            None
            if cutoff is None
            else _coerce_nonneg_finite_float(cutoff, "cutoff")
        )
        return self._core.multi_source_distances(src_arr, tgt_arr, limit)


class BatchSummary:
    """Aggregated per-query statistics returned when ``return_solution=False``."""

    __slots__ = (
        "_core",
        "_objectives",
        "_node_counts",
        "_edge_counts",
        "_component_counts",
    )

    def __init__(self, core_summary: _core.BatchSummary) -> None:
        self._core = core_summary
        self._objectives: Optional[np.ndarray] = None
        self._node_counts: Optional[np.ndarray] = None
        self._edge_counts: Optional[np.ndarray] = None
        self._component_counts: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self._core)

    @property
    def objectives(self) -> np.ndarray:
        """Read-only ``float64`` array of per-query objectives."""
        if self._objectives is None:
            self._objectives = self._core.objectives
        return self._objectives

    @property
    def node_counts(self) -> np.ndarray:
        """Read-only ``int64`` array of per-query selected vertex counts."""
        if self._node_counts is None:
            self._node_counts = self._core.node_counts
        return self._node_counts

    @property
    def edge_counts(self) -> np.ndarray:
        """Read-only ``int64`` array of per-query selected edge counts."""
        if self._edge_counts is None:
            self._edge_counts = self._core.edge_counts
        return self._edge_counts

    @property
    def component_counts(self) -> np.ndarray:
        """Read-only ``int64`` array of per-query component counts."""
        if self._component_counts is None:
            self._component_counts = self._core.component_counts
        return self._component_counts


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

    def _is_mapping_batch(self, prizes: Any) -> bool:
        if isinstance(prizes, np.ndarray):
            return False
        if isinstance(prizes, (list, tuple)):
            return len(prizes) == 0 or isinstance(prizes[0], Mapping)
        return False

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
        if self._is_mapping_batch(prizes):
            offsets, nodes, vals = self._graph._resolve_sparse_batch(prizes)
            if return_solution:
                sols = self._core.prize_collecting_trees_sparse(
                    offsets, nodes, vals, req_idx, pruning_mode
                )
                return [Solution(self._graph, s) for s in sols]
            return BatchSummary(
                self._core.summarize_trees_sparse(
                    offsets, nodes, vals, req_idx, pruning_mode
                )
            )
        mat = _coerce_float_2d(prizes, "prizes")
        if return_solution:
            sols = self._core.prize_collecting_trees_dense(mat, req_idx, pruning_mode)
            return [Solution(self._graph, s) for s in sols]
        return BatchSummary(
            self._core.summarize_trees_dense(mat, req_idx, pruning_mode)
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
        off_arr = _coerce_int_1d(offsets, "offsets")
        node_arr = _coerce_int_1d(nodes, "nodes")
        val_arr = _coerce_float_1d(prizes, "prizes")
        if return_solution:
            sols = self._core.prize_collecting_trees_sparse(
                off_arr, node_arr, val_arr, req_idx, pruning_mode
            )
            return [Solution(self._graph, s) for s in sols]
        return BatchSummary(
            self._core.summarize_trees_sparse(
                off_arr, node_arr, val_arr, req_idx, pruning_mode
            )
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
        if self._is_mapping_batch(prizes):
            offsets, nodes, vals = self._graph._resolve_sparse_batch(prizes)
            if return_solution:
                sols = self._core.prize_collecting_forests_sparse(
                    offsets, nodes, vals, k, pruning_mode
                )
                return [Solution(self._graph, s) for s in sols]
            return BatchSummary(
                self._core.summarize_forests_sparse(
                    offsets, nodes, vals, k, pruning_mode
                )
            )
        mat = _coerce_float_2d(prizes, "prizes")
        if return_solution:
            sols = self._core.prize_collecting_forests_dense(mat, k, pruning_mode)
            return [Solution(self._graph, s) for s in sols]
        return BatchSummary(
            self._core.summarize_forests_dense(mat, k, pruning_mode)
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
        off_arr = _coerce_int_1d(offsets, "offsets")
        node_arr = _coerce_int_1d(nodes, "nodes")
        val_arr = _coerce_float_1d(prizes, "prizes")
        if return_solution:
            sols = self._core.prize_collecting_forests_sparse(
                off_arr, node_arr, val_arr, k, pruning_mode
            )
            return [Solution(self._graph, s) for s in sols]
        return BatchSummary(
            self._core.summarize_forests_sparse(
                off_arr, node_arr, val_arr, k, pruning_mode
            )
        )

    def steiner_tree(
        self,
        *,
        terminals: Sequence[Iterable[Any]],
        return_solution: bool = True,
    ) -> Union[list[Solution], BatchSummary]:
        """Solve a batch of mandatory-terminal Steiner tree queries via Mehlhorn's algorithm."""
        offsets, flat_terminals = self._graph._resolve_terminal_batch(terminals)
        if return_solution:
            sols = self._core.steiner_trees(offsets, flat_terminals)
            return [Solution(self._graph, s) for s in sols]
        return BatchSummary(
            self._core.summarize_steiner_trees(offsets, flat_terminals)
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
        if return_solution:
            sols = self._core.steiner_trees(off_arr, term_arr)
            return [Solution(self._graph, s) for s in sols]
        return BatchSummary(self._core.summarize_steiner_trees(off_arr, term_arr))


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
    prize_arr = graph._resolve_prizes(prizes)
    req_idx = graph._resolve_required_node(required_node)
    core_sol = _core.prize_collecting_tree(graph._core, prize_arr, req_idx, pruning_mode)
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
    prize_arr = graph._resolve_prizes(prizes)
    core_sol = _core.prize_collecting_forest(graph._core, prize_arr, k, pruning_mode)
    return Solution(graph, core_sol)


def steiner_tree(
    graph: Graph,
    *,
    terminals: Iterable[Any],
) -> Solution:
    """Compute a Mehlhorn 2-approximate Steiner tree spanning ``terminals``."""
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
    term_arr = graph._resolve_node_sequence(terminals, "terminals")
    core_sol = _core.steiner_tree(graph._core, term_arr)
    return Solution(graph, core_sol)


def multi_source_distances(
    graph: Graph,
    *,
    sources: Iterable[Any],
    targets: Optional[Iterable[Any]] = None,
    cutoff: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute shortest distances and nearest-source (Voronoi) dense indices from ``sources``.

    When ``targets`` is omitted, returns read-only ``(distances, nearest_sources)``
    NumPy arrays of length ``graph.num_nodes``. When ``targets`` is provided,
    terminates early once all targets settle and returns arrays aligned with
    ``targets``. Unreachable vertices have ``distances[i] == inf`` and
    ``nearest_sources[i] == -1``.
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
    src_arr = graph._resolve_node_sequence(sources, "sources")
    tgt_arr = (
        None
        if targets is None
        else graph._resolve_node_sequence(targets, "targets")
    )
    limit = (
        None
        if cutoff is None
        else _coerce_nonneg_finite_float(cutoff, "cutoff")
    )
    return _core.multi_source_distances(graph._core, src_arr, tgt_arr, limit)
