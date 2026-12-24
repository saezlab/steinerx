"""Result container classes (Forest, Solution, BatchSummary) for SteinerX."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from steinerx import _core, _networkx, _rustworkx
from steinerx._graph import Graph
from steinerx._validation import _coerce_int_1d


class Forest:
    """Validated acyclic selection of vertices and edges in a :class:`Graph`."""

    __slots__ = (
        "_graph",
        "_core",
        "_selected_edge_costs",
        "_node_indices_cache",
        "_edge_indices_cache",
        "_nodes_cache",
        "_edges_cache",
    )

    def __init__(
        self,
        graph: Graph,
        core_forest: _core.Forest,
        *,
        _selected_edge_costs: Optional[Tuple[float, ...]] = None,
    ) -> None:
        self._graph = graph
        self._core = core_forest
        self._selected_edge_costs = _selected_edge_costs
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
            selected_costs = self._selected_edge_costs
            items: list[Tuple[Any, Any, float]] = []
            if selected_costs is None:
                for raw_idx in self.edge_indices:
                    u, v, cost = core_graph.edge_triple(int(raw_idx))
                    items.append((graph._node_label(u), graph._node_label(v), cost))
            else:
                for raw_idx, cost in zip(self.edge_indices, selected_costs):
                    u, v, _ = core_graph.edge_triple(int(raw_idx))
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
        return _networkx.to_networkx(self, graph, weight=weight)

    def to_rustworkx(
        self,
        graph: Any = None,
        *,
        return_node_map: bool = False,
    ) -> Any:
        """Convert this forest to a rustworkx ``PyGraph``.

        When ``graph`` is omitted, builds a fresh ``rx.PyGraph`` whose node
        payloads are :attr:`nodes` (original SteinerX node labels) and whose
        edge payloads are numeric edge costs.

        When ``graph`` is provided, builds a new ``rx.PyGraph`` preserving
        ``graph.multigraph``, ``graph.attrs``, isolated selected nodes, and
        the original node and edge payloads from ``graph``. Exported node
        payloads, edge payloads, and ``attrs`` are shared references (not deep
        copies), matching ``rustworkx`` subgraph semantics. Payload recovery
        assumes ``graph`` has not been mutated since :meth:`Graph.from_rustworkx`;
        selected edge endpoints are validated against ``graph`` when recovering
        by ``source_edge_ids``.

        The returned ``PyGraph`` has dense node indices ``0..k-1`` aligned
        positionally with :attr:`nodes`. Set ``return_node_map=True`` to return
        ``(pygraph, node_map)`` where ``node_map`` maps each new index in the
        returned ``PyGraph`` to its original source node label/index
        (``{new_index: source_node}``, matching ``rustworkx``'s
        ``subgraph_with_nodemap()`` convention).
        """
        return _rustworkx.to_rustworkx(
            self,
            graph,
            return_node_map=return_node_map,
        )


class Solution:
    """Result returned by high-level prize-collecting Steiner solvers."""

    __slots__ = ("_graph", "_core", "_selected_edge_costs", "_forest")

    def __init__(
        self,
        graph: Graph,
        core_solution: _core.Solution,
        *,
        _selected_edge_costs: Optional[Tuple[float, ...]] = None,
    ) -> None:
        self._graph = graph
        self._core = core_solution
        self._selected_edge_costs = _selected_edge_costs
        self._forest: Optional[Forest] = None

    @property
    def objective(self) -> float:
        return self._core.objective

    @property
    def forest(self) -> Forest:
        if self._forest is None:
            self._forest = Forest(
                self._graph,
                self._core.forest,
                _selected_edge_costs=self._selected_edge_costs,
            )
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

    def to_rustworkx(
        self,
        graph: Any = None,
        *,
        return_node_map: bool = False,
    ) -> Any:
        """Convert this solution to a rustworkx ``PyGraph`` (or subgraph of ``graph``)."""
        return self.forest.to_rustworkx(graph, return_node_map=return_node_map)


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


class BatchMasks:
    """Dense binary indicator masks returned when ``return_masks=True``."""

    __slots__ = (
        "_core",
        "_node_mask",
        "_edge_mask",
        "_objectives",
        "_component_counts",
    )

    def __init__(self, core_masks: _core.BatchMasks) -> None:
        self._core = core_masks
        self._node_mask: Optional[np.ndarray] = None
        self._edge_mask: Optional[np.ndarray] = None
        self._objectives: Optional[np.ndarray] = None
        self._component_counts: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self._core)

    @property
    def node_mask(self) -> np.ndarray:
        """Read-only ``uint8`` array of shape ``(num_queries, num_nodes)``."""
        if self._node_mask is None:
            self._node_mask = self._core.node_mask
        return self._node_mask

    @property
    def edge_mask(self) -> np.ndarray:
        """Read-only ``uint8`` array of shape ``(num_queries, num_edges)``."""
        if self._edge_mask is None:
            self._edge_mask = self._core.edge_mask
        return self._edge_mask

    @property
    def objectives(self) -> np.ndarray:
        """Read-only ``float64`` array of per-query objectives."""
        if self._objectives is None:
            self._objectives = self._core.objectives
        return self._objectives

    @property
    def component_counts(self) -> np.ndarray:
        """Read-only ``int64`` array of per-query component counts."""
        if self._component_counts is None:
            self._component_counts = self._core.component_counts
        return self._component_counts


class BatchCounts:
    """Streaming per-vertex and per-edge selection counts returned when ``return_counts=True``."""

    __slots__ = (
        "_core",
        "_node_counts",
        "_edge_counts",
        "_objectives",
        "_component_counts",
    )

    def __init__(self, core_counts: _core.BatchCounts) -> None:
        self._core = core_counts
        self._node_counts: Optional[np.ndarray] = None
        self._edge_counts: Optional[np.ndarray] = None
        self._objectives: Optional[np.ndarray] = None
        self._component_counts: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self._core)

    @property
    def node_counts(self) -> np.ndarray:
        """Read-only ``uint32`` array of shape ``(num_nodes,)`` counting selections per vertex."""
        if self._node_counts is None:
            self._node_counts = self._core.node_counts
        return self._node_counts

    @property
    def edge_counts(self) -> np.ndarray:
        """Read-only ``uint32`` array of shape ``(num_edges,)`` counting selections per edge."""
        if self._edge_counts is None:
            self._edge_counts = self._core.edge_counts
        return self._edge_counts

    @property
    def objectives(self) -> np.ndarray:
        """Read-only ``float64`` array of per-query objectives."""
        if self._objectives is None:
            self._objectives = self._core.objectives
        return self._objectives

    @property
    def component_counts(self) -> np.ndarray:
        """Read-only ``int64`` array of per-query component counts."""
        if self._component_counts is None:
            self._component_counts = self._core.component_counts
        return self._component_counts
