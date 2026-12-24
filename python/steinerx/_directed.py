"""Directed graph, result containers, solvers, and batch routines for SteinerX."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Optional, Tuple, Union

import numpy as np

from steinerx import _core, _networkx, _rustworkx
from steinerx._batch import _is_mapping_batch, _prepare_csr_prize_inputs
from steinerx._graph import Graph
from steinerx._validation import (
    ExtractorMode,
    OrientationMode,
    _coerce_float_2d,
    _coerce_int_1d,
    _coerce_int_2d,
    _coerce_float_1d,
    _coerce_nonneg_int,
    _coerce_optional_batch_edge_costs,
    _coerce_optional_edge_costs_1d,
    _coerce_optional_top_k_roots,
    _extract_selected_edge_costs,
    _validate_batch_return_mode,
    _validate_extractor,
    _validate_orientation,
    _validate_source_edge_ids,
    iter_validated_prize_items,
    prepare_distance_inputs,
    resolve_node_sequence,
    resolve_prizes,
    resolve_required_node,
    resolve_sparse_batch,
    resolve_sparse_prizes,
    resolve_terminal_batch,
)

InfeasibleError = _core.InfeasibleError

_EMPTY_INT64 = np.empty(0, dtype=np.int64)


def _resolve_root_args(
    digraph: DiGraph,
    root: Any,
    candidate_roots: Optional[Iterable[Any]],
) -> Tuple[Optional[int], Optional[np.ndarray]]:
    if root is not None and candidate_roots is not None:
        raise ValueError("root and candidate_roots are mutually exclusive")
    if root is not None:
        return digraph._resolve_required_node(root), None
    if candidate_roots is not None:
        return None, digraph._resolve_node_sequence(candidate_roots, "candidate_roots")
    return None, None


def _resolve_optional_terminals(
    digraph: DiGraph,
    required_terminals: Optional[Iterable[Any]],
) -> np.ndarray:
    if required_terminals is None:
        return _EMPTY_INT64
    return digraph._resolve_node_sequence(required_terminals, "required_terminals")


class DiGraph:
    """Immutable weighted directed multigraph backed by native Rust dual-CSR storage."""

    __slots__ = (
        "_core",
        "_node_labels",
        "_label_to_index",
        "_source_edge_ids",
        "_strict_int_labels",
        "_out_degrees_cache",
        "_in_degrees_cache",
    )

    def __init__(
        self,
        core_graph: _core.DiGraph,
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
        self._out_degrees_cache: Optional[np.ndarray] = None
        self._in_degrees_cache: Optional[np.ndarray] = None

    @classmethod
    def from_arrays(
        cls,
        edges: Any,
        *,
        edge_costs: Any,
        num_nodes: int,
        source_edge_ids: Optional[Iterable[Any]] = None,
    ) -> DiGraph:
        """Build a directed graph from dense integer ``(u, v)`` arc endpoints and float64 costs."""
        n = _coerce_nonneg_int(num_nodes, "num_nodes")
        edges_arr = _coerce_int_2d(edges, "edges")
        costs_arr = _coerce_float_1d(edge_costs, "edge_costs")
        src_ids = _validate_source_edge_ids(source_edge_ids, int(edges_arr.shape[0]))
        core_graph = _core.DiGraph.from_arrays(edges_arr, costs_arr, n)
        return cls(core_graph, source_edge_ids=src_ids)

    @classmethod
    def _from_edges(
        cls,
        edges: Iterable[Tuple[Any, Any, Any]],
        *,
        nodes: Optional[Iterable[Any]] = None,
        source_edge_ids: Optional[Iterable[Any]] = None,
        strict_int_labels: bool = False,
    ) -> DiGraph:
        core_graph, node_labels, label_to_index = _core.DiGraph.from_labeled_edges(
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
    ) -> DiGraph:
        """Build a directed graph from weighted ``(u, v, cost)`` triples (``u -> v``)."""
        return cls._from_edges(
            edges,
            nodes=nodes,
            source_edge_ids=source_edge_ids,
            strict_int_labels=False,
        )

    @classmethod
    def from_undirected(cls, graph: Graph) -> DiGraph:
        """Expand an undirected :class:`Graph` into opposite directed arcs.

        Preserves node labels and maps each expanded arc's ``source_edge_id``
        back to ``graph.source_edge_ids[e]`` when present (otherwise ``e``).
        """
        if not isinstance(graph, Graph):
            raise TypeError(f"graph must be a Graph, got {type(graph).__name__}")
        core_dg, raw_src = _core.DiGraph.from_undirected(graph._core)
        base_src = graph.source_edge_ids
        if base_src is not None:
            src_ids = tuple(base_src[int(e)] for e in raw_src)
        else:
            src_ids = tuple(int(e) for e in raw_src)
        return cls(
            core_dg,
            node_labels=graph._node_labels,
            label_to_index=graph._label_to_index,
            source_edge_ids=src_ids,
            strict_int_labels=graph._strict_int_labels,
        )

    @classmethod
    def from_networkx(
        cls,
        graph: Any,
        *,
        weight: Optional[str] = "weight",
        default_cost: Optional[float] = 1.0,
    ) -> DiGraph:
        """Build a directed graph from a NetworkX ``DiGraph`` or ``MultiDiGraph``."""
        return _networkx.from_networkx_directed(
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
    ) -> DiGraph:
        """Build an immutable directed graph snapshot from a rustworkx ``PyDiGraph``."""
        return _rustworkx.from_rustworkx_directed(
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

    def out_degree(self, node: Any) -> int:
        """Return the non-self-loop out-degree of ``node``."""
        if node is None:
            raise KeyError(None)
        idx = self._resolve_required_node(node)
        assert idx is not None
        return self._core.out_degree(idx)

    def in_degree(self, node: Any) -> int:
        """Return the non-self-loop in-degree of ``node``."""
        if node is None:
            raise KeyError(None)
        idx = self._resolve_required_node(node)
        assert idx is not None
        return self._core.in_degree(idx)

    @property
    def out_degrees(self) -> np.ndarray:
        """Read-only ``int64`` array of non-self-loop out-degrees aligned with dense vertex IDs."""
        if self._out_degrees_cache is None:
            self._out_degrees_cache = self._core.out_degrees
        return self._out_degrees_cache

    @property
    def in_degrees(self) -> np.ndarray:
        """Read-only ``int64`` array of non-self-loop in-degrees aligned with dense vertex IDs."""
        if self._in_degrees_cache is None:
            self._in_degrees_cache = self._core.in_degrees
        return self._in_degrees_cache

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


class Arborescence:
    """Validated directed tree (arborescence) selection in a :class:`DiGraph`."""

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
        graph: DiGraph,
        core_arb: _core.Arborescence,
        *,
        _selected_edge_costs: Optional[Tuple[float, ...]] = None,
    ) -> None:
        self._graph = graph
        self._core = core_arb
        self._selected_edge_costs = _selected_edge_costs
        self._node_indices_cache: Optional[np.ndarray] = None
        self._edge_indices_cache: Optional[np.ndarray] = None
        self._nodes_cache: Optional[Tuple[Any, ...]] = None
        self._edges_cache: Optional[Tuple[Tuple[Any, Any, float], ...]] = None

    @classmethod
    def from_indices(
        cls,
        graph: DiGraph,
        *,
        root: int,
        node_indices: Any,
        edge_indices: Any,
        orientation: OrientationMode = "out",
    ) -> Arborescence:
        """Create a validated arborescence selection from dense vertex and arc indices."""
        if not isinstance(graph, DiGraph):
            raise TypeError(f"graph must be a DiGraph, got {type(graph).__name__}")
        root_idx = _coerce_nonneg_int(root, "root")
        orient = _validate_orientation(orientation)
        nodes_arr = _coerce_int_1d(node_indices, "node_indices")
        edges_arr = _coerce_int_1d(edge_indices, "edge_indices")
        core_arb = _core.Arborescence.from_indices(
            graph._core, root_idx, orient, nodes_arr, edges_arr
        )
        return cls(graph, core_arb)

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
    def node_indices(self) -> np.ndarray:
        """Read-only ``int64`` NumPy array of selected dense vertex IDs."""
        if self._node_indices_cache is None:
            self._node_indices_cache = self._core.node_indices
        return self._node_indices_cache

    @property
    def edge_indices(self) -> np.ndarray:
        """Read-only ``int64`` NumPy array of selected dense arc IDs."""
        if self._edge_indices_cache is None:
            self._edge_indices_cache = self._core.edge_indices
        return self._edge_indices_cache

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
        """Lazily materialized tuple of selected directed ``(u, v, cost)`` triples."""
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
        """Convert this arborescence to a NetworkX ``DiGraph`` (or subgraph of ``graph``)."""
        return _networkx.to_networkx_directed(self, graph, weight=weight)

    def to_rustworkx(
        self,
        graph: Any = None,
        *,
        return_node_map: bool = False,
    ) -> Any:
        """Convert this arborescence to a rustworkx ``PyDiGraph``."""
        return _rustworkx.to_rustworkx_directed(
            self,
            graph,
            return_node_map=return_node_map,
        )


class DirectedSolution:
    """Result returned by directed Steiner arborescence solvers."""

    __slots__ = ("_graph", "_core", "_selected_edge_costs", "_arborescence")

    def __init__(
        self,
        graph: DiGraph,
        core_solution: _core.DirectedSolution,
        *,
        _selected_edge_costs: Optional[Tuple[float, ...]] = None,
    ) -> None:
        self._graph = graph
        self._core = core_solution
        self._selected_edge_costs = _selected_edge_costs
        self._arborescence: Optional[Arborescence] = None

    @property
    def objective(self) -> float:
        return self._core.objective

    @property
    def dual_bound(self) -> Optional[float]:
        """Certified lower bound for fixed-root, exact ``|T| <= 2``, or exhaustive unrooted solves, else ``None``."""
        return self._core.dual_bound

    @property
    def arborescence(self) -> Arborescence:
        if self._arborescence is None:
            self._arborescence = Arborescence(
                self._graph,
                self._core.arborescence,
                _selected_edge_costs=self._selected_edge_costs,
            )
        return self._arborescence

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
    def node_indices(self) -> np.ndarray:
        return self.arborescence.node_indices

    @property
    def edge_indices(self) -> np.ndarray:
        return self.arborescence.edge_indices

    @property
    def nodes(self) -> Tuple[Any, ...]:
        return self.arborescence.nodes

    @property
    def edges(self) -> Tuple[Tuple[Any, Any, float], ...]:
        return self.arborescence.edges

    def to_networkx(
        self,
        graph: Any = None,
        *,
        weight: Optional[str] = "weight",
    ) -> Any:
        """Convert this solution to a NetworkX ``DiGraph`` (or subgraph of ``graph``)."""
        return self.arborescence.to_networkx(graph, weight=weight)

    def to_rustworkx(
        self,
        graph: Any = None,
        *,
        return_node_map: bool = False,
    ) -> Any:
        """Convert this solution to a rustworkx ``PyDiGraph``."""
        return self.arborescence.to_rustworkx(
            graph,
            return_node_map=return_node_map,
        )


class DirectedBatchSummary:
    """Compact per-query statistics returned by :class:`DiBatchSolver` when ``return_solution=False``."""

    __slots__ = (
        "_graph",
        "_core",
        "_objectives",
        "_dual_bounds",
        "_root_indices",
        "_roots",
        "_node_counts",
        "_edge_counts",
    )

    def __init__(
        self, graph: DiGraph, core_summary: _core.DirectedBatchSummary
    ) -> None:
        self._graph = graph
        self._core = core_summary
        self._objectives: Optional[np.ndarray] = None
        self._dual_bounds: Optional[Tuple[Optional[float], ...]] = None
        self._root_indices: Optional[np.ndarray] = None
        self._roots: Optional[Tuple[Any, ...]] = None
        self._node_counts: Optional[np.ndarray] = None
        self._edge_counts: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self._core)

    @property
    def objectives(self) -> np.ndarray:
        if self._objectives is None:
            self._objectives = self._core.objectives
        return self._objectives

    @property
    def dual_bounds(self) -> Tuple[Optional[float], ...]:
        if self._dual_bounds is None:
            self._dual_bounds = tuple(self._core.dual_bounds)
        return self._dual_bounds

    @property
    def root_indices(self) -> np.ndarray:
        if self._root_indices is None:
            self._root_indices = self._core.roots
        return self._root_indices

    @property
    def roots(self) -> Tuple[Any, ...]:
        if self._roots is None:
            graph = self._graph
            self._roots = tuple(graph._node_label(int(i)) for i in self.root_indices)
        return self._roots

    @property
    def node_counts(self) -> np.ndarray:
        if self._node_counts is None:
            self._node_counts = self._core.node_counts
        return self._node_counts

    @property
    def edge_counts(self) -> np.ndarray:
        if self._edge_counts is None:
            self._edge_counts = self._core.edge_counts
        return self._edge_counts


class DirectedBatchMasks:
    """Dense binary indicator masks returned when ``return_masks=True``."""

    __slots__ = (
        "_graph",
        "_core",
        "_node_mask",
        "_edge_mask",
        "_objectives",
        "_dual_bounds",
        "_root_indices",
        "_roots",
    )

    def __init__(
        self, graph: DiGraph, core_masks: _core.DirectedBatchMasks
    ) -> None:
        self._graph = graph
        self._core = core_masks
        self._node_mask: Optional[np.ndarray] = None
        self._edge_mask: Optional[np.ndarray] = None
        self._objectives: Optional[np.ndarray] = None
        self._dual_bounds: Optional[Tuple[Optional[float], ...]] = None
        self._root_indices: Optional[np.ndarray] = None
        self._roots: Optional[Tuple[Any, ...]] = None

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
    def dual_bounds(self) -> Tuple[Optional[float], ...]:
        if self._dual_bounds is None:
            self._dual_bounds = tuple(self._core.dual_bounds)
        return self._dual_bounds

    @property
    def root_indices(self) -> np.ndarray:
        if self._root_indices is None:
            self._root_indices = self._core.roots
        return self._root_indices

    @property
    def roots(self) -> Tuple[Any, ...]:
        if self._roots is None:
            graph = self._graph
            self._roots = tuple(graph._node_label(int(i)) for i in self.root_indices)
        return self._roots


class DirectedBatchCounts:
    """Streaming per-vertex and per-arc selection counts returned when ``return_counts=True``."""

    __slots__ = (
        "_graph",
        "_core",
        "_node_counts",
        "_edge_counts",
        "_objectives",
        "_dual_bounds",
        "_root_indices",
        "_roots",
    )

    def __init__(
        self, graph: DiGraph, core_counts: _core.DirectedBatchCounts
    ) -> None:
        self._graph = graph
        self._core = core_counts
        self._node_counts: Optional[np.ndarray] = None
        self._edge_counts: Optional[np.ndarray] = None
        self._objectives: Optional[np.ndarray] = None
        self._dual_bounds: Optional[Tuple[Optional[float], ...]] = None
        self._root_indices: Optional[np.ndarray] = None
        self._roots: Optional[Tuple[Any, ...]] = None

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
        """Read-only ``uint32`` array of shape ``(num_edges,)`` counting selections per arc."""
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
    def dual_bounds(self) -> Tuple[Optional[float], ...]:
        if self._dual_bounds is None:
            self._dual_bounds = tuple(self._core.dual_bounds)
        return self._dual_bounds

    @property
    def root_indices(self) -> np.ndarray:
        if self._root_indices is None:
            self._root_indices = self._core.roots
        return self._root_indices

    @property
    def roots(self) -> Tuple[Any, ...]:
        if self._roots is None:
            graph = self._graph
            self._roots = tuple(graph._node_label(int(i)) for i in self.root_indices)
        return self._roots


class DiSolver:
    """Reusable directed solver workspace bound to an immutable :class:`DiGraph`."""

    __slots__ = ("_graph", "_core")

    def __init__(
        self,
        graph: DiGraph,
        *,
        extractor: ExtractorMode = "reverse_sph",
        top_k_roots: Optional[int] = 64,
    ) -> None:
        if not isinstance(graph, DiGraph):
            raise TypeError(f"graph must be a DiGraph, got {type(graph).__name__}")
        ext = _validate_extractor(extractor)
        top_k = _coerce_optional_top_k_roots(top_k_roots)
        self._graph = graph
        self._core = _core.DiSolver(graph._core, ext, top_k)

    @property
    def graph(self) -> DiGraph:
        return self._graph

    def prize_collecting_arborescence(
        self,
        *,
        prizes: Union[Mapping[Any, Any], Any, None] = None,
        required_terminals: Optional[Iterable[Any]] = None,
        root: Any = None,
        candidate_roots: Optional[Iterable[Any]] = None,
        orientation: OrientationMode = "out",
        edge_costs: Any = None,
    ) -> DirectedSolution:
        """Solve a directed prize-collecting Steiner arborescence query reusing this workspace."""
        orient = _validate_orientation(orientation)
        root_idx, cand_arr = _resolve_root_args(self._graph, root, candidate_roots)
        req_arr = _resolve_optional_terminals(self._graph, required_terminals)
        cost_arr = _coerce_optional_edge_costs_1d(edge_costs)
        if prizes is None:
            core_sol = self._core.prize_collecting_arborescence_sparse(
                [], req_arr, root_idx, cand_arr, orient, cost_arr
            )
        elif isinstance(prizes, Mapping):
            sparse = self._graph._resolve_sparse_prizes(prizes)
            core_sol = self._core.prize_collecting_arborescence_sparse(
                sparse, req_arr, root_idx, cand_arr, orient, cost_arr
            )
        else:
            prize_arr = self._graph._resolve_prizes(prizes)
            core_sol = self._core.prize_collecting_arborescence(
                prize_arr, req_arr, root_idx, cand_arr, orient, cost_arr
            )
        return DirectedSolution(
            self._graph,
            core_sol,
            _selected_edge_costs=_extract_selected_edge_costs(
                cost_arr, core_sol.edge_indices
            ),
        )

    def steiner_arborescence(
        self,
        *,
        terminals: Iterable[Any],
        root: Any = None,
        candidate_roots: Optional[Iterable[Any]] = None,
        orientation: OrientationMode = "out",
        edge_costs: Any = None,
    ) -> DirectedSolution:
        """Solve a mandatory-terminal directed Steiner arborescence query."""
        orient = _validate_orientation(orientation)
        root_idx, cand_arr = _resolve_root_args(self._graph, root, candidate_roots)
        term_arr = self._graph._resolve_node_sequence(terminals, "terminals")
        cost_arr = _coerce_optional_edge_costs_1d(edge_costs)
        core_sol = self._core.steiner_arborescence(
            term_arr, root_idx, cand_arr, orient, cost_arr
        )
        return DirectedSolution(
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
        orientation: OrientationMode = "out",
        edge_costs: Any = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute directed multi-source shortest distances reusing this workspace."""
        orient = _validate_orientation(orientation)
        src_arr, tgt_arr, limit = prepare_distance_inputs(
            self._graph, sources=sources, targets=targets, cutoff=cutoff
        )
        cost_arr = _coerce_optional_edge_costs_1d(edge_costs)
        return self._core.multi_source_distances(
            src_arr, tgt_arr, limit, orient, cost_arr
        )


class DiBatchSolver:
    """Reusable multi-worker parallel batch solver bound to an immutable :class:`DiGraph`."""

    __slots__ = ("_graph", "_core")

    def __init__(
        self,
        graph: DiGraph,
        workers: int = 1,
        *,
        extractor: ExtractorMode = "reverse_sph",
        top_k_roots: Optional[int] = 64,
    ) -> None:
        if not isinstance(graph, DiGraph):
            raise TypeError(f"graph must be a DiGraph, got {type(graph).__name__}")
        w = _coerce_nonneg_int(workers, "workers")
        ext = _validate_extractor(extractor)
        top_k = _coerce_optional_top_k_roots(top_k_roots)
        self._graph = graph
        self._core = _core.DiBatchSolver(graph._core, w, ext, top_k)

    @property
    def graph(self) -> DiGraph:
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
    ) -> Union[
        list[DirectedSolution],
        DirectedBatchSummary,
        DirectedBatchMasks,
        DirectedBatchCounts,
    ]:
        if return_counts:
            return DirectedBatchCounts(self._graph, raw)
        if return_masks:
            return DirectedBatchMasks(self._graph, raw)
        if return_solution:
            if cost_arr is None:
                return [DirectedSolution(self._graph, s) for s in raw]
            return [
                DirectedSolution(
                    self._graph,
                    s,
                    _selected_edge_costs=_extract_selected_edge_costs(
                        cost_arr, s.edge_indices, query_index=q
                    ),
                )
                for q, s in enumerate(raw)
            ]
        return DirectedBatchSummary(self._graph, raw)

    def prize_collecting_arborescence(
        self,
        *,
        prizes: Union[Sequence[Mapping[Any, Any]], Any],
        required_terminals: Optional[Iterable[Any]] = None,
        root: Any = None,
        candidate_roots: Optional[Iterable[Any]] = None,
        orientation: OrientationMode = "out",
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[
        list[DirectedSolution],
        DirectedBatchSummary,
        DirectedBatchMasks,
        DirectedBatchCounts,
    ]:
        """Solve a batch of directed prize-collecting arborescence queries.

        ``prizes`` may be a sequence of per-query ``dict`` prize mappings or a
        2D array of shape ``(num_queries, num_nodes)``. ``edge_costs`` may be
        ``None`` (graph defaults), a 1D array of shape ``(num_edges,)`` shared
        across all queries, or a 2D array of shape ``(num_queries, num_edges)``.
        Set ``return_counts=True`` to stream per-vertex and per-arc selection
        counts into :class:`DirectedBatchCounts` without materializing per-query
        masks, ``return_masks=True`` to return dense binary
        :class:`DirectedBatchMasks` arrays, or ``return_solution=False`` to
        return compact :class:`DirectedBatchSummary` arrays. These alternative
        return modes are mutually exclusive.
        """
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        orient = _validate_orientation(orientation)
        root_idx, cand_arr = _resolve_root_args(self._graph, root, candidate_roots)
        req_arr = _resolve_optional_terminals(self._graph, required_terminals)
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        if _is_mapping_batch(prizes):
            offsets, nodes, vals = self._graph._resolve_sparse_batch(prizes)
            if return_counts:
                fn = self._core.counts_arborescences_sparse
            elif return_masks:
                fn = self._core.masks_arborescences_sparse
            elif return_solution:
                fn = self._core.prize_collecting_arborescences_sparse
            else:
                fn = self._core.summarize_arborescences_sparse
            return self._wrap_batch_result(
                fn(
                    offsets,
                    nodes,
                    vals,
                    req_arr,
                    root_idx,
                    cand_arr,
                    orient,
                    cost_arr,
                ),
                cost_arr=cost_arr,
                return_solution=return_solution,
                return_masks=return_masks,
                return_counts=return_counts,
            )
        mat = _coerce_float_2d(prizes, "prizes")
        if return_counts:
            fn = self._core.counts_arborescences_dense
        elif return_masks:
            fn = self._core.masks_arborescences_dense
        elif return_solution:
            fn = self._core.prize_collecting_arborescences_dense
        else:
            fn = self._core.summarize_arborescences_dense
        return self._wrap_batch_result(
            fn(mat, req_arr, root_idx, cand_arr, orient, cost_arr),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def prize_collecting_arborescence_sparse(
        self,
        *,
        offsets: Any,
        nodes: Any,
        prizes: Any,
        required_terminals: Optional[Iterable[Any]] = None,
        root: Any = None,
        candidate_roots: Optional[Iterable[Any]] = None,
        orientation: OrientationMode = "out",
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[
        list[DirectedSolution],
        DirectedBatchSummary,
        DirectedBatchMasks,
        DirectedBatchCounts,
    ]:
        """Solve a CSR-encoded sparse prize batch ``(offsets, nodes, prizes)``."""
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        orient = _validate_orientation(orientation)
        root_idx, cand_arr = _resolve_root_args(self._graph, root, candidate_roots)
        req_arr = _resolve_optional_terminals(self._graph, required_terminals)
        off_arr, node_arr, val_arr = _prepare_csr_prize_inputs(offsets, nodes, prizes)
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        if return_counts:
            fn = self._core.counts_arborescences_sparse
        elif return_masks:
            fn = self._core.masks_arborescences_sparse
        elif return_solution:
            fn = self._core.prize_collecting_arborescences_sparse
        else:
            fn = self._core.summarize_arborescences_sparse
        return self._wrap_batch_result(
            fn(
                off_arr,
                node_arr,
                val_arr,
                req_arr,
                root_idx,
                cand_arr,
                orient,
                cost_arr,
            ),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def steiner_arborescence(
        self,
        *,
        terminals: Sequence[Iterable[Any]],
        root: Any = None,
        candidate_roots: Optional[Iterable[Any]] = None,
        orientation: OrientationMode = "out",
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[
        list[DirectedSolution],
        DirectedBatchSummary,
        DirectedBatchMasks,
        DirectedBatchCounts,
    ]:
        """Solve a batch of mandatory-terminal directed Steiner arborescence queries."""
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        orient = _validate_orientation(orientation)
        root_idx, cand_arr = _resolve_root_args(self._graph, root, candidate_roots)
        if not isinstance(terminals, Sequence) or isinstance(
            terminals, (str, bytes, bytearray, memoryview)
        ):
            raise TypeError(
                "terminals must be a sequence of per-query terminal iterables"
            )
        offsets, terms = self._graph._resolve_terminal_batch(terminals)
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        if return_counts:
            fn = self._core.counts_steiner_arborescences
        elif return_masks:
            fn = self._core.masks_steiner_arborescences
        elif return_solution:
            fn = self._core.steiner_arborescences
        else:
            fn = self._core.summarize_steiner_arborescences
        return self._wrap_batch_result(
            fn(offsets, terms, root_idx, cand_arr, orient, cost_arr),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )

    def steiner_arborescence_sparse(
        self,
        *,
        offsets: Any,
        terminals: Any,
        root: Any = None,
        candidate_roots: Optional[Iterable[Any]] = None,
        orientation: OrientationMode = "out",
        edge_costs: Any = None,
        return_solution: bool = True,
        return_masks: bool = False,
        return_counts: bool = False,
    ) -> Union[
        list[DirectedSolution],
        DirectedBatchSummary,
        DirectedBatchMasks,
        DirectedBatchCounts,
    ]:
        """Solve a CSR-encoded batch ``(offsets, terminals)`` of directed Steiner arborescence queries."""
        _validate_batch_return_mode(
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )
        orient = _validate_orientation(orientation)
        root_idx, cand_arr = _resolve_root_args(self._graph, root, candidate_roots)
        off_arr = _coerce_int_1d(offsets, "offsets")
        term_arr = _coerce_int_1d(terminals, "terminals")
        cost_arr = _coerce_optional_batch_edge_costs(edge_costs)
        if return_counts:
            fn = self._core.counts_steiner_arborescences
        elif return_masks:
            fn = self._core.masks_steiner_arborescences
        elif return_solution:
            fn = self._core.steiner_arborescences
        else:
            fn = self._core.summarize_steiner_arborescences
        return self._wrap_batch_result(
            fn(off_arr, term_arr, root_idx, cand_arr, orient, cost_arr),
            cost_arr=cost_arr,
            return_solution=return_solution,
            return_masks=return_masks,
            return_counts=return_counts,
        )


def prize_collecting_arborescence(
    digraph: DiGraph,
    *,
    prizes: Union[Mapping[Any, Any], Any, None] = None,
    required_terminals: Optional[Iterable[Any]] = None,
    root: Any = None,
    candidate_roots: Optional[Iterable[Any]] = None,
    orientation: OrientationMode = "out",
    extractor: ExtractorMode = "reverse_sph",
    top_k_roots: Optional[int] = 64,
) -> DirectedSolution:
    """Solve a directed prize-collecting Steiner arborescence problem."""
    if not isinstance(digraph, DiGraph):
        raise TypeError(f"digraph must be a DiGraph, got {type(digraph).__name__}")
    orient = _validate_orientation(orientation)
    ext = _validate_extractor(extractor)
    top_k = _coerce_optional_top_k_roots(top_k_roots)
    root_idx, cand_arr = _resolve_root_args(digraph, root, candidate_roots)
    req_arr = _resolve_optional_terminals(digraph, required_terminals)
    if prizes is None:
        core_sol = _core.prize_collecting_arborescence_sparse(
            digraph._core, [], req_arr, root_idx, cand_arr, orient, ext, top_k
        )
    elif isinstance(prizes, Mapping):
        sparse = digraph._resolve_sparse_prizes(prizes)
        core_sol = _core.prize_collecting_arborescence_sparse(
            digraph._core, sparse, req_arr, root_idx, cand_arr, orient, ext, top_k
        )
    else:
        prize_arr = digraph._resolve_prizes(prizes)
        core_sol = _core.prize_collecting_arborescence(
            digraph._core, prize_arr, req_arr, root_idx, cand_arr, orient, ext, top_k
        )
    return DirectedSolution(digraph, core_sol)


def steiner_arborescence(
    digraph: DiGraph,
    *,
    terminals: Iterable[Any],
    root: Any = None,
    candidate_roots: Optional[Iterable[Any]] = None,
    orientation: OrientationMode = "out",
    extractor: ExtractorMode = "reverse_sph",
    top_k_roots: Optional[int] = 64,
) -> DirectedSolution:
    """Solve a mandatory-terminal directed Steiner arborescence problem."""
    if not isinstance(digraph, DiGraph):
        raise TypeError(f"digraph must be a DiGraph, got {type(digraph).__name__}")
    orient = _validate_orientation(orientation)
    ext = _validate_extractor(extractor)
    top_k = _coerce_optional_top_k_roots(top_k_roots)
    root_idx, cand_arr = _resolve_root_args(digraph, root, candidate_roots)
    term_arr = digraph._resolve_node_sequence(terminals, "terminals")
    core_sol = _core.steiner_arborescence(
        digraph._core, term_arr, root_idx, cand_arr, orient, ext, top_k
    )
    return DirectedSolution(digraph, core_sol)
