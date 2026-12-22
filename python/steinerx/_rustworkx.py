"""Optional rustworkx conversion helpers for SteinerX."""

from __future__ import annotations

import numbers
from collections.abc import Callable
from typing import Any, Optional, Tuple

import numpy as np

from steinerx._validation import coerce_nonneg_finite_float

_MISSING = object()


def _import_rustworkx() -> Any:
    try:
        import rustworkx as rx
    except ImportError as exc:
        raise ImportError(
            "rustworkx is required for rustworkx conversion; install it with `pip install rustworkx`"
        ) from exc
    return rx


def _validate_undirected_pygraph(rx: Any, graph: Any) -> None:
    if isinstance(graph, rx.PyDiGraph):
        raise TypeError(
            "directed rustworkx graphs (PyDiGraph) are not supported; "
            "pass an undirected PyGraph (e.g. graph.to_undirected())"
        )
    if not isinstance(graph, rx.PyGraph):
        raise TypeError(
            f"graph must be a rustworkx PyGraph, got {type(graph).__name__}"
        )


def _extract_edge_cost(
    edge_idx: int,
    payload: Any,
    weight_fn: Optional[Callable[[Any], Any]],
    fallback_cost: Optional[float],
) -> float:
    if weight_fn is not None:
        raw_cost = weight_fn(payload)
        return coerce_nonneg_finite_float(raw_cost, f"weight_fn(edge {edge_idx})")
    if payload is None:
        if fallback_cost is None:
            raise ValueError(
                f"edge {edge_idx} has payload None and default_cost is None"
            )
        return fallback_cost
    if isinstance(payload, bool) or not isinstance(payload, numbers.Real):
        raise TypeError(
            f"edge {edge_idx} payload must be a real number or None when weight_fn is None, "
            f"got {type(payload).__name__}; pass weight_fn to extract numeric edge costs"
        )
    return coerce_nonneg_finite_float(payload, f"edge {edge_idx} weight")


def from_rustworkx(
    graph_cls: Any,
    graph: Any,
    *,
    weight_fn: Optional[Callable[[Any], Any]] = None,
    default_cost: Optional[float] = 1.0,
) -> Any:
    """Build an immutable SteinerX ``Graph`` snapshot from a rustworkx ``PyGraph``."""
    rx = _import_rustworkx()
    _validate_undirected_pygraph(rx, graph)

    if weight_fn is not None and not callable(weight_fn):
        raise TypeError(
            f"weight_fn must be callable or None, got {type(weight_fn).__name__}"
        )
    fallback_cost = (
        None
        if default_cost is None
        else coerce_nonneg_finite_float(default_cost, "default_cost")
    )

    rx_node_indices = list(graph.node_indices())
    num_nodes = len(rx_node_indices)
    is_dense = all(idx == i for i, idx in enumerate(rx_node_indices))

    edge_map = graph.edge_index_map()
    if is_dense:
        num_edges = len(edge_map)
        edges_arr = np.empty((num_edges, 2), dtype=np.int64)
        costs_arr = np.empty(num_edges, dtype=np.float64)
        source_ids: list[int] = []
        for pos, (rx_edge_idx, (u, v, payload)) in enumerate(edge_map.items()):
            edges_arr[pos, 0] = u
            edges_arr[pos, 1] = v
            costs_arr[pos] = _extract_edge_cost(
                rx_edge_idx, payload, weight_fn, fallback_cost
            )
            source_ids.append(rx_edge_idx)
        return graph_cls.from_arrays(
            edges_arr,
            edge_costs=costs_arr,
            num_nodes=num_nodes,
            source_edge_ids=source_ids,
        )

    edge_triples: list[Tuple[int, int, float]] = []
    source_ids = []
    for rx_edge_idx, (u, v, payload) in edge_map.items():
        cost = _extract_edge_cost(rx_edge_idx, payload, weight_fn, fallback_cost)
        edge_triples.append((u, v, cost))
        source_ids.append(rx_edge_idx)

    return graph_cls._from_edges(
        edge_triples,
        nodes=rx_node_indices,
        source_edge_ids=source_ids,
        strict_int_labels=True,
    )


def to_rustworkx(
    forest: Any,
    graph: Any = None,
    *,
    return_node_map: bool = False,
) -> Any:
    """Convert a SteinerX ``Forest`` to a rustworkx ``PyGraph``."""
    rx = _import_rustworkx()
    sx_graph = forest.graph
    core_graph = sx_graph._core

    if graph is None:
        out = rx.PyGraph()
        dense_to_new: dict[int, int] = {}
        node_map: Optional[dict[int, Any]] = {} if return_node_map else None
        for raw_idx in forest.node_indices:
            d_idx = int(raw_idx)
            label = sx_graph._node_label(d_idx)
            new_idx = out.add_node(label)
            dense_to_new[d_idx] = new_idx
            if node_map is not None:
                node_map[new_idx] = label

        selected_costs = forest._selected_edge_costs
        if selected_costs is None:
            for raw_edge_idx in forest.edge_indices:
                u_idx, v_idx, cost = core_graph.edge_triple(int(raw_edge_idx))
                out.add_edge(dense_to_new[u_idx], dense_to_new[v_idx], cost)
        else:
            for raw_edge_idx, cost in zip(forest.edge_indices, selected_costs):
                u_idx, v_idx, _ = core_graph.edge_triple(int(raw_edge_idx))
                out.add_edge(dense_to_new[u_idx], dense_to_new[v_idx], cost)

        return (out, node_map) if node_map is not None else out

    _validate_undirected_pygraph(rx, graph)

    out = rx.PyGraph(multigraph=graph.multigraph, attrs=graph.attrs)
    dense_to_new = {}
    node_map = {} if return_node_map else None
    for raw_idx in forest.node_indices:
        d_idx = int(raw_idx)
        orig_node = sx_graph._node_label(d_idx)
        if isinstance(orig_node, bool) or not isinstance(orig_node, numbers.Integral):
            raise TypeError(
                f"selected node label {orig_node!r} is not a valid rustworkx integer node index"
            )
        orig_idx = int(orig_node)
        if orig_idx < 0:
            raise IndexError(
                f"selected node index {orig_idx} is negative and cannot exist in source rustworkx PyGraph"
            )
        try:
            node_payload = graph[orig_idx]
        except IndexError as exc:
            raise IndexError(
                f"selected node index {orig_idx} does not exist in source rustworkx PyGraph; "
                "the source graph may have been modified after conversion"
            ) from exc
        new_idx = out.add_node(node_payload)
        dense_to_new[d_idx] = new_idx
        if node_map is not None:
            node_map[new_idx] = orig_idx

    src_ids = sx_graph.source_edge_ids
    for raw_edge_idx in forest.edge_indices:
        idx = int(raw_edge_idx)
        u_idx, v_idx, _cost = core_graph.edge_triple(idx)
        lu = int(sx_graph._node_label(u_idx))
        lv = int(sx_graph._node_label(v_idx))

        edge_payload: Any = _MISSING
        if src_ids is not None:
            src_id = src_ids[idx]
            if not isinstance(src_id, bool) and isinstance(src_id, numbers.Integral):
                rx_edge_idx = int(src_id)
                if rx_edge_idx < 0:
                    raise ValueError(
                        f"source_edge_ids[{idx}]={rx_edge_idx} is not a valid nonnegative "
                        "rustworkx edge index"
                    )
                try:
                    su, sv = graph.get_edge_endpoints_by_index(rx_edge_idx)
                except IndexError as exc:
                    raise IndexError(
                        f"source_edge_ids[{idx}]={rx_edge_idx} does not exist in source "
                        "rustworkx PyGraph; the source graph may have been modified after conversion"
                    ) from exc
                if not ((su == lu and sv == lv) or (su == lv and sv == lu)):
                    raise ValueError(
                        f"source_edge_ids[{idx}]={rx_edge_idx} connects endpoints ({su}, {sv}) "
                        f"in source rustworkx PyGraph, expected ({lu}, {lv}); "
                        "the source graph may have been modified after conversion"
                    )
                edge_payload = graph.get_edge_data_by_index(rx_edge_idx)

        if edge_payload is _MISSING:
            try:
                all_data = graph.get_all_edge_data(lu, lv)
            except rx.NoEdgeBetweenNodes as exc:
                raise KeyError(
                    f"no edge between ({lu}, {lv}) in source rustworkx PyGraph"
                ) from exc
            if len(all_data) == 0:
                raise KeyError(
                    f"no edge between ({lu}, {lv}) in source rustworkx PyGraph"
                )
            if len(all_data) > 1:
                raise ValueError(
                    f"cannot disambiguate {len(all_data)} parallel edges between ({lu}, {lv}) "
                    "in source rustworkx PyGraph; construct the graph with "
                    "Graph.from_rustworkx() or integer rustworkx source_edge_ids"
                )
            edge_payload = all_data[0]

        out.add_edge(dense_to_new[u_idx], dense_to_new[v_idx], edge_payload)

    return (out, node_map) if node_map is not None else out


def _validate_directed_pydigraph(rx: Any, graph: Any) -> None:
    if isinstance(graph, rx.PyGraph):
        raise TypeError(
            "undirected rustworkx graphs (PyGraph) are not supported; "
            "pass a directed PyDiGraph or use Graph.from_rustworkx()"
        )
    if not isinstance(graph, rx.PyDiGraph):
        raise TypeError(
            f"graph must be a rustworkx PyDiGraph, got {type(graph).__name__}"
        )


def from_rustworkx_directed(
    digraph_cls: Any,
    graph: Any,
    *,
    weight_fn: Optional[Callable[[Any], Any]] = None,
    default_cost: Optional[float] = 1.0,
) -> Any:
    """Build an immutable SteinerX ``DiGraph`` snapshot from a rustworkx ``PyDiGraph``."""
    rx = _import_rustworkx()
    _validate_directed_pydigraph(rx, graph)

    if weight_fn is not None and not callable(weight_fn):
        raise TypeError(
            f"weight_fn must be callable or None, got {type(weight_fn).__name__}"
        )
    fallback_cost = (
        None
        if default_cost is None
        else coerce_nonneg_finite_float(default_cost, "default_cost")
    )

    rx_node_indices = list(graph.node_indices())
    num_nodes = len(rx_node_indices)
    is_dense = all(idx == i for i, idx in enumerate(rx_node_indices))

    edge_map = graph.edge_index_map()
    if is_dense:
        num_edges = len(edge_map)
        edges_arr = np.empty((num_edges, 2), dtype=np.int64)
        costs_arr = np.empty(num_edges, dtype=np.float64)
        source_ids: list[int] = []
        for pos, (rx_edge_idx, (u, v, payload)) in enumerate(edge_map.items()):
            edges_arr[pos, 0] = u
            edges_arr[pos, 1] = v
            costs_arr[pos] = _extract_edge_cost(
                rx_edge_idx, payload, weight_fn, fallback_cost
            )
            source_ids.append(rx_edge_idx)
        return digraph_cls.from_arrays(
            edges_arr,
            edge_costs=costs_arr,
            num_nodes=num_nodes,
            source_edge_ids=source_ids,
        )

    edge_triples: list[Tuple[int, int, float]] = []
    source_ids = []
    for rx_edge_idx, (u, v, payload) in edge_map.items():
        cost = _extract_edge_cost(rx_edge_idx, payload, weight_fn, fallback_cost)
        edge_triples.append((u, v, cost))
        source_ids.append(rx_edge_idx)

    return digraph_cls._from_edges(
        edge_triples,
        nodes=rx_node_indices,
        source_edge_ids=source_ids,
        strict_int_labels=True,
    )


def to_rustworkx_directed(
    arborescence: Any,
    graph: Any = None,
    *,
    return_node_map: bool = False,
) -> Any:
    """Convert a SteinerX ``Arborescence`` to a rustworkx ``PyDiGraph``."""
    rx = _import_rustworkx()
    sx_graph = arborescence.graph
    core_graph = sx_graph._core

    if graph is None:
        out = rx.PyDiGraph()
        dense_to_new: dict[int, int] = {}
        node_map: Optional[dict[int, Any]] = {} if return_node_map else None
        for raw_idx in arborescence.node_indices:
            d_idx = int(raw_idx)
            label = sx_graph._node_label(d_idx)
            new_idx = out.add_node(label)
            dense_to_new[d_idx] = new_idx
            if node_map is not None:
                node_map[new_idx] = label

        selected_costs = arborescence._selected_edge_costs
        if selected_costs is None:
            for raw_edge_idx in arborescence.edge_indices:
                u_idx, v_idx, cost = core_graph.edge_triple(int(raw_edge_idx))
                out.add_edge(dense_to_new[u_idx], dense_to_new[v_idx], cost)
        else:
            for raw_edge_idx, cost in zip(arborescence.edge_indices, selected_costs):
                u_idx, v_idx, _ = core_graph.edge_triple(int(raw_edge_idx))
                out.add_edge(dense_to_new[u_idx], dense_to_new[v_idx], cost)

        return (out, node_map) if node_map is not None else out

    _validate_directed_pydigraph(rx, graph)

    out = rx.PyDiGraph(multigraph=graph.multigraph, attrs=graph.attrs)
    dense_to_new = {}
    node_map = {} if return_node_map else None
    for raw_idx in arborescence.node_indices:
        d_idx = int(raw_idx)
        orig_node = sx_graph._node_label(d_idx)
        if isinstance(orig_node, bool) or not isinstance(orig_node, numbers.Integral):
            raise TypeError(
                f"selected node label {orig_node!r} is not a valid rustworkx integer node index"
            )
        orig_idx = int(orig_node)
        if orig_idx < 0:
            raise IndexError(
                f"selected node index {orig_idx} is negative and cannot exist in source rustworkx PyDiGraph"
            )
        try:
            node_payload = graph[orig_idx]
        except IndexError as exc:
            raise IndexError(
                f"selected node index {orig_idx} does not exist in source rustworkx PyDiGraph; "
                "the source graph may have been modified after conversion"
            ) from exc
        new_idx = out.add_node(node_payload)
        dense_to_new[d_idx] = new_idx
        if node_map is not None:
            node_map[new_idx] = orig_idx

    src_ids = sx_graph.source_edge_ids
    for raw_edge_idx in arborescence.edge_indices:
        idx = int(raw_edge_idx)
        u_idx, v_idx, _cost = core_graph.edge_triple(idx)
        lu = int(sx_graph._node_label(u_idx))
        lv = int(sx_graph._node_label(v_idx))

        edge_payload: Any = _MISSING
        if src_ids is not None:
            src_id = src_ids[idx]
            if not isinstance(src_id, bool) and isinstance(src_id, numbers.Integral):
                rx_edge_idx = int(src_id)
                if rx_edge_idx < 0:
                    raise ValueError(
                        f"source_edge_ids[{idx}]={rx_edge_idx} is not a valid nonnegative "
                        "rustworkx edge index"
                    )
                try:
                    su, sv = graph.get_edge_endpoints_by_index(rx_edge_idx)
                except IndexError as exc:
                    raise IndexError(
                        f"source_edge_ids[{idx}]={rx_edge_idx} does not exist in source "
                        "rustworkx PyDiGraph; the source graph may have been modified after conversion"
                    ) from exc
                # Strict ordered endpoint validation: antiparallel v -> u must NOT match u -> v.
                if not (su == lu and sv == lv):
                    raise ValueError(
                        f"source_edge_ids[{idx}]={rx_edge_idx} connects directed endpoints "
                        f"({su}, {sv}) in source rustworkx PyDiGraph, expected ({lu}, {lv}); "
                        "the source graph may have been modified after conversion"
                    )
                edge_payload = graph.get_edge_data_by_index(rx_edge_idx)

        if edge_payload is _MISSING:
            try:
                all_data = graph.get_all_edge_data(lu, lv)
            except rx.NoEdgeBetweenNodes as exc:
                raise KeyError(
                    f"no directed arc from {lu} to {lv} in source rustworkx PyDiGraph"
                ) from exc
            if len(all_data) == 0:
                raise KeyError(
                    f"no directed arc from {lu} to {lv} in source rustworkx PyDiGraph"
                )
            if len(all_data) > 1:
                raise ValueError(
                    f"cannot disambiguate {len(all_data)} parallel arcs from {lu} to {lv} "
                    "in source rustworkx PyDiGraph; construct the digraph with "
                    "DiGraph.from_rustworkx() or integer rustworkx source_edge_ids"
                )
            edge_payload = all_data[0]

        out.add_edge(dense_to_new[u_idx], dense_to_new[v_idx], edge_payload)

    return (out, node_map) if node_map is not None else out
