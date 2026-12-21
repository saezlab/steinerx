"""Optional NetworkX conversion helpers for SteinerX."""

from __future__ import annotations

import numbers
from typing import Any, Optional, Tuple

from steinerx._validation import coerce_nonneg_finite_float

_MISSING = object()


def _import_networkx() -> Any:
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError(
            "networkx is required for NetworkX conversion; install it with `pip install networkx`"
        ) from exc
    return nx


def _same_node_label(a: Any, b: Any) -> bool:
    return a is b or bool(a == b)


def _validate_undirected_nx_graph(nx: Any, graph: Any) -> None:
    if not isinstance(graph, nx.Graph):
        raise TypeError(
            f"graph must be a NetworkX Graph or MultiGraph, got {type(graph).__name__}"
        )
    if graph.is_directed():
        raise TypeError(
            "directed NetworkX graphs are not supported; pass an undirected Graph or MultiGraph"
        )


def _resolve_edge_cost(
    edge_id: Tuple[Any, ...],
    data: Any,
    weight: Optional[str],
    fallback_cost: Optional[float],
) -> Any:
    if weight is None:
        return fallback_cost
    cost = data.get(weight, _MISSING)
    if cost is _MISSING:
        if fallback_cost is None:
            raise KeyError(
                f"edge {edge_id!r} is missing weight attribute {weight!r}"
            )
        return fallback_cost
    return cost


def from_networkx(
    graph_cls: Any,
    graph: Any,
    *,
    weight: Optional[str] = "weight",
    default_cost: Optional[float] = 1.0,
) -> Any:
    """Build a SteinerX ``Graph`` from an undirected NetworkX ``Graph`` or ``MultiGraph``."""
    nx = _import_networkx()
    _validate_undirected_nx_graph(nx, graph)
    if weight is None and default_cost is None:
        raise ValueError("default_cost cannot be None when weight is None")
    fallback_cost = (
        None
        if default_cost is None
        else coerce_nonneg_finite_float(default_cost, "default_cost")
    )

    edge_triples: list[Tuple[Any, Any, Any]] = []
    source_ids: list[Tuple[Any, ...]] = []

    if graph.is_multigraph():
        edge_iter = (
            (u, v, (u, v, key), data)
            for u, v, key, data in graph.edges(keys=True, data=True)
        )
    else:
        edge_iter = (
            (u, v, (u, v), data) for u, v, data in graph.edges(data=True)
        )

    for u, v, edge_id, data in edge_iter:
        cost = _resolve_edge_cost(edge_id, data, weight, fallback_cost)
        edge_triples.append((u, v, cost))
        source_ids.append(edge_id)

    return graph_cls.from_edges(
        edge_triples,
        nodes=graph.nodes,
        source_edge_ids=source_ids,
    )


def to_networkx(
    forest: Any,
    graph: Any = None,
    *,
    weight: Optional[str] = "weight",
) -> Any:
    """Convert a SteinerX ``Forest`` to a NetworkX graph (or subgraph of ``graph``)."""
    nx = _import_networkx()
    if graph is None:
        out = nx.Graph()
        out.add_nodes_from(forest.nodes)
        if weight is None:
            out.add_edges_from((u, v) for u, v, _ in forest.edges)
        else:
            for u, v, cost in forest.edges:
                out.add_edge(u, v)
                out.edges[u, v][weight] = cost
        return out

    _validate_undirected_nx_graph(nx, graph)

    out = graph.__class__()
    out.graph.update(graph.graph)
    for node in forest.nodes:
        node_data = graph.nodes[node]
        out.add_node(node)
        out.nodes[node].update(node_data)

    sx_graph = forest.graph
    if graph.is_multigraph():
        src_ids = sx_graph.source_edge_ids
        for raw_idx in forest.edge_indices:
            idx = int(raw_idx)
            u_idx, v_idx, cost = sx_graph._core.edge_triple(idx)
            lu = sx_graph._node_label(u_idx)
            lv = sx_graph._node_label(v_idx)

            if src_ids is not None:
                src_id = src_ids[idx]
                if isinstance(src_id, tuple) and len(src_id) == 3:
                    su, sv, key = src_id
                    if not (
                        (_same_node_label(su, lu) and _same_node_label(sv, lv))
                        or (_same_node_label(su, lv) and _same_node_label(sv, lu))
                    ):
                        raise ValueError(
                            f"source_edge_ids[{idx}]={src_id!r} does not match "
                            f"selected edge endpoints ({lu!r}, {lv!r})"
                        )
                    if not graph.has_edge(lu, lv, key=key):
                        raise KeyError(src_id)
                    out.add_edge(lu, lv, key=key)
                    out.edges[lu, lv, key].update(graph.edges[lu, lv, key])
                    continue

            edge_dict = graph.get_edge_data(lu, lv)
            if edge_dict is None:
                raise KeyError((lu, lv))
            if len(edge_dict) == 1:
                matched_key = next(iter(edge_dict))
            else:
                if weight is None:
                    raise ValueError(
                        f"cannot disambiguate {len(edge_dict)} parallel edges between "
                        f"({lu!r}, {lv!r}) when weight is None; construct the graph with "
                        "Graph.from_networkx() or (u, v, key) source_edge_ids"
                    )
                matches = [
                    key
                    for key, data in edge_dict.items()
                    if (val := data.get(weight, _MISSING)) is not _MISSING
                    and not isinstance(val, bool)
                    and isinstance(val, numbers.Real)
                    and val == cost
                ]
                if len(matches) != 1:
                    if not matches:
                        raise ValueError(
                            f"no parallel edge between ({lu!r}, {lv!r}) matches "
                            f"weight {weight!r}={cost!r}"
                        )
                    raise ValueError(
                        f"ambiguous parallel edges between ({lu!r}, {lv!r}) matching "
                        f"weight {weight!r}={cost!r}; construct the graph with "
                        "Graph.from_networkx() or (u, v, key) source_edge_ids"
                    )
                matched_key = matches[0]
            out.add_edge(lu, lv, key=matched_key)
            out.edges[lu, lv, matched_key].update(edge_dict[matched_key])
    else:
        for u, v, _ in forest.edges:
            edge_data = graph.edges[u, v]
            out.add_edge(u, v)
            out.edges[u, v].update(edge_data)

    return out


def _validate_directed_nx_graph(nx: Any, graph: Any) -> None:
    if not isinstance(graph, nx.DiGraph):
        raise TypeError(
            f"graph must be a NetworkX DiGraph or MultiDiGraph, got {type(graph).__name__}"
        )


def from_networkx_directed(
    digraph_cls: Any,
    graph: Any,
    *,
    weight: Optional[str] = "weight",
    default_cost: Optional[float] = 1.0,
) -> Any:
    """Build a SteinerX ``DiGraph`` from a directed NetworkX ``DiGraph`` or ``MultiDiGraph``."""
    nx = _import_networkx()
    _validate_directed_nx_graph(nx, graph)
    if weight is None and default_cost is None:
        raise ValueError("default_cost cannot be None when weight is None")
    fallback_cost = (
        None
        if default_cost is None
        else coerce_nonneg_finite_float(default_cost, "default_cost")
    )

    edge_triples: list[Tuple[Any, Any, Any]] = []
    source_ids: list[Tuple[Any, ...]] = []

    if graph.is_multigraph():
        edge_iter = (
            (u, v, (u, v, key), data)
            for u, v, key, data in graph.edges(keys=True, data=True)
        )
    else:
        edge_iter = (
            (u, v, (u, v), data) for u, v, data in graph.edges(data=True)
        )

    for u, v, edge_id, data in edge_iter:
        cost = _resolve_edge_cost(edge_id, data, weight, fallback_cost)
        edge_triples.append((u, v, cost))
        source_ids.append(edge_id)

    return digraph_cls.from_edges(
        edge_triples,
        nodes=graph.nodes,
        source_edge_ids=source_ids,
    )


def to_networkx_directed(
    arborescence: Any,
    graph: Any = None,
    *,
    weight: Optional[str] = "weight",
) -> Any:
    """Convert a SteinerX ``Arborescence`` to a NetworkX ``DiGraph`` (or subgraph of ``graph``)."""
    nx = _import_networkx()
    if graph is None:
        out = nx.DiGraph()
        out.add_nodes_from(arborescence.nodes)
        if weight is None:
            out.add_edges_from((u, v) for u, v, _ in arborescence.edges)
        else:
            for u, v, cost in arborescence.edges:
                out.add_edge(u, v)
                out.edges[u, v][weight] = cost
        return out

    _validate_directed_nx_graph(nx, graph)

    out = graph.__class__()
    out.graph.update(graph.graph)
    for node in arborescence.nodes:
        node_data = graph.nodes[node]
        out.add_node(node)
        out.nodes[node].update(node_data)

    sx_graph = arborescence.graph
    if graph.is_multigraph():
        src_ids = sx_graph.source_edge_ids
        for raw_idx in arborescence.edge_indices:
            idx = int(raw_idx)
            u_idx, v_idx, cost = sx_graph._core.edge_triple(idx)
            lu = sx_graph._node_label(u_idx)
            lv = sx_graph._node_label(v_idx)

            if src_ids is not None:
                src_id = src_ids[idx]
                if isinstance(src_id, tuple) and len(src_id) == 3:
                    su, sv, key = src_id
                    # Strict ordered endpoint validation: antiparallel v -> u must NOT match u -> v.
                    if not (_same_node_label(su, lu) and _same_node_label(sv, lv)):
                        raise ValueError(
                            f"source_edge_ids[{idx}]={src_id!r} does not match "
                            f"selected directed arc endpoints ({lu!r}, {lv!r})"
                        )
                    if not graph.has_edge(lu, lv, key=key):
                        raise KeyError(src_id)
                    out.add_edge(lu, lv, key=key)
                    out.edges[lu, lv, key].update(graph.edges[lu, lv, key])
                    continue

            edge_dict = graph.get_edge_data(lu, lv)
            if edge_dict is None:
                raise KeyError((lu, lv))
            if len(edge_dict) == 1:
                matched_key = next(iter(edge_dict))
            else:
                if weight is None:
                    raise ValueError(
                        f"cannot disambiguate {len(edge_dict)} parallel arcs from "
                        f"{lu!r} to {lv!r} when weight is None; construct the digraph with "
                        "DiGraph.from_networkx() or (u, v, key) source_edge_ids"
                    )
                matches = [
                    key
                    for key, data in edge_dict.items()
                    if (val := data.get(weight, _MISSING)) is not _MISSING
                    and not isinstance(val, bool)
                    and isinstance(val, numbers.Real)
                    and val == cost
                ]
                if len(matches) != 1:
                    if not matches:
                        raise ValueError(
                            f"no parallel arc from {lu!r} to {lv!r} matches "
                            f"weight {weight!r}={cost!r}"
                        )
                    raise ValueError(
                        f"ambiguous parallel arcs from {lu!r} to {lv!r} matching "
                        f"weight {weight!r}={cost!r}; construct the digraph with "
                        "DiGraph.from_networkx() or (u, v, key) source_edge_ids"
                    )
                matched_key = matches[0]
            out.add_edge(lu, lv, key=matched_key)
            out.edges[lu, lv, matched_key].update(edge_dict[matched_key])
    else:
        for u, v, _ in arborescence.edges:
            edge_data = graph.edges[u, v]
            out.add_edge(u, v)
            out.edges[u, v].update(edge_data)

    return out
