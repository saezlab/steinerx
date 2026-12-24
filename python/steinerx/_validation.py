"""Shared internal validation and input preparation helpers for SteinerX."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, Optional, Tuple, Union

import numpy as np

PruningMethod = Literal["strong", "gw"]
OrientationMode = Literal["out", "in"]
ExtractorMode = Literal["reverse_sph", "edmonds", "shortest_path", "best"]

_INT64_MAX = np.iinfo(np.int64).max


def coerce_nonneg_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {fval}")
    return fval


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
        and (
            np.issubdtype(arr.dtype, np.integer)
            or np.issubdtype(arr.dtype, np.floating)
        )
    ):
        return np.empty((0, 2), dtype=np.int64)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {arr.dtype}")
    if arr.dtype == np.uint64 and arr.size > 0 and int(arr.max()) > _INT64_MAX:
        raise OverflowError(
            f"{name} contains values exceeding signed 64-bit integer range"
        )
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
        raise OverflowError(
            f"{name} contains values exceeding signed 64-bit integer range"
        )
    return np.ascontiguousarray(arr, dtype=np.int64)


def _coerce_float_2d(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D array of shape (q, num_nodes), got shape {arr.shape}"
        )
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


def _coerce_optional_edge_costs_1d(edge_costs: Any) -> Optional[np.ndarray]:
    if edge_costs is None:
        return None
    return _coerce_float_1d(edge_costs, "edge_costs")


def _coerce_optional_batch_edge_costs(edge_costs: Any) -> Optional[np.ndarray]:
    if edge_costs is None:
        return None
    if isinstance(edge_costs, (list, tuple)) and len(edge_costs) == 0:
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(edge_costs)
    if arr.ndim not in (1, 2):
        raise ValueError(
            "edge_costs must be a 1D array of shape (num_edges,) or a 2D array "
            f"of shape (num_queries, num_edges), got shape {arr.shape}"
        )
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(
            f"edge_costs must have a real numeric dtype, got {arr.dtype}"
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _validate_batch_return_mode(
    *,
    return_solution: bool,
    return_masks: bool,
    return_counts: bool = False,
) -> None:
    if return_masks and return_counts:
        raise ValueError(
            "return_masks=True cannot be combined with return_counts=True"
        )
    if return_masks and not return_solution:
        raise ValueError(
            "return_masks=True cannot be combined with return_solution=False"
        )
    if return_counts and not return_solution:
        raise ValueError(
            "return_counts=True cannot be combined with return_solution=False"
        )


def _extract_selected_edge_costs(
    cost_arr: Optional[np.ndarray],
    edge_indices: np.ndarray,
    *,
    query_index: Optional[int] = None,
) -> Optional[Tuple[float, ...]]:
    if cost_arr is None:
        return None
    row = (
        cost_arr
        if (query_index is None or cost_arr.ndim == 1)
        else cost_arr[query_index]
    )
    if edge_indices.size == 0:
        return ()
    return tuple(float(row[int(i)]) + 0.0 for i in edge_indices)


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


def _validate_pruning(pruning: Any) -> str:
    if not isinstance(pruning, str):
        raise TypeError(
            f"pruning must be 'strong' or 'gw', got {type(pruning).__name__}"
        )
    if pruning not in ("strong", "gw"):
        raise ValueError(f"pruning must be 'strong' or 'gw', got {pruning!r}")
    return pruning


def _validate_orientation(orientation: Any) -> str:
    if not isinstance(orientation, str):
        raise TypeError(
            f"orientation must be 'out' or 'in', got {type(orientation).__name__}"
        )
    if orientation not in ("out", "in"):
        raise ValueError(f"orientation must be 'out' or 'in', got {orientation!r}")
    return orientation


def _validate_extractor(extractor: Any) -> str:
    if not isinstance(extractor, str):
        raise TypeError(
            "extractor must be 'reverse_sph', 'edmonds', 'shortest_path', or 'best', "
            f"got {type(extractor).__name__}"
        )
    if extractor not in ("reverse_sph", "edmonds", "shortest_path", "best"):
        raise ValueError(
            "extractor must be 'reverse_sph', 'edmonds', 'shortest_path', or 'best', "
            f"got {extractor!r}"
        )
    return extractor


def _coerce_optional_top_k_roots(top_k_roots: Any) -> Optional[int]:
    if top_k_roots is None:
        return None
    k = _coerce_nonneg_int(top_k_roots, "top_k_roots")
    if k == 0:
        raise ValueError("top_k_roots must be a positive integer or None")
    return k


def iter_validated_prize_items(
    prizes: Mapping[Any, Any],
    *,
    num_nodes: int,
    label_to_index: Optional[dict[Any, int]],
    strict_int_labels: bool,
) -> Iterable[Tuple[int, float]]:
    isfinite = math.isfinite
    for label, raw_value in prizes.items():
        if label_to_index is None:
            if isinstance(label, bool) or not isinstance(label, numbers.Integral):
                raise KeyError(label)
            idx = int(label)
            if idx < 0 or idx >= num_nodes:
                raise KeyError(label)
        elif strict_int_labels:
            if isinstance(label, bool) or not isinstance(label, numbers.Integral):
                raise KeyError(label)
            idx = label_to_index[int(label)]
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
            val = coerce_nonneg_finite_float(raw_value, f"prize[{label!r}]")
        yield idx, val


def resolve_sparse_batch(
    prizes: Sequence[Mapping[Any, Any]],
    *,
    num_nodes: int,
    label_to_index: Optional[dict[Any, int]],
    strict_int_labels: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    offsets: list[int] = [0]
    nodes: list[int] = []
    values: list[float] = []
    for query in prizes:
        if not isinstance(query, Mapping):
            raise TypeError(
                f"sparse prize batch elements must be mappings, got {type(query).__name__}"
            )
        for idx, val in iter_validated_prize_items(
            query,
            num_nodes=num_nodes,
            label_to_index=label_to_index,
            strict_int_labels=strict_int_labels,
        ):
            if val > 0.0:
                nodes.append(idx)
                values.append(val)
        offsets.append(len(nodes))
    return (
        np.asarray(offsets, dtype=np.int64),
        np.asarray(nodes, dtype=np.int64),
        np.asarray(values, dtype=np.float64),
    )


def resolve_sparse_prizes(
    prizes: Mapping[Any, Any],
    *,
    num_nodes: int,
    label_to_index: Optional[dict[Any, int]],
    strict_int_labels: bool,
) -> list[Tuple[int, float]]:
    return [
        (idx, val)
        for idx, val in iter_validated_prize_items(
            prizes,
            num_nodes=num_nodes,
            label_to_index=label_to_index,
            strict_int_labels=strict_int_labels,
        )
        if val > 0.0
    ]


def resolve_prizes(
    prizes: Union[Mapping[Any, Any], Any],
    *,
    num_nodes: int,
    label_to_index: Optional[dict[Any, int]],
    strict_int_labels: bool,
) -> np.ndarray:
    if isinstance(prizes, Mapping):
        out = np.zeros(num_nodes, dtype=np.float64)
        for idx, val in iter_validated_prize_items(
            prizes,
            num_nodes=num_nodes,
            label_to_index=label_to_index,
            strict_int_labels=strict_int_labels,
        ):
            out[idx] = val
        return out
    arr = _coerce_float_1d(prizes, "prizes")
    if arr.shape[0] != num_nodes:
        raise ValueError(f"received {arr.shape[0]} prizes for {num_nodes} vertices")
    return arr


def resolve_required_node(
    required_node: Any,
    *,
    num_nodes: int,
    label_to_index: Optional[dict[Any, int]],
    strict_int_labels: bool,
) -> Optional[int]:
    if required_node is None:
        return None
    if label_to_index is not None:
        if strict_int_labels:
            if isinstance(required_node, bool) or not isinstance(
                required_node, numbers.Integral
            ):
                raise KeyError(required_node)
            return label_to_index[int(required_node)]
        return label_to_index[required_node]
    if isinstance(required_node, bool) or not isinstance(
        required_node, numbers.Integral
    ):
        raise KeyError(required_node)
    idx = int(required_node)
    if idx < 0 or idx >= num_nodes:
        raise KeyError(required_node)
    return idx


def resolve_node_sequence(
    nodes: Any,
    name: str,
    *,
    label_to_index: Optional[dict[Any, int]],
    strict_int_labels: bool,
) -> np.ndarray:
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
    if strict_int_labels:
        if isinstance(nodes, np.ndarray):
            arr = _coerce_int_1d(nodes, name)
            if arr.shape[0] == 0:
                return arr
            return np.asarray(
                [label_to_index[int(item)] for item in arr],
                dtype=np.int64,
            )
        resolved = []
        for item in nodes:
            if isinstance(item, bool) or not isinstance(item, numbers.Integral):
                raise ValueError(
                    f"{name} must contain integer vertex IDs, got {item!r}"
                )
            resolved.append(label_to_index[int(item)])
        if not resolved:
            return np.empty(0, dtype=np.int64)
        return np.asarray(resolved, dtype=np.int64)
    resolved = [label_to_index[label] for label in nodes]
    if not resolved:
        return np.empty(0, dtype=np.int64)
    return np.asarray(resolved, dtype=np.int64)


def resolve_terminal_batch(
    batches: Sequence[Iterable[Any]],
    *,
    label_to_index: Optional[dict[Any, int]],
    strict_int_labels: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    offsets: list[int] = [0]
    chunks: list[np.ndarray] = []
    total = 0
    for query in batches:
        arr = resolve_node_sequence(
            query,
            "terminals",
            label_to_index=label_to_index,
            strict_int_labels=strict_int_labels,
        )
        chunks.append(arr)
        total += int(arr.shape[0])
        offsets.append(total)
    flat = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
    return np.asarray(offsets, dtype=np.int64), flat


def prepare_distance_inputs(
    graph: Any,
    *,
    sources: Iterable[Any],
    targets: Optional[Iterable[Any]] = None,
    cutoff: Optional[float] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]:
    src_arr = graph._resolve_node_sequence(sources, "sources")
    tgt_arr = (
        None
        if targets is None
        else graph._resolve_node_sequence(targets, "targets")
    )
    limit = (
        None
        if cutoff is None
        else coerce_nonneg_finite_float(cutoff, "cutoff")
    )
    return src_arr, tgt_arr, limit
