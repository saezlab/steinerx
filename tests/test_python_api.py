"""Boundary and contract tests for the SteinerX Python API."""

from __future__ import annotations

import math

import numpy as np
import pytest

import steinerx
from steinerx import (
    Forest,
    Graph,
    Solution,
    prize_collecting_forest,
    prize_collecting_tree,
)
from steinerx.experimental import (
    GrowthResult,
    PrizeCollectingProblem,
    grow_moats,
    gw_prune,
    score,
    strong_prune,
)


def _assert_readonly_i64(arr: np.ndarray) -> None:
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.int64
    assert arr.flags.writeable is False
    with pytest.raises(ValueError):
        arr[:] = 0


class TestGraphFromArrays:
    def test_accepts_int32_int64_noncontiguous_and_empty(self) -> None:
        raw_int32 = np.array([[0, 1], [1, 2]], dtype=np.int32)
        g32 = Graph.from_arrays(
            raw_int32, edge_costs=np.array([1.0, 2.0], dtype=np.float32), num_nodes=4
        )
        assert g32.num_nodes == 4
        assert g32.num_edges == 2
        assert list(g32.node_labels) == [0, 1, 2, 3]
        assert isinstance(g32.node_labels, range)

        # Non-contiguous strided slice
        big = np.array([[0, 1], [9, 9], [1, 2], [9, 9]], dtype=np.int64)
        strided_edges = big[::2]
        assert not strided_edges.flags.c_contiguous
        strided_costs = np.array([1.5, 99.0, 2.5, 99.0], dtype=np.float64)[::2]
        assert not strided_costs.flags.c_contiguous
        gs = Graph.from_arrays(strided_edges, edge_costs=strided_costs, num_nodes=3)
        assert gs.num_nodes == 3
        assert gs.num_edges == 2

        # Empty (0, 2) edges with isolated vertices
        empty_edges = np.empty((0, 2), dtype=np.int64)
        empty_costs = np.empty(0, dtype=np.float64)
        ge = Graph.from_arrays(empty_edges, edge_costs=empty_costs, num_nodes=3)
        assert ge.num_nodes == 3
        assert ge.num_edges == 0

        # Empty Python list and default float64 np.empty((0, 2))
        ge_list = Graph.from_arrays([], edge_costs=[], num_nodes=3)
        assert ge_list.num_nodes == 3
        assert ge_list.num_edges == 0

        ge_float_empty = Graph.from_arrays(np.empty((0, 2)), edge_costs=[], num_nodes=3)
        assert ge_float_empty.num_nodes == 3
        assert ge_float_empty.num_edges == 0

    def test_source_edge_ids_hook(self) -> None:
        g = Graph.from_arrays(
            np.array([[0, 1], [0, 1]], dtype=np.int64),
            edge_costs=np.array([5.0, 1.0], dtype=np.float64),
            num_nodes=2,
            source_edge_ids=("edge_a", "edge_b"),
        )
        assert g.source_edge_ids == ("edge_a", "edge_b")

        sol = prize_collecting_tree(g, prizes=np.array([10.0, 10.0]))
        assert [g.source_edge_ids[i] for i in sol.edge_indices] == ["edge_b"]

        with pytest.raises(ValueError):
            Graph.from_arrays(
                np.array([[0, 1]], dtype=np.int64),
                edge_costs=np.array([1.0]),
                num_nodes=2,
                source_edge_ids=("only_one", "too_many"),
            )

    @pytest.mark.parametrize(
        "bad_edges",
        [
            np.array([0, 1], dtype=np.int64),  # 1D
            np.array([[0, 1, 2]], dtype=np.int64),  # shape (1, 3)
            np.array([[0.0, 1.0]], dtype=np.float64),  # float
            np.array([[False, True]], dtype=np.bool_),  # bool
            np.array([[-1, 0]], dtype=np.int64),  # negative
            np.array([[0, 5]], dtype=np.int64),  # out of range
        ],
    )
    def test_rejects_bad_edges(self, bad_edges: np.ndarray) -> None:
        with pytest.raises(ValueError):
            Graph.from_arrays(bad_edges, edge_costs=np.array([1.0]), num_nodes=3)

    @pytest.mark.parametrize(
        "bad_costs",
        [
            np.array([1.0, 2.0]),  # length mismatch
            np.array([-0.1]),  # negative
            np.array([math.nan]),  # NaN
            np.array([math.inf]),  # Inf
            np.array([True], dtype=np.bool_),  # bool
            np.array([[1.0]]),  # 2D
        ],
    )
    def test_rejects_bad_costs(self, bad_costs: np.ndarray) -> None:
        with pytest.raises(ValueError):
            Graph.from_arrays(
                np.array([[0, 1]], dtype=np.int64), edge_costs=bad_costs, num_nodes=2
            )

    def test_rejects_bad_num_nodes_and_uint64_overflow(self) -> None:
        edges = np.array([[0, 1]], dtype=np.int64)
        costs = np.array([1.0])
        for bad_n in (-1, True, 2.5):
            with pytest.raises(ValueError):
                Graph.from_arrays(edges, edge_costs=costs, num_nodes=bad_n)  # type: ignore[arg-type]

        huge = np.array([[0, np.uint64(np.iinfo(np.int64).max) + np.uint64(1)]], dtype=np.uint64)
        with pytest.raises(OverflowError):
            Graph.from_arrays(huge, edge_costs=costs, num_nodes=2)


class TestLabeledGraphAndPrizes:
    def test_from_edges_isolated_vertices_and_parallel_edges(self) -> None:
        graph = Graph.from_edges(
            [
                ("a", "b", 5.0),
                ("a", "b", 1.0),
                ("b", "c", 2.0),
            ],
            nodes=["isolated", "a", "isolated"],
        )
        assert graph.node_labels == ("isolated", "a", "b", "c")
        assert graph.num_nodes == 4
        assert graph.num_edges == 3

        sol = prize_collecting_tree(graph, prizes={"a": 10.0, "b": 10.0})
        assert isinstance(sol, Solution)
        assert sol.objective == pytest.approx(1.0)
        assert sol.num_components == 1
        assert list(sol.edge_indices) == [1]
        assert sol.nodes == ("a", "b")
        assert sol.edges == (("a", "b", 1.0),)
        _assert_readonly_i64(sol.node_indices)
        _assert_readonly_i64(sol.edge_indices)

    def test_from_edges_validation_and_cost_types(self) -> None:
        from fractions import Fraction

        # Generators, list triples, int/float/numpy/Fraction costs, tuple labels
        gen_edges = (
            item
            for item in [
                (("gene", 1), ("gene", 2), 2),
                [("gene", 2), ("gene", 3), np.float64(1.5)],
                (("gene", 3), ("gene", 4), Fraction(1, 2)),
            ]
        )
        g = Graph.from_edges(gen_edges, source_edge_ids=("e0", "e1", "e2"))
        assert g.num_nodes == 4
        assert g.num_edges == 3
        assert g.source_edge_ids == ("e0", "e1", "e2")

        # Reject invalid edge shapes and invalid costs
        for bad_edges in (
            [("a", "b")],  # too short
            [("a", "b", 1.0, 2.0)],  # too long
            ["abc"],  # str is not tuple/list
            [("a", "b", True)],  # bool cost
            [("a", "b", -0.5)],  # negative
            [("a", "b", math.nan)],  # NaN
            [("a", "b", math.inf)],  # Inf
            [("a", "b", "1.5")],  # str cost
            [("a", "b", 1 + 2j)],  # complex cost
        ):
            with pytest.raises(ValueError):
                Graph.from_edges(bad_edges)  # type: ignore[arg-type]

        # Unhashable node label propagates TypeError
        with pytest.raises(TypeError):
            Graph.from_edges([(["unhashable"], "b", 1.0)])  # type: ignore[list-item]

    def test_prize_mapping_omitted_and_unknown_keys(self) -> None:
        graph = Graph.from_edges([("src", "mid", 2.0), ("mid", "dst", 1.0)])
        sol = prize_collecting_tree(graph, prizes={"src": 5.0, "dst": 8.0})
        assert sol.objective == pytest.approx(3.0)
        assert set(sol.nodes) == {"src", "mid", "dst"}

        with pytest.raises(KeyError):
            prize_collecting_tree(graph, prizes={"unknown": 1.0})

        with pytest.raises(KeyError):
            prize_collecting_tree(graph, prizes={"src": 5.0}, required_node="missing")

        with pytest.raises(ValueError):
            prize_collecting_tree(graph, prizes={"src": -1.0})

        with pytest.raises(ValueError):
            prize_collecting_tree(graph, prizes={"src": math.inf})

    def test_required_node_unknown_or_out_of_range_raises_key_error(self) -> None:
        g_edges = Graph.from_edges([("a", "b", 1.0)])
        g_arrays = Graph.from_arrays(
            np.array([[0, 1]], dtype=np.int64), edge_costs=np.array([1.0]), num_nodes=2
        )
        for bad_req in (99, -1, True, "missing"):
            with pytest.raises(KeyError):
                prize_collecting_tree(g_edges, prizes=[1.0, 1.0], required_node=bad_req)
            with pytest.raises(KeyError):
                prize_collecting_tree(g_arrays, prizes=[1.0, 1.0], required_node=bad_req)

    def test_singleton_empty_edge_indices_readonly_and_cached_identity(self) -> None:
        graph = Graph.from_arrays([], edge_costs=[], num_nodes=3)
        sol = prize_collecting_tree(graph, prizes=[1.0, 5.0, 2.0])
        assert list(sol.node_indices) == [1]
        assert list(sol.edge_indices) == []
        _assert_readonly_i64(sol.node_indices)
        _assert_readonly_i64(sol.edge_indices)
        assert sol.node_indices is sol.node_indices
        assert sol.edge_indices is sol.edge_indices
        assert sol.node_indices is sol.forest.node_indices
        assert sol.edge_indices is sol.forest.edge_indices


class TestComposableStages:
    def test_high_level_matches_explicit_stages_and_reuses_growth(self) -> None:
        graph = Graph.from_edges(
            [
                ("a", "b", 2.0),
                ("b", "c", 1.0),
                ("c", "d", 4.0),
                ("b", "e", 3.0),
            ],
            nodes=["iso"],
        )
        prizes = {"a": 5.0, "c": 8.0, "d": 1.0, "e": 1.5, "iso": 0.5}

        # Tree: high-level vs explicit
        hi_tree = prize_collecting_tree(graph, prizes=prizes)
        prob_tree = PrizeCollectingProblem.tree(graph, prizes=prizes)
        growth_tree = grow_moats(prob_tree)
        assert isinstance(growth_tree, GrowthResult)
        _assert_readonly_i64(growth_tree.candidate.node_indices)
        _assert_readonly_i64(growth_tree.candidate.edge_indices)

        gw_1 = gw_prune(growth_tree)
        gw_2 = gw_prune(growth_tree)
        sp_tree = strong_prune(growth_tree.candidate, problem=prob_tree)

        assert list(gw_1.node_indices) == list(gw_2.node_indices)
        assert list(gw_1.edge_indices) == list(gw_2.edge_indices)
        assert list(sp_tree.node_indices) == list(hi_tree.node_indices)
        assert list(sp_tree.edge_indices) == list(hi_tree.edge_indices)
        assert score(sp_tree, problem=prob_tree) == pytest.approx(hi_tree.objective)
        assert score(sp_tree, problem=prob_tree) <= score(gw_1, problem=prob_tree)

        # Forest: high-level vs explicit
        hi_forest = prize_collecting_forest(graph, prizes=prizes, num_trees=2)
        prob_forest = PrizeCollectingProblem.forest(graph, prizes=prizes, num_trees=2)
        growth_forest = grow_moats(prob_forest)
        sp_forest = strong_prune(growth_forest.candidate, problem=prob_forest)

        assert hi_forest.num_components == 2
        assert list(sp_forest.node_indices) == list(hi_forest.node_indices)
        assert list(sp_forest.edge_indices) == list(hi_forest.edge_indices)
        assert score(sp_forest, problem=prob_forest) == pytest.approx(hi_forest.objective)

    def test_custom_candidate_and_rescoring(self) -> None:
        graph = Graph.from_arrays(
            np.array([[0, 1], [1, 2]], dtype=np.int64),
            edge_costs=np.array([2.0, 4.0], dtype=np.float64),
            num_nodes=3,
        )
        candidate = Forest.from_indices(graph, node_indices=[0, 1, 2], edge_indices=[0, 1])
        _assert_readonly_i64(candidate.node_indices)
        _assert_readonly_i64(candidate.edge_indices)

        orig_problem = PrizeCollectingProblem.tree(graph, prizes=[6.0, 5.0, 1.0])
        pruned = strong_prune(candidate, problem=orig_problem)
        assert list(pruned.node_indices) == [0, 1]
        assert list(pruned.edge_indices) == [0]
        assert score(pruned, problem=orig_problem) == pytest.approx(3.0)

        alt_problem = PrizeCollectingProblem.tree(graph, prizes=[6.0, 5.0, 10.0])
        assert score(pruned, problem=alt_problem) == pytest.approx(12.0)

    def test_error_mapping(self) -> None:
        g1 = Graph.from_arrays(np.empty((0, 2), dtype=np.int64), edge_costs=[], num_nodes=3)
        g2 = Graph.from_arrays(np.empty((0, 2), dtype=np.int64), edge_costs=[], num_nodes=3)
        f1 = Forest.from_indices(g1, node_indices=[0], edge_indices=[])
        p2 = PrizeCollectingProblem.tree(g2, prizes=[0.0, 1.0, 2.0])

        with pytest.raises(ValueError):
            score(f1, problem=p2)

        with pytest.raises(ValueError):
            strong_prune(f1, problem=p2)

        overflow_prob = PrizeCollectingProblem.tree(
            g1, prizes=[0.0, np.finfo(np.float64).max, np.finfo(np.float64).max]
        )
        with pytest.raises(OverflowError):
            score(f1, problem=overflow_prob)

    def test_public_namespace_exports(self) -> None:
        assert hasattr(steinerx, "Graph")
        assert hasattr(steinerx, "Forest")
        assert hasattr(steinerx, "Solution")
        assert hasattr(steinerx, "prize_collecting_tree")
        assert hasattr(steinerx, "prize_collecting_forest")

    def test_top_level_pruning_option_strong_and_gw(self) -> None:
        # Canonical 2-node case where GW retains both (obj=3.0) and strong drops v1 (obj=2.0).
        g = Graph.from_edges([("u", "v", 3.0)])
        prizes = {"u": 10.0, "v": 2.0}

        sol_default = prize_collecting_tree(g, prizes=prizes)
        sol_strong = prize_collecting_tree(g, prizes=prizes, pruning="strong")
        sol_gw = prize_collecting_tree(g, prizes=prizes, pruning="gw")

        assert sol_default.nodes == ("u",)
        assert sol_default.objective == pytest.approx(2.0)
        assert sol_strong.nodes == ("u",)
        assert sol_strong.objective == pytest.approx(2.0)
        assert set(sol_gw.nodes) == {"u", "v"}
        assert list(sol_gw.edge_indices) == [0]
        assert sol_gw.objective == pytest.approx(3.0)

        # Forest pruning="gw" matches explicit experimental pipeline
        g_forest = Graph.from_edges([("a", "b", 3.0), ("c", "d", 3.0)])
        f_prizes = {"a": 10.0, "b": 2.0, "c": 10.0, "d": 2.0}
        f_strong = prize_collecting_forest(g_forest, prizes=f_prizes, num_trees=2, pruning="strong")
        f_gw = prize_collecting_forest(g_forest, prizes=f_prizes, num_trees=2, pruning="gw")
        prob = PrizeCollectingProblem.forest(g_forest, prizes=f_prizes, num_trees=2)
        exp_gw = gw_prune(grow_moats(prob))

        assert f_strong.objective == pytest.approx(4.0)
        assert f_gw.objective == pytest.approx(6.0)
        assert list(f_gw.node_indices) == list(exp_gw.node_indices)
        assert list(f_gw.edge_indices) == list(exp_gw.edge_indices)

        # Reject invalid pruning values cleanly
        for bad_str in ("none", "simple", "GW", "STRONG", ""):
            with pytest.raises(ValueError):
                prize_collecting_tree(g, prizes=prizes, pruning=bad_str)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                prize_collecting_forest(g, prizes=prizes, num_trees=1, pruning=bad_str)  # type: ignore[arg-type]
        for bad_type in (None, 1, True):
            with pytest.raises(TypeError):
                prize_collecting_tree(g, prizes=prizes, pruning=bad_type)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                prize_collecting_forest(g, prizes=prizes, num_trees=1, pruning=bad_type)  # type: ignore[arg-type]
