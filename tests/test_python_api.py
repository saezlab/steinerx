"""Boundary and contract tests for the SteinerX Python API."""

from __future__ import annotations

import math

import numpy as np
import pytest

import steinerx
from steinerx import (
    BatchSolver,
    BatchSummary,
    Forest,
    Graph,
    Solution,
    Solver,
    multi_source_distances,
    prize_collecting_forest,
    prize_collecting_tree,
    steiner_tree,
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


class TestNetworkXInterop:
    def test_graph_roundtrip_preserves_attributes_and_isolated_nodes(self) -> None:
        nx = pytest.importorskip("networkx")

        G = nx.Graph(name="signaling")
        G.add_node("EGFR", kind="receptor")
        G.add_node("GRB2", kind="adaptor")
        G.add_node("KRAS", kind="gtpase")
        G.add_node("ISOLATED", kind="orphan")
        G.add_edge("EGFR", "GRB2", weight=1.0, evidence="curated")
        G.add_edge("GRB2", "KRAS", weight=1.5, evidence="curated")
        G.add_edge("EGFR", "KRAS", weight=5.0, evidence="predicted")

        sx_g = Graph.from_networkx(G, weight="weight")
        assert sx_g.num_nodes == 4
        assert sx_g.num_edges == 3
        assert tuple(sx_g.node_labels) == ("EGFR", "GRB2", "KRAS", "ISOLATED")
        assert sx_g.source_edge_ids == tuple(G.edges())

        sol = prize_collecting_tree(sx_g, prizes={"EGFR": 4.0, "KRAS": 5.0})
        assert sol.objective == pytest.approx(2.5)

        # Standalone export
        fresh = sol.to_networkx()
        assert isinstance(fresh, nx.Graph)
        assert not fresh.is_multigraph()
        assert set(fresh.nodes) == {"EGFR", "GRB2", "KRAS"}
        assert fresh["EGFR"]["GRB2"]["weight"] == pytest.approx(1.0)
        assert fresh["GRB2"]["KRAS"]["weight"] == pytest.approx(1.5)
        assert not fresh.has_edge("EGFR", "KRAS")

        # Subgraph export preserving node, edge, and graph attributes
        sub = sol.to_networkx(G)
        assert isinstance(sub, nx.Graph)
        assert sub.graph["name"] == "signaling"
        assert set(sub.nodes) == {"EGFR", "GRB2", "KRAS"}
        assert sub.nodes["EGFR"]["kind"] == "receptor"
        assert sub["EGFR"]["GRB2"]["evidence"] == "curated"
        assert not sub.has_edge("EGFR", "KRAS")

    def test_multigraph_preserves_selected_parallel_edge_key(self) -> None:
        nx = pytest.importorskip("networkx")

        MG = nx.MultiGraph(source="multi")
        MG.add_edge("u", "v", key="expensive", cost=5.0, label="slow")
        MG.add_edge("u", "v", key="cheap", cost=1.0, label="fast")

        sx_g = Graph.from_networkx(MG, weight="cost")
        assert sx_g.source_edge_ids == (("u", "v", "expensive"), ("u", "v", "cheap"))

        sol = prize_collecting_tree(sx_g, prizes={"u": 10.0, "v": 10.0})
        sub = sol.to_networkx(MG)
        assert isinstance(sub, nx.MultiGraph)
        assert sub.graph["source"] == "multi"
        assert list(sub.edges(keys=True, data=True)) == [
            ("u", "v", "cheap", {"cost": 1.0, "label": "fast"})
        ]

    def test_preserves_singleton_and_forest_components(self) -> None:
        nx = pytest.importorskip("networkx")

        G = nx.Graph()
        G.add_node("solo", tag="high")
        G.add_edge("a", "b", weight=1.0)
        G.add_node("c", tag="isolated")

        sx_g = Graph.from_networkx(G)
        # Single-node tree solution
        sol_single = prize_collecting_tree(sx_g, prizes={"solo": 10.0})
        sub_single = sol_single.to_networkx(G)
        assert list(sub_single.nodes) == ["solo"]
        assert sub_single.nodes["solo"]["tag"] == "high"
        assert sub_single.number_of_edges() == 0

        # Multi-tree forest with a singleton component
        sol_forest = prize_collecting_forest(
            sx_g, prizes={"solo": 10.0, "a": 5.0, "b": 5.0}, num_trees=2
        )
        sub_forest = sol_forest.forest.to_networkx(G)
        assert set(sub_forest.nodes) == {"solo", "a", "b"}
        assert sub_forest.number_of_edges() == 1
        assert nx.number_connected_components(sub_forest) == 2

    def test_weight_and_default_cost_handling(self) -> None:
        nx = pytest.importorskip("networkx")

        G = nx.Graph()
        G.add_edge("a", "b", weight=2.0)
        G.add_edge("b", "c")  # missing weight

        # Uses default_cost for missing weights
        g_default = Graph.from_networkx(G, weight="weight", default_cost=0.5)
        sol = prize_collecting_tree(g_default, prizes={"a": 5.0, "c": 5.0})
        assert sol.objective == pytest.approx(2.5)

        # Requires weight when default_cost=None
        with pytest.raises(KeyError):
            Graph.from_networkx(G, weight="weight", default_cost=None)

        # Uniform cost when weight=None
        g_uniform = Graph.from_networkx(G, weight=None, default_cost=1.25)
        sol_u = prize_collecting_tree(g_uniform, prizes={"a": 5.0, "c": 5.0})
        assert sol_u.objective == pytest.approx(2.5)

        # Standalone export without weight attribute
        fresh_unweighted = sol_u.to_networkx(weight=None)
        assert fresh_unweighted["a"]["b"] == {}

    def test_rejects_directed_and_invalid_inputs(self) -> None:
        nx = pytest.importorskip("networkx")

        DG = nx.DiGraph()
        DG.add_edge("a", "b", weight=1.0)
        MDG = nx.MultiDiGraph()
        MDG.add_edge("a", "b", weight=1.0)

        with pytest.raises(TypeError):
            Graph.from_networkx(DG)
        with pytest.raises(TypeError):
            Graph.from_networkx(MDG)
        with pytest.raises(TypeError):
            Graph.from_networkx([("a", "b", 1.0)])
        with pytest.raises(ValueError):
            Graph.from_networkx(nx.Graph(), weight=None, default_cost=None)
        with pytest.raises(ValueError):
            Graph.from_networkx(nx.Graph(), default_cost=-1.0)

        G_neg = nx.Graph()
        G_neg.add_edge("a", "b", weight=-2.0)
        with pytest.raises(ValueError):
            Graph.from_networkx(G_neg)

        sx_g = Graph.from_edges([("a", "b", 1.0)])
        sol = prize_collecting_tree(sx_g, prizes={"a": 5.0, "b": 5.0})
        with pytest.raises(TypeError):
            sol.to_networkx(DG)
        with pytest.raises(TypeError):
            sol.to_networkx("not_a_graph")


def test_reusable_solver_matches_stateless_for_sparse_dict_and_dense_arrays():
    edges = [
        ("EGFR", "GRB2", 1.2),
        ("GRB2", "SOS1", 0.8),
        ("SOS1", "KRAS", 1.1),
        ("EGFR", "PIK3CA", 2.5),
        ("PIK3CA", "AKT1", 0.9),
        ("KRAS", "RAF1", 3.4),
        ("RAF1", "MEK1", 1.0),
        ("MEK1", "ERK1", 0.7),
    ]
    g = Graph.from_edges(edges, nodes=["ISOLATED"])
    solver = Solver(g)
    assert solver.graph is g

    queries = [
        ({"EGFR": 4.0, "KRAS": 5.0, "AKT1": 3.5}, None, "strong"),
        ({"EGFR": 4.0, "KRAS": 5.0, "AKT1": 3.5}, None, "gw"),
        ({"KRAS": 5.0, "ERK1": 6.0}, "EGFR", "strong"),
        ({}, None, "strong"),
        ({"ISOLATED": 2.0, "EGFR": 3.0}, "ISOLATED", "gw"),
    ]
    for prizes, req, pruning in queries:
        expected = prize_collecting_tree(
            g, prizes=prizes, required_node=req, pruning=pruning
        )
        got = solver.prize_collecting_tree(
            prizes=prizes, required_node=req, pruning=pruning
        )
        assert got.nodes == expected.nodes
        assert got.edges == expected.edges
        assert got.objective == expected.objective

    for num_trees in (1, 2, 3):
        for pruning in ("strong", "gw"):
            p = {"EGFR": 4.0, "ERK1": 5.0, "AKT1": 3.0}
            expected = prize_collecting_forest(
                g, prizes=p, num_trees=num_trees, pruning=pruning
            )
            got = solver.prize_collecting_forest(
                prizes=p, num_trees=num_trees, pruning=pruning
            )
            assert got.nodes == expected.nodes
            assert got.edges == expected.edges
            assert got.num_components == expected.num_components
            assert got.objective == expected.objective

    # Dense array + sparse integer-dict queries on a larger array graph (>64 edges -> lazy path).
    n = 128
    arr_edges = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int64)
    arr_costs = np.linspace(0.5, 2.0, n, dtype=np.float64)
    ga = Graph.from_arrays(arr_edges, edge_costs=arr_costs, num_nodes=n)
    sa = Solver(ga)

    for sparse_dict in [{3: 10.0, 12: 12.0}, {40: 8.0, 44: 9.0, 100: 11.0}, {}]:
        dense = np.zeros(n, dtype=np.float64)
        for k, v in sparse_dict.items():
            dense[k] = v
        exp = prize_collecting_tree(ga, prizes=dense, pruning="strong")
        got_dict = sa.prize_collecting_tree(prizes=sparse_dict, pruning="strong")
        got_arr = sa.prize_collecting_tree(prizes=dense, pruning="strong")
        np.testing.assert_array_equal(got_dict.node_indices, exp.node_indices)
        np.testing.assert_array_equal(got_dict.edge_indices, exp.edge_indices)
        assert got_dict.objective == exp.objective
        np.testing.assert_array_equal(got_arr.node_indices, exp.node_indices)
        np.testing.assert_array_equal(got_arr.edge_indices, exp.edge_indices)
        assert got_arr.objective == exp.objective

    # Error handling and clean recovery on the same Solver.
    with pytest.raises(KeyError):
        solver.prize_collecting_tree(prizes={"UNKNOWN": 1.0})
    with pytest.raises(ValueError):
        solver.prize_collecting_tree(prizes={"EGFR": -1.0})
    with pytest.raises(ValueError):
        sa.prize_collecting_tree(prizes=np.zeros(n + 1, dtype=np.float64))
    with pytest.raises(TypeError):
        Solver("not a graph")  # type: ignore[arg-type]

    recovered = solver.prize_collecting_tree(prizes={"EGFR": 4.0, "KRAS": 5.0})
    ref = prize_collecting_tree(g, prizes={"EGFR": 4.0, "KRAS": 5.0})
    assert recovered.nodes == ref.nodes
    assert recovered.objective == ref.objective


def test_batch_solver_sequential_parallel_and_summary_modes():
    n = 96
    edges = np.array(
        [[i, (i + 1) % n] for i in range(n)] + [[i, (i + 7) % n] for i in range(n)],
        dtype=np.int64,
    )
    costs = np.linspace(0.5, 4.0, len(edges), dtype=np.float64)
    g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=n)

    rng = np.random.Generator(np.random.PCG64(12345))
    q_count = 32
    prize_dicts = []
    prize_mat = np.zeros((q_count, n), dtype=np.float64)
    offsets = [0]
    csr_nodes = []
    csr_vals = []
    for q in range(q_count):
        k = 0 if q == 0 else (4 + (q % 12))
        chosen = rng.choice(n, size=k, replace=False) if k > 0 else np.array([], dtype=np.int64)
        vals = rng.uniform(1.0, 20.0, size=k)
        d = {int(u): float(v) for u, v in zip(chosen.tolist(), vals.tolist())}
        prize_dicts.append(d)
        for u, v in d.items():
            prize_mat[q, u] = v
            csr_nodes.append(u)
            csr_vals.append(v)
        offsets.append(len(csr_nodes))

    expected = [prize_collecting_tree(g, prizes=d, pruning="strong") for d in prize_dicts]

    b1 = BatchSolver(g, workers=1)
    b4 = BatchSolver(g, workers=4)
    assert b1.graph is g
    assert b1.workers == 1
    assert b4.workers == 4

    for b in (b1, b4):
        sols_dict = b.prize_collecting_tree(prizes=prize_dicts, return_solution=True)
        sols_mat = b.prize_collecting_tree(prizes=prize_mat, return_solution=True)
        sols_csr = b.prize_collecting_tree_sparse(
            offsets=offsets, nodes=csr_nodes, prizes=csr_vals, return_solution=True
        )
        sum_dict = b.prize_collecting_tree(prizes=prize_dicts, return_solution=False)
        sum_mat = b.prize_collecting_tree(prizes=prize_mat, return_solution=False)
        sum_csr = b.prize_collecting_tree_sparse(
            offsets=offsets, nodes=csr_nodes, prizes=csr_vals, return_solution=False
        )
        assert isinstance(sum_dict, BatchSummary)
        assert len(sum_dict) == q_count
        assert not sum_dict.objectives.flags.writeable

        for q, exp in enumerate(expected):
            for sol in (sols_dict[q], sols_mat[q], sols_csr[q]):
                np.testing.assert_array_equal(sol.node_indices, exp.node_indices)
                np.testing.assert_array_equal(sol.edge_indices, exp.edge_indices)
                assert sol.objective == exp.objective
            for sm in (sum_dict, sum_mat, sum_csr):
                assert sm.objectives[q] == exp.objective
                assert sm.node_counts[q] == len(exp.node_indices)
                assert sm.edge_counts[q] == len(exp.edge_indices)
                assert sm.component_counts[q] == exp.num_components

    # Forest batch across labeled graph.
    gl = Graph.from_edges([("A", "B", 1.0), ("B", "C", 2.0), ("C", "D", 1.5), ("D", "E", 0.8)])
    bl = BatchSolver(gl, workers=2)
    f_prizes = [{"A": 5.0, "E": 6.0}, {"B": 3.0, "D": 4.0}, {}]
    f_sols = bl.prize_collecting_forest(prizes=f_prizes, num_trees=2, pruning="gw")
    f_sum = bl.prize_collecting_forest(
        prizes=f_prizes, num_trees=2, pruning="gw", return_solution=False
    )
    for q, p in enumerate(f_prizes):
        ref = prize_collecting_forest(gl, prizes=p, num_trees=2, pruning="gw")
        assert f_sols[q].nodes == ref.nodes
        assert f_sols[q].objective == ref.objective
        assert f_sum.objectives[q] == ref.objective
        assert f_sum.component_counts[q] == 2

    # Empty batch and validation errors.
    assert bl.prize_collecting_tree(prizes=[], return_solution=True) == []
    assert len(bl.prize_collecting_tree(prizes=[], return_solution=False)) == 0
    with pytest.raises(ValueError):
        BatchSolver(g, workers=0)
    with pytest.raises(KeyError):
        bl.prize_collecting_tree(prizes=[{"NO_SUCH_NODE": 1.0}])
    with pytest.raises(ValueError):
        b4.prize_collecting_tree(prizes=np.zeros((2, n + 1), dtype=np.float64))


def test_batch_solver_deterministic_lowest_index_error() -> None:
    """BatchSolver must always report the lowest-index failing query regardless of workers."""
    n = 80
    edges = np.array(
        [[i, (i + 1) % n] for i in range(n)] + [[i, (i * 7 + 3) % n] for i in range(n)],
        dtype=np.int64,
    )
    costs = np.array(
        [0.75 + i * 0.013 for i in range(n)] + [1.5 + ((i * 5) % 17) * 0.21 for i in range(n)],
        dtype=np.float64,
    )
    g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=n)

    q_count = 64
    offsets = [0]
    nodes = []
    vals = []
    for q in range(q_count):
        if q == 0:
            for u in range(n):
                nodes.append(u)
                vals.append(3.0 + (u % 11) * 0.37)
        elif q == 1:
            nodes.append(0)
            vals.append(-1.0)
        elif q == 2:
            nodes.append(1)
            vals.append(float("nan"))
        else:
            nodes.append(q % n)
            vals.append(2.0)
        offsets.append(len(nodes))

    off_arr = np.asarray(offsets, dtype=np.int64)
    node_arr = np.asarray(nodes, dtype=np.int64)
    val_arr = np.asarray(vals, dtype=np.float64)

    for workers in (1, 2, 4, 8):
        bs = BatchSolver(g, workers=workers)
        for _ in range(5):
            with pytest.raises(ValueError, match=r"query 1 failed"):
                bs.prize_collecting_tree_sparse(
                    offsets=off_arr,
                    nodes=node_arr,
                    prizes=val_arr,
                    return_solution=False,
                )


def test_steiner_tree_labeled_solver_batch_and_networkx_parity() -> None:
    nx = pytest.importorskip("networkx")

    nx_g = nx.Graph()
    nx_g.add_weighted_edges_from(
        [
            ("A", "X", 2.0),
            ("B", "X", 1.0),
            ("C", "X", 1.0),
            ("A", "B", 5.0),
            ("C", "D", 2.5),
            ("B", "D", 4.0),
        ]
    )
    nx_g.add_node("ISOLATED")

    g = Graph.from_networkx(nx_g)
    sol = steiner_tree(g, terminals=["A", "B", "C"])
    assert set(sol.nodes) == {"A", "B", "C", "X"}
    assert sol.num_components == 1
    assert sol.objective == pytest.approx(4.0)

    sub = sol.to_networkx(nx_g)
    assert set(sub.nodes) == {"A", "B", "C", "X"}
    assert nx.is_tree(sub)

    nx_ref = nx.algorithms.approximation.steiner_tree(
        nx_g.subgraph(["A", "B", "C", "D", "X"]),
        ["A", "B", "C"],
        weight="weight",
        method="mehlhorn",
    )
    nx_cost = sum(d["weight"] for _, _, d in nx_ref.edges(data=True))
    assert sol.objective == pytest.approx(nx_cost)

    # Single terminal and duplicates.
    single = steiner_tree(g, terminals=["ISOLATED", "ISOLATED"])
    assert single.nodes == ("ISOLATED",)
    assert single.edges == ()
    assert single.objective == 0.0

    # Reusable Solver and parallel BatchSolver match one-shot bit-for-bit.
    queries = [["A", "B", "C"], ["A", "D"], ["C"], ["A", "B", "C", "D"]]
    solver = Solver(g)
    b1 = BatchSolver(g, workers=1)
    b4 = BatchSolver(g, workers=4)

    sols1 = b1.steiner_tree(terminals=queries)
    sols4 = b4.steiner_tree(terminals=queries)
    summary4 = b4.steiner_tree(terminals=queries, return_solution=False)

    assert len(summary4) == len(queries)
    for i, q in enumerate(queries):
        exp = solver.steiner_tree(terminals=q)
        for got in (sols1[i], sols4[i]):
            assert np.array_equal(got.node_indices, exp.node_indices)
            assert np.array_equal(got.edge_indices, exp.edge_indices)
            assert got.objective == exp.objective
        assert summary4.objectives[i] == exp.objective
        assert summary4.node_counts[i] == len(exp.node_indices)
        assert summary4.edge_counts[i] == len(exp.edge_indices)
        assert summary4.component_counts[i] == 1

    # Validation errors.
    with pytest.raises(ValueError):
        steiner_tree(g, terminals=[])
    with pytest.raises(ValueError, match="connected"):
        steiner_tree(g, terminals=["A", "ISOLATED"])
    with pytest.raises(KeyError):
        steiner_tree(g, terminals=["A", "UNKNOWN"])


def test_multi_source_distances_voronoi_and_cutoff() -> None:
    g = Graph.from_edges(
        [("A", "B", 1.0), ("B", "C", 2.0), ("C", "D", 1.0)],
        nodes=["A", "B", "C", "D", "Z"],
    )
    dists, nearest = multi_source_distances(g, sources=["A", "D"])
    assert not dists.flags.writeable
    assert not nearest.flags.writeable
    assert np.allclose(dists[:4], [0.0, 1.0, 1.0, 0.0])
    assert np.isinf(dists[4])
    assert list(nearest) == [0, 0, 3, 3, -1]

    # Reusable Solver matches and respects cutoff + targets.
    solver = Solver(g)
    d_cut, n_cut = solver.multi_source_distances(sources=["A"], cutoff=1.0)
    assert np.allclose(d_cut[:2], [0.0, 1.0])
    assert np.all(np.isinf(d_cut[2:]))
    assert list(n_cut) == [0, 0, -1, -1, -1]

    d_tgt, n_tgt = multi_source_distances(g, sources=["A", "D"], targets=["Z", "C", "B"])
    assert np.isinf(d_tgt[0])
    assert np.allclose(d_tgt[1:], [1.0, 1.0])
    assert list(n_tgt) == [-1, 3, 0]

    d_tgt_s, n_tgt_s = solver.multi_source_distances(
        sources=["A"], targets=["D", "B"], cutoff=1.5
    )
    assert np.isinf(d_tgt_s[0])
    assert d_tgt_s[1] == pytest.approx(1.0)
    assert list(n_tgt_s) == [-1, 0]

    # Audit regressions: irrelevant overflowing path + consistent bool rejection.
    g_big = Graph.from_arrays(
        [[0, 1], [0, 2], [1, 2]],
        edge_costs=[1e308, 1.1e308, 1e308],
        num_nodes=3,
    )
    d_big, n_big = multi_source_distances(g_big, sources=[0])
    assert list(d_big) == [0.0, 1e308, 1.1e308]
    assert list(n_big) == [0, 0, 0]
    d_big_cut, _ = multi_source_distances(g_big, sources=[0], cutoff=1e308)
    assert d_big_cut[0] == 0.0 and d_big_cut[1] == 1e308 and np.isinf(d_big_cut[2])

    with pytest.raises(ValueError):
        steiner_tree(g_big, terminals=[False, 1])
    with pytest.raises(ValueError):
        BatchSolver(g_big).steiner_tree(terminals=[[False, 1]])
    with pytest.raises(ValueError):
        multi_source_distances(g_big, sources=[False])

    with pytest.raises(ValueError):
        multi_source_distances(g, sources=[])
    with pytest.raises(ValueError):
        multi_source_distances(g, sources=["A"], cutoff=-0.5)
    with pytest.raises(KeyError):
        multi_source_distances(g, sources=["NOPE"])


def test_to_networkx_preserves_reserved_attribute_names() -> None:
    nx = pytest.importorskip("networkx")

    # MultiGraph edge attribute literally named "key" (plus reserved kwarg names on nodes/edges).
    mg = nx.MultiGraph()
    mg.add_node("a")
    mg.nodes["a"]["node_for_adding"] = "meta_node"
    mg.add_edge("a", "b", weight=1.0)
    mg.edges["a", "b", 0]["key"] = "metadata"
    mg.edges["a", "b", 0]["u_for_edge"] = "u_meta"
    mg.edges["a", "b", 0]["v_for_edge"] = "v_meta"

    sx_mg = Graph.from_networkx(mg)
    sol_mg = steiner_tree(sx_mg, terminals=["a", "b"])
    sub_mg = sol_mg.to_networkx(mg)
    assert sub_mg.nodes["a"]["node_for_adding"] == "meta_node"
    assert sub_mg.edges["a", "b", 0]["key"] == "metadata"
    assert sub_mg.edges["a", "b", 0]["u_for_edge"] == "u_meta"
    assert sub_mg.edges["a", "b", 0]["v_for_edge"] == "v_meta"

    # Simple Graph with reserved kwarg names on edges and nodes.
    sg = nx.Graph()
    sg.add_node("x")
    sg.nodes["x"]["node_for_adding"] = 123
    sg.add_edge("x", "y", weight=2.0)
    sg.edges["x", "y"]["u_of_edge"] = "u_val"
    sg.edges["x", "y"]["v_of_edge"] = "v_val"

    sx_sg = Graph.from_networkx(sg)
    sol_sg = steiner_tree(sx_sg, terminals=["x", "y"])
    sub_sg = sol_sg.to_networkx(sg)
    assert sub_sg.nodes["x"]["node_for_adding"] == 123
    assert sub_sg.edges["x", "y"]["u_of_edge"] == "u_val"
    assert sub_sg.edges["x", "y"]["v_of_edge"] == "v_val"

    # Fresh Graph without reference graph using a reserved weight attribute name.
    fresh = sol_sg.to_networkx(weight="u_of_edge")
    assert fresh.edges["x", "y"]["u_of_edge"] == pytest.approx(2.0)


def test_strong_pruning_numerical_precision_mixed_magnitudes() -> None:
    g = Graph.from_edges([(0, 1, 0.75)], nodes=range(3))

    for huge in (1e16, 1e20, 1e40, 1e100, 1e300):
        prizes = [0.0, huge, 1.0]
        strong_sol = prize_collecting_tree(g, prizes=prizes, pruning="strong")
        gw_sol = prize_collecting_tree(g, prizes=prizes, pruning="gw")
        assert strong_sol.nodes == (1,)
        assert strong_sol.edges == ()
        assert strong_sol.objective == 1.0
        assert strong_sol.objective <= gw_sol.objective

        # Reusable Solver and BatchSolver (dense and sparse) agree.
        solver = Solver(g)
        s_dense = solver.prize_collecting_tree(prizes=prizes, pruning="strong")
        s_sparse = solver.prize_collecting_tree(prizes={1: huge, 2: 1.0}, pruning="strong")
        assert s_dense.nodes == (1,) and s_dense.objective == 1.0
        assert s_sparse.nodes == (1,) and s_sparse.objective == 1.0

        batch = BatchSolver(g, workers=2)
        b_sols = batch.prize_collecting_tree(prizes=[{1: huge, 2: 1.0}], pruning="strong")
        assert b_sols[0].nodes == (1,) and b_sols[0].objective == 1.0

    # Reversed vertex order yields the same optimal selection.
    g_rev = Graph.from_edges([(1, 0, 0.75)], nodes=range(3))
    sol_rev = prize_collecting_tree(g_rev, prizes=[1e20, 0.0, 1.0], pruning="strong")
    assert sol_rev.nodes == (0,)
    assert sol_rev.objective == 1.0

    # Small positive margin above edge cost is still preserved against a 1e40 prize.
    sol_keep = prize_collecting_tree(g, prizes=[0.76, 1e40, 1.0], pruning="strong")
    assert sol_keep.nodes == (0, 1)
    assert sol_keep.objective == pytest.approx(1.75)


def test_to_networkx_validates_multigraph_source_ids_and_parallel_edges() -> None:
    nx = pytest.importorskip("networkx")

    # Audit reproducer: inconsistent 3-tuple source_edge_ids must not change topology.
    mg = nx.MultiGraph()
    mg.add_edge("a", "b", key=0, weight=1.0, tag="ab")
    mg.add_edge("c", "d", key=0, weight=1.0, tag="cd")

    g_bad = Graph.from_edges([("a", "b", 1.0)], source_edge_ids=[("c", "d", 0)])
    sol_bad = prize_collecting_tree(g_bad, prizes={"a": 5.0, "b": 5.0})
    with pytest.raises(ValueError, match="does not match selected edge endpoints"):
        sol_bad.to_networkx(mg)

    # Valid reversed endpoints in a 3-tuple source_edge_id work for undirected MultiGraph.
    g_rev = Graph.from_edges([("a", "b", 1.0)], source_edge_ids=[("b", "a", 0)])
    sol_rev = prize_collecting_tree(g_rev, prizes={"a": 5.0, "b": 5.0})
    sub_rev = sol_rev.to_networkx(mg)
    assert set(sub_rev.nodes) == {"a", "b"}
    assert list(sub_rev.edges(keys=True, data=True)) == [
        ("a", "b", 0, {"weight": 1.0, "tag": "ab"})
    ]

    # Matching endpoints with missing key in MultiGraph raises KeyError.
    g_missing_key = Graph.from_edges([("a", "b", 1.0)], source_edge_ids=[("a", "b", "nope")])
    sol_missing_key = prize_collecting_tree(g_missing_key, prizes={"a": 5.0, "b": 5.0})
    with pytest.raises(KeyError):
        sol_missing_key.to_networkx(mg)

    # Parallel edges without source_edge_ids: unique matching weight succeeds.
    mg_par = nx.MultiGraph()
    mg_par.add_edge("a", "b", key="slow", weight=5.0, tag="slow")
    mg_par.add_edge("a", "b", key="fast", weight=1.0, tag="fast")
    g_plain = Graph.from_edges([("a", "b", 5.0), ("a", "b", 1.0)])
    sol_plain = prize_collecting_tree(g_plain, prizes={"a": 5.0, "b": 5.0})
    sub_plain = sol_plain.to_networkx(mg_par)
    assert list(sub_plain.edges(keys=True, data=True)) == [
        ("a", "b", "fast", {"weight": 1.0, "tag": "fast"})
    ]

    # Non-3-tuple custom source_edge_ids also copy original attributes cleanly when unambiguous.
    g_custom = Graph.from_edges(
        [("a", "b", 5.0), ("a", "b", 1.0)], source_edge_ids=["e0", "e1"]
    )
    sol_custom = prize_collecting_tree(g_custom, prizes={"a": 5.0, "b": 5.0})
    sub_custom = sol_custom.to_networkx(mg_par)
    assert list(sub_custom.edges(keys=True, data=True)) == [
        ("a", "b", "fast", {"weight": 1.0, "tag": "fast"})
    ]

    # Unmatched weight among parallel edges raises ValueError (no silent first-edge fallback).
    g_unmatched = Graph.from_edges([("a", "b", 2.0)])
    sol_unmatched = prize_collecting_tree(g_unmatched, prizes={"a": 5.0, "b": 5.0})
    with pytest.raises(ValueError, match="no parallel edge"):
        sol_unmatched.to_networkx(mg_par)

    # weight=None with parallel edges raises ValueError instead of picking arbitrarily.
    with pytest.raises(ValueError, match="cannot disambiguate"):
        sol_plain.to_networkx(mg_par, weight=None)

    # Equal-weight parallel edges without (u, v, key) source_edge_ids raise ValueError.
    mg_tied = nx.MultiGraph()
    mg_tied.add_edge("a", "b", key="k1", weight=1.0, tag="one")
    mg_tied.add_edge("a", "b", key="k2", weight=1.0, tag="two")
    with pytest.raises(ValueError, match="ambiguous parallel edges"):
        sol_plain.to_networkx(mg_tied)

    # Boolean weight must not falsely match numeric cost 1.0.
    mg_bool = nx.MultiGraph()
    mg_bool.add_edge("a", "b", key="b1", weight=True)
    mg_bool.add_edge("a", "b", key="b2", weight=2.0)
    with pytest.raises(ValueError, match="no parallel edge"):
        sol_plain.to_networkx(mg_bool)

    # Single edge between (u, v) in MultiGraph is unambiguous even with weight=None.
    sub_single = sol_unmatched.to_networkx(mg, weight=None)
    assert list(sub_single.edges(keys=True, data=True)) == [
        ("a", "b", 0, {"weight": 1.0, "tag": "ab"})
    ]

    # Identity-aware matching: NaN node object (self != self, but self is self) round-trips.
    nan_node = float("nan")
    mg_nan = nx.MultiGraph()
    mg_nan.add_edge(nan_node, "b", key="k", weight=1.0, tag="nan_edge")
    g_nan = Graph.from_networkx(mg_nan)
    sol_nan = prize_collecting_tree(g_nan, prizes={nan_node: 5.0, "b": 5.0})
    sub_nan = sol_nan.to_networkx(mg_nan)
    assert len(sub_nan.edges) == 1
    assert sub_nan.edges[nan_node, "b", "k"]["tag"] == "nan_edge"


def test_graph_from_edges_rejects_none_vertex_labels() -> None:
    with pytest.raises(ValueError, match="None cannot be a vertex label"):
        Graph.from_edges([(None, "a", 10.0)])
    with pytest.raises(ValueError, match="None cannot be a vertex label"):
        Graph.from_edges([("a", None, 10.0)])
    with pytest.raises(ValueError, match="None cannot be a vertex label"):
        Graph.from_edges([], nodes=[None, "a"])
    # Tuple labels containing None remain valid hashable non-None labels.
    g_tup = Graph.from_edges([((None, 0), "a", 1.0)])
    sol = prize_collecting_tree(g_tup, prizes={"a": 1.0}, required_node=(None, 0))
    assert (None, 0) in sol.nodes


def test_batch_solver_accepts_arbitrary_mapping_sequences() -> None:
    from collections import UserDict, UserList
    from collections.abc import Sequence
    from types import MappingProxyType

    class CustomSequence(Sequence):
        def __init__(self, items):
            self._items = tuple(items)

        def __getitem__(self, idx):
            return self._items[idx]

        def __len__(self):
            return len(self._items)

    g = Graph.from_edges([("a", "b", 1.0), ("b", "c", 1.5)])
    batch = BatchSolver(g, workers=2)

    # Audit reproducer: UserList of mappings (and MappingProxyType / UserDict / custom Sequence).
    ul = UserList([{"a": 4.0, "c": 5.0}, UserDict({"a": 1.0})])
    tree_sols = batch.prize_collecting_tree(prizes=ul)
    assert len(tree_sols) == 2
    assert tree_sols[0].objective == pytest.approx(2.5)
    assert tree_sols[1].nodes == ("a",)

    cs = CustomSequence([MappingProxyType({"a": 4.0, "b": 4.0, "c": 4.0})])
    forest_sols = batch.prize_collecting_forest(prizes=cs, num_trees=2)
    assert len(forest_sols) == 1
    assert forest_sols[0].num_components == 2

    # Empty custom Sequence returns empty batch; empty str/bytes must NOT be treated as mapping batch.
    assert batch.prize_collecting_tree(prizes=UserList([])) == []
    with pytest.raises(ValueError):
        batch.prize_collecting_tree(prizes="")
    with pytest.raises(ValueError):
        batch.prize_collecting_tree(prizes=b"")

    # 2D numeric UserList still routes to dense array conversion.
    dense_ul = UserList([[4.0, 0.0, 5.0], [1.0, 0.0, 0.0]])
    dense_sols = batch.prize_collecting_tree(prizes=dense_ul)
    assert dense_sols[0].objective == pytest.approx(2.5)
    assert dense_sols[1].nodes == ("a",)


def test_one_shot_sparse_mapping_dispatch_parity_and_validation() -> None:
    from types import MappingProxyType

    # Graph large enough (>64 edges) to exercise lazy CSR growth on sparse mappings,
    # plus dense mappings (> n / 4 entries) to exercise the dense fallback branch.
    n = 128
    edges = np.array(
        [[i, (i + 1) % n] for i in range(n)] + [[i, (i + 5) % n] for i in range(n)],
        dtype=np.int64,
    )
    costs = np.linspace(0.5, 3.0, len(edges), dtype=np.float64)
    g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=n)
    solver = Solver(g)

    cases = [
        {},  # empty mapping -> fast exit (sparse)
        {3: 0.0, 17: 0.0},  # all-zero mapping -> fast exit (sparse)
        {4: 10.0},  # single positive prize -> fast exit for unrooted tree (sparse)
        {2: 8.0, 3: 0.0, 7: 11.0, 12: 6.0},  # sparse localized
        {0: 15.0, 31: 12.0, 64: 14.0, 97: 10.0},  # sparse spread
        {i: float((i % 7) + 1) for i in range(0, n, 16)},  # boundary: len * 16 == n (sparse)
        {i: float((i % 7) + 1) for i in range(0, n, 14)},  # above threshold: len * 16 > n (dense)
        {i: float((i % 7) + 1) for i in range(0, n, 3)},  # dense mapping
    ]

    for mapping in cases:
        dense = np.zeros(n, dtype=np.float64)
        for k, v in mapping.items():
            dense[k] = v

        for pruning in ("strong", "gw"):
            for req in (None, 0, 7):
                exp = prize_collecting_tree(
                    g, prizes=dense, required_node=req, pruning=pruning
                )
                got = prize_collecting_tree(
                    g, prizes=mapping, required_node=req, pruning=pruning
                )
                got_proxy = prize_collecting_tree(
                    g,
                    prizes=MappingProxyType(mapping),
                    required_node=req,
                    pruning=pruning,
                )
                got_solver = solver.prize_collecting_tree(
                    prizes=mapping, required_node=req, pruning=pruning
                )
                for sol in (got, got_proxy, got_solver):
                    np.testing.assert_array_equal(sol.node_indices, exp.node_indices)
                    np.testing.assert_array_equal(sol.edge_indices, exp.edge_indices)
                    assert sol.num_components == exp.num_components
                    assert sol.objective == exp.objective

            for num_trees in (1, 2, 4):
                exp_f = prize_collecting_forest(
                    g, prizes=dense, num_trees=num_trees, pruning=pruning
                )
                got_f = prize_collecting_forest(
                    g, prizes=mapping, num_trees=num_trees, pruning=pruning
                )
                got_f_proxy = prize_collecting_forest(
                    g,
                    prizes=MappingProxyType(mapping),
                    num_trees=num_trees,
                    pruning=pruning,
                )
                got_f_solver = solver.prize_collecting_forest(
                    prizes=mapping, num_trees=num_trees, pruning=pruning
                )
                for sol in (got_f, got_f_proxy, got_f_solver):
                    np.testing.assert_array_equal(sol.node_indices, exp_f.node_indices)
                    np.testing.assert_array_equal(sol.edge_indices, exp_f.edge_indices)
                    assert sol.num_components == exp_f.num_components
                    assert sol.objective == exp_f.objective

    # Labeled graph parity on sparse branch (num_nodes >= 64 and len(prizes) * 16 <= num_nodes).
    labeled_edges = [(f"n{i}", f"n{(i + 1) % 64}", 1.0 + (i % 4) * 0.5) for i in range(64)]
    gl = Graph.from_edges(labeled_edges)
    l_prizes = {"n2": 7.0, "n5": 9.0, "n6": 0.0}
    assert steinerx._use_one_shot_sparse_mapping(gl, l_prizes)
    l_dense = np.zeros(gl.num_nodes, dtype=np.float64)
    l_dense[2] = 7.0
    l_dense[5] = 9.0
    lt_got = prize_collecting_tree(gl, prizes=l_prizes, required_node="n4")
    lt_exp = prize_collecting_tree(gl, prizes=l_dense, required_node="n4")
    assert lt_got.nodes == lt_exp.nodes
    assert lt_got.edges == lt_exp.edges
    assert lt_got.objective == lt_exp.objective

    lf_got = prize_collecting_forest(gl, prizes=l_prizes, num_trees=2, pruning="gw")
    lf_exp = prize_collecting_forest(gl, prizes=l_dense, num_trees=2, pruning="gw")
    assert lf_got.nodes == lf_exp.nodes
    assert lf_got.edges == lf_exp.edges
    assert lf_got.objective == lf_exp.objective

    # Validation semantics preserved on sparse mapping path.
    with pytest.raises(KeyError):
        prize_collecting_tree(g, prizes={999: 0.0})
    with pytest.raises(KeyError):
        prize_collecting_tree(g, prizes={-1: 1.0})
    with pytest.raises(KeyError):
        prize_collecting_tree(g, prizes={True: 1.0})
    with pytest.raises(KeyError):
        prize_collecting_tree(gl, prizes={"missing": 0.0})
    with pytest.raises(ValueError):
        prize_collecting_tree(g, prizes={0: -0.5})
    with pytest.raises(ValueError):
        prize_collecting_tree(g, prizes={0: math.nan})
    with pytest.raises(ValueError):
        prize_collecting_tree(g, prizes={0: math.inf})
    with pytest.raises(ValueError):
        prize_collecting_tree(g, prizes={0: True})
    with pytest.raises(KeyError):
        prize_collecting_tree(g, prizes={0: 1.0}, required_node=999)


def test_one_shot_sparse_numpy_array_parity_and_validation() -> None:
    # Non-multiple-of-8 vertex count exercises both 8-wide chunk skipping and tail loop.
    n = 133
    edges = np.array(
        [[i, (i + 1) % n] for i in range(n)] + [[i, (i + 7) % n] for i in range(n)],
        dtype=np.int64,
    )
    costs = np.linspace(0.7, 3.2, len(edges), dtype=np.float64)
    g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=n)
    solver = Solver(g)

    sparse_dict = {0: 9.5, 7: 8.0, 15: 7.25, 132: 11.0}
    sparse_arr = np.full(n, -0.0, dtype=np.float64)
    for k, v in sparse_dict.items():
        sparse_arr[k] = v
    # Non-contiguous view (stride != 1) exercising fallback path.
    strided_buf = np.zeros(2 * n, dtype=np.float64)
    strided_buf[::2] = sparse_arr
    strided_view = strided_buf[::2]

    for pruning in ("strong", "gw"):
        for req in (None, 0, 132):
            exp = prize_collecting_tree(
                g, prizes=sparse_dict, required_node=req, pruning=pruning
            )
            for arr in (sparse_arr, strided_view):
                got_one = prize_collecting_tree(
                    g, prizes=arr, required_node=req, pruning=pruning
                )
                got_reused = solver.prize_collecting_tree(
                    prizes=arr, required_node=req, pruning=pruning
                )
                for sol in (got_one, got_reused):
                    np.testing.assert_array_equal(sol.node_indices, exp.node_indices)
                    np.testing.assert_array_equal(sol.edge_indices, exp.edge_indices)
                    assert sol.objective == exp.objective

        for k in (1, 3):
            exp_f = prize_collecting_forest(
                g, prizes=sparse_dict, num_trees=k, pruning=pruning
            )
            got_f = prize_collecting_forest(
                g, prizes=sparse_arr, num_trees=k, pruning=pruning
            )
            got_f_reused = solver.prize_collecting_forest(
                prizes=sparse_arr, num_trees=k, pruning=pruning
            )
            for sol in (got_f, got_f_reused):
                np.testing.assert_array_equal(sol.node_indices, exp_f.node_indices)
                np.testing.assert_array_equal(sol.edge_indices, exp_f.edge_indices)
                assert sol.objective == exp_f.objective

    # Invalid prizes detected across 8-wide chunks and tail indices.
    for bad_idx in (0, 1, 7, 8, 15, 127, 128, 132):
        for bad_val in (-0.25, math.nan, math.inf):
            bad = np.zeros(n, dtype=np.float64)
            bad[bad_idx] = bad_val
            with pytest.raises(ValueError):
                prize_collecting_tree(g, prizes=bad)
            with pytest.raises(ValueError):
                solver.prize_collecting_tree(prizes=bad)

    # Constraint errors retain precedence over invalid prize values on one-shot and Solver.
    bad_vals = np.full(n, math.nan, dtype=np.float64)
    with pytest.raises(ValueError, match="num_trees"):
        prize_collecting_forest(g, prizes=bad_vals, num_trees=0)
    with pytest.raises(ValueError, match="num_trees"):
        solver.prize_collecting_forest(prizes=bad_vals, num_trees=0)
    with pytest.raises(ValueError, match="num_trees"):
        prize_collecting_forest(g, prizes=bad_vals, num_trees=n + 1)
    with pytest.raises(ValueError, match="num_trees"):
        solver.prize_collecting_forest(prizes=bad_vals, num_trees=n + 1)
    # Error ordering: invalid prize value is raised before invalid required_node.
    with pytest.raises(ValueError):
        prize_collecting_tree(g, prizes={0: -1.0}, required_node=999)
    with pytest.raises(ValueError):
        prize_collecting_forest(g, prizes={0: 1.0}, num_trees=0)
    with pytest.raises(ValueError):
        prize_collecting_forest(g, prizes={0: 1.0}, num_trees=n + 1)
    with pytest.raises(OverflowError):
        prize_collecting_tree(g, prizes={0: 1e308, 1: 1e308})

    # Empty graph with empty mapping raises ValueError just like dense input.
    g_empty = Graph.from_arrays([], edge_costs=[], num_nodes=0)
    with pytest.raises(ValueError):
        prize_collecting_tree(g_empty, prizes={})
    with pytest.raises(ValueError):
        prize_collecting_forest(g_empty, prizes={}, num_trees=1)


def test_solver_and_batch_edge_cost_overrides_and_masks():
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3], [1, 3]], dtype=np.int64)
    default_costs = np.array([10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    alt_costs = np.array([1.0, 1.0, 1.0, 8.0, 2.5], dtype=np.float64)
    neg_zero_costs = np.array([-0.0, 1.0, 1.0, 8.0, 2.5], dtype=np.float64)
    pos_zero_costs = np.array([0.0, 1.0, 1.0, 8.0, 2.5], dtype=np.float64)

    g_base = Graph.from_arrays(edges, edge_costs=default_costs, num_nodes=4)
    g_alt = Graph.from_arrays(edges, edge_costs=alt_costs, num_nodes=4)
    g_zero = Graph.from_arrays(edges, edge_costs=pos_zero_costs, num_nodes=4)

    s_base = Solver(g_base)
    s_alt = Solver(g_alt)
    s_zero = Solver(g_zero)

    prizes = np.array([4.0, 0.0, 0.0, 5.0], dtype=np.float64)
    for costs, ref_solver in ((alt_costs, s_alt), (neg_zero_costs, s_zero)):
        got = s_base.prize_collecting_tree(prizes=prizes, edge_costs=costs)
        exp = ref_solver.prize_collecting_tree(prizes=prizes)
        assert np.array_equal(got.node_indices, exp.node_indices)
        assert np.array_equal(got.edge_indices, exp.edge_indices)
        assert got.objective == exp.objective

        got_sp = s_base.prize_collecting_tree(prizes={0: 4.0, 3: 5.0}, edge_costs=costs)
        assert np.array_equal(got_sp.node_indices, exp.node_indices)
        assert got_sp.objective == exp.objective

        got_f = s_base.prize_collecting_forest(
            prizes=prizes, num_trees=2, edge_costs=costs
        )
        exp_f = ref_solver.prize_collecting_forest(prizes=prizes, num_trees=2)
        assert np.array_equal(got_f.node_indices, exp_f.node_indices)
        assert got_f.objective == exp_f.objective

        got_st = s_base.steiner_tree(terminals=[0, 2, 3], edge_costs=costs)
        exp_st = ref_solver.steiner_tree(terminals=[0, 2, 3])
        assert np.array_equal(got_st.node_indices, exp_st.node_indices)
        assert np.array_equal(got_st.edge_indices, exp_st.edge_indices)
        assert got_st.objective == exp_st.objective

        d_got, v_got = s_base.multi_source_distances(sources=[0], edge_costs=costs)
        d_exp, v_exp = ref_solver.multi_source_distances(sources=[0])
        assert np.array_equal(d_got, d_exp)
        assert np.array_equal(v_got, v_exp)

    # BatchSolver: shared (1D) and per-query (2D) edge_costs + BatchMasks
    prize_mat = np.array(
        [
            [4.0, 0.0, 0.0, 5.0],
            [0.0, 3.0, 4.0, 0.0],
            [2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float64,
    )
    per_query_costs = np.array(
        [
            [1.0, 1.0, 1.0, 8.0, 2.5],
            [5.0, 0.5, 5.0, 5.0, 5.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    for workers in (1, 3):
        bs = BatchSolver(g_base, workers=workers)
        sols = bs.prize_collecting_tree(prizes=prize_mat, edge_costs=per_query_costs)
        masks = bs.prize_collecting_tree(
            prizes=prize_mat, edge_costs=per_query_costs, return_masks=True
        )
        assert isinstance(masks, steinerx.BatchMasks)
        assert len(masks) == 3
        assert masks.node_mask.shape == (3, 4)
        assert masks.edge_mask.shape == (3, 5)
        assert masks.node_mask.dtype == np.uint8
        assert masks.edge_mask.dtype == np.uint8
        assert not masks.node_mask.flags.writeable
        assert not masks.edge_mask.flags.writeable
        assert not masks.objectives.flags.writeable
        for q, sol in enumerate(sols):
            assert masks.objectives[q] == sol.objective
            assert masks.component_counts[q] == sol.num_components
            assert np.array_equal(np.flatnonzero(masks.node_mask[q]), sol.node_indices)
            assert np.array_equal(
                np.flatnonzero(masks.edge_mask[q]), np.sort(sol.edge_indices)
            )

        # Shared 1D edge_costs on sparse batch and steiner_tree masks
        st_sols = bs.steiner_tree(
            terminals=[[0, 3], [1, 2], [0, 2, 3]], edge_costs=alt_costs
        )
        st_masks = bs.steiner_tree(
            terminals=[[0, 3], [1, 2], [0, 2, 3]],
            edge_costs=alt_costs,
            return_masks=True,
        )
        assert st_masks.node_mask.shape == (3, 4)
        assert st_masks.edge_mask.shape == (3, 5)
        for q, sol in enumerate(st_sols):
            assert st_masks.objectives[q] == sol.objective
            assert np.array_equal(
                np.flatnonzero(st_masks.node_mask[q]), sol.node_indices
            )

        # Validation errors on bad edge_costs shape or values
        with pytest.raises(ValueError):
            s_base.prize_collecting_tree(prizes=prizes, edge_costs=[1.0, 2.0])
        with pytest.raises(ValueError):
            s_base.prize_collecting_tree(
                prizes=prizes, edge_costs=[1.0, -1.0, 1.0, 1.0, 1.0]
            )
        with pytest.raises(ValueError):
            bs.prize_collecting_tree(
                prizes=prize_mat,
                edge_costs=np.ones((2, 5), dtype=np.float64),
                return_masks=True,
            )
        with pytest.raises(ValueError):
            bs.prize_collecting_tree(
                prizes=prize_mat,
                edge_costs=np.ones((3, 5, 1), dtype=np.float64),
                return_masks=True,
            )

    # Empty batch (B=0) and zero-edge graph (E=0)
    bs_empty = BatchSolver(g_base, workers=2)
    m_empty = bs_empty.prize_collecting_tree(
        prizes=np.empty((0, 4), dtype=np.float64), return_masks=True
    )
    assert len(m_empty) == 0
    assert m_empty.node_mask.shape == (0, 4)
    assert m_empty.edge_mask.shape == (0, 5)

    g_no_edges = Graph.from_arrays([], edge_costs=[], num_nodes=3)
    bs_e0 = BatchSolver(g_no_edges, workers=2)
    m_e0 = bs_e0.prize_collecting_tree(
        prizes=[[1.0, 5.0, 2.0], [4.0, 0.0, 1.0]],
        edge_costs=[],
        return_masks=True,
    )
    assert m_e0.node_mask.shape == (2, 3)
    assert m_e0.edge_mask.shape == (2, 0)
    assert np.array_equal(m_e0.node_mask, [[0, 1, 0], [1, 0, 0]])


def test_overridden_edge_costs_propagated_to_edges_and_exports() -> None:
    g = Graph.from_edges(
        [("a", "b", 10.0), ("b", "c", 10.0), ("a", "c", 1.0)],
    )
    solver = Solver(g)

    # Override edge costs so path a-b-c (0.5 + -0.0 = 0.5) beats direct a-c (20.0).
    mutable_costs = np.array([0.5, -0.0, 20.0], dtype=np.float64)
    sol_st = solver.steiner_tree(terminals=["a", "c"], edge_costs=mutable_costs)
    sol_pcst = solver.prize_collecting_tree(
        prizes={"a": 5.0, "c": 5.0}, edge_costs=mutable_costs
    )
    sol_pcsf = solver.prize_collecting_forest(
        prizes={"a": 5.0, "c": 5.0}, num_trees=1, edge_costs=mutable_costs
    )

    # Mutate caller's array after solve to verify snapshot immutability.
    mutable_costs[:] = 999.0

    for sol in (sol_st, sol_pcst, sol_pcsf):
        edges = sol.edges
        assert len(edges) == 2
        edge_map = {frozenset((u, v)): cost for u, v, cost in edges}
        assert edge_map == {frozenset(("a", "b")): 0.5, frozenset(("b", "c")): 0.0}
        # -0.0 must be canonicalized to +0.0.
        assert math.copysign(1.0, edge_map[frozenset(("b", "c"))]) > 0.0
        assert sum(c for _, _, c in edges) == pytest.approx(sol.objective)

    # BatchSolver shared 1D and per-query 2D edge_costs
    bs = BatchSolver(g, workers=2)
    per_query = np.array(
        [
            [0.5, 0.25, 20.0],  # selects a-b (0.5), b-c (0.25) -> 0.75
            [20.0, 20.0, 1.5],  # selects a-c (1.5) -> 1.5
        ],
        dtype=np.float64,
    )
    batch_sols = bs.steiner_tree(
        terminals=[["a", "c"], ["a", "c"]], edge_costs=per_query
    )
    per_query[:] = 888.0
    assert sum(c for _, _, c in batch_sols[0].edges) == pytest.approx(0.75)
    assert sum(c for _, _, c in batch_sols[1].edges) == pytest.approx(1.5)
    assert batch_sols[1].edges == (("a", "c", 1.5),)

    shared = np.array([0.25, 0.25, 50.0], dtype=np.float64)
    shared_sols = bs.prize_collecting_tree(
        prizes=[{"a": 4.0, "c": 4.0}, {"a": 3.0, "c": 3.0}], edge_costs=shared
    )
    shared[:] = 777.0
    for sol in shared_sols:
        assert sum(c for _, _, c in sol.edges) == pytest.approx(0.5)

    # Contradictory (return_solution=False, return_masks=True) must raise ValueError
    with pytest.raises(ValueError, match="return_masks=True"):
        bs.prize_collecting_tree(
            prizes=[{"a": 1.0}], return_solution=False, return_masks=True
        )
    with pytest.raises(ValueError, match="return_masks=True"):
        bs.prize_collecting_forest(
            prizes=[{"a": 1.0}], num_trees=1, return_solution=False, return_masks=True
        )
    with pytest.raises(ValueError, match="return_masks=True"):
        bs.steiner_tree(terminals=[["a"]], return_solution=False, return_masks=True)

    # Verify to_networkx() and to_rustworkx() (graph=None) reflect overridden costs
    nx = pytest.importorskip("networkx")
    nx_g = sol_st.to_networkx()
    assert isinstance(nx_g, nx.Graph)
    assert nx_g.edges["a", "b"]["weight"] == 0.5
    assert nx_g.edges["b", "c"]["weight"] == 0.0
    assert math.copysign(1.0, nx_g.edges["b", "c"]["weight"]) > 0.0

    rx = pytest.importorskip("rustworkx")
    rx_g = sol_st.to_rustworkx()
    assert isinstance(rx_g, rx.PyGraph)
    rx_edge_map = {
        frozenset((rx_g[u], rx_g[v])): w for u, v, w in rx_g.weighted_edge_list()
    }
    assert rx_edge_map == {frozenset(("a", "b")): 0.5, frozenset(("b", "c")): 0.0}
    assert math.copysign(1.0, rx_edge_map[frozenset(("b", "c"))]) > 0.0


def test_graph_degree_accessors() -> None:
    g = Graph.from_edges(
        [("a", "b", 1.0), ("a", "b", 2.0), ("b", "c", 1.5), ("c", "c", 0.5)],
        nodes=["iso", "a", "b", "c"],
    )
    assert g.degree("iso") == 0
    assert g.degree("a") == 2
    assert g.degree("b") == 3
    assert g.degree("c") == 1  # self-loop excluded

    degs = g.degrees
    assert degs.dtype == np.int64
    assert not degs.flags.writeable
    assert np.array_equal(degs, [0, 2, 3, 1])
    assert g.degrees is degs  # cached immutable array

    with pytest.raises(KeyError):
        g.degree("missing")
    with pytest.raises(KeyError):
        g.degree(None)

    g_arr = Graph.from_arrays(
        [[0, 1], [1, 2], [2, 2]], edge_costs=[1.0, 2.0, 0.0], num_nodes=4
    )
    assert g_arr.degree(0) == 1
    assert g_arr.degree(1) == 2
    assert g_arr.degree(2) == 1
    assert g_arr.degree(3) == 0
    assert np.array_equal(g_arr.degrees, [1, 2, 1, 0])
    with pytest.raises(KeyError):
        g_arr.degree(4)
    with pytest.raises(KeyError):
        g_arr.degree(-1)


def test_batch_solver_return_counts() -> None:
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3], [1, 3]], dtype=np.int64)
    base_costs = np.array([1.0, 1.0, 1.0, 5.0, 2.0], dtype=np.float64)
    g = Graph.from_arrays(edges, edge_costs=base_costs, num_nodes=4)

    prize_mat = np.array(
        [
            [5.0, 0.0, 5.0, 0.0],
            [0.0, 4.0, 0.0, 4.0],
            [3.0, 3.0, 3.0, 3.0],
        ],
        dtype=np.float64,
    )
    prize_dicts = [
        {0: 5.0, 2: 5.0},
        {1: 4.0, 3: 4.0},
        {0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0},
    ]
    per_query_costs = np.array(
        [
            [1.0, 1.0, 1.0, 5.0, 2.0],
            [5.0, 5.0, 5.0, 0.5, 0.25],
            [0.5, 0.5, 0.5, 0.25, 4.0],
        ],
        dtype=np.float64,
    )
    shared_costs = np.array([2.0, 0.5, 0.5, 1.0, 3.0], dtype=np.float64)

    for workers in (1, 2):
        bs = BatchSolver(g, workers=workers)

        # Dense + mapping + CSR sparse trees
        m_tree = bs.prize_collecting_tree(
            prizes=prize_mat, edge_costs=per_query_costs, return_masks=True
        )
        c_tree_dn = bs.prize_collecting_tree(
            prizes=prize_mat, edge_costs=per_query_costs, return_counts=True
        )
        c_tree_map = bs.prize_collecting_tree(
            prizes=prize_dicts, edge_costs=per_query_costs, return_counts=True
        )
        c_tree_sp = bs.prize_collecting_tree_sparse(
            offsets=[0, 2, 4, 8],
            nodes=[0, 2, 1, 3, 0, 1, 2, 3],
            prizes=[5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0],
            edge_costs=per_query_costs,
            return_counts=True,
        )
        assert isinstance(c_tree_dn, steinerx.BatchCounts)
        for c in (c_tree_dn, c_tree_map, c_tree_sp):
            assert len(c) == 3
            assert c.node_counts.dtype == np.uint32
            assert c.edge_counts.dtype == np.uint32
            assert not c.node_counts.flags.writeable
            assert not c.edge_counts.flags.writeable
            assert np.array_equal(c.node_counts, m_tree.node_mask.sum(axis=0))
            assert np.array_equal(c.edge_counts, m_tree.edge_mask.sum(axis=0))
            assert np.array_equal(c.objectives, m_tree.objectives)
            assert np.array_equal(c.component_counts, m_tree.component_counts)

        # Dense + sparse forests with shared edge costs
        m_forest = bs.prize_collecting_forest(
            prizes=prize_mat,
            num_trees=2,
            pruning="gw",
            edge_costs=shared_costs,
            return_masks=True,
        )
        c_forest_dn = bs.prize_collecting_forest(
            prizes=prize_mat,
            num_trees=2,
            pruning="gw",
            edge_costs=shared_costs,
            return_counts=True,
        )
        c_forest_sp = bs.prize_collecting_forest_sparse(
            offsets=[0, 2, 4, 8],
            nodes=[0, 2, 1, 3, 0, 1, 2, 3],
            prizes=[5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0],
            num_trees=2,
            pruning="gw",
            edge_costs=shared_costs,
            return_counts=True,
        )
        for c in (c_forest_dn, c_forest_sp):
            assert np.array_equal(c.node_counts, m_forest.node_mask.sum(axis=0))
            assert np.array_equal(c.edge_counts, m_forest.edge_mask.sum(axis=0))
            assert np.array_equal(c.objectives, m_forest.objectives)
            assert np.array_equal(c.component_counts, m_forest.component_counts)

        # Mandatory-terminal Steiner trees (list + CSR sparse)
        m_st = bs.steiner_tree(
            terminals=[[0, 2], [1, 3], [0, 2, 3]],
            edge_costs=per_query_costs,
            return_masks=True,
        )
        c_st = bs.steiner_tree(
            terminals=[[0, 2], [1, 3], [0, 2, 3]],
            edge_costs=per_query_costs,
            return_counts=True,
        )
        c_st_sp = bs.steiner_tree_sparse(
            offsets=[0, 2, 4, 7],
            terminals=[0, 2, 1, 3, 0, 2, 3],
            edge_costs=per_query_costs,
            return_counts=True,
        )
        for c in (c_st, c_st_sp):
            assert np.array_equal(c.node_counts, m_st.node_mask.sum(axis=0))
            assert np.array_equal(c.edge_counts, m_st.edge_mask.sum(axis=0))
            assert np.array_equal(c.objectives, m_st.objectives)

        # Empty batch
        c_empty = bs.prize_collecting_tree(
            prizes=np.empty((0, 4), dtype=np.float64), return_counts=True
        )
        assert len(c_empty) == 0
        assert np.array_equal(c_empty.node_counts, np.zeros(4, dtype=np.uint32))
        assert np.array_equal(c_empty.edge_counts, np.zeros(5, dtype=np.uint32))
        assert c_empty.objectives.shape == (0,)

        # Contradictory return mode combinations raise ValueError
        with pytest.raises(ValueError, match="return_counts=True"):
            bs.prize_collecting_tree(
                prizes=prize_dicts, return_masks=True, return_counts=True
            )
        with pytest.raises(ValueError, match="return_counts=True"):
            bs.prize_collecting_tree(
                prizes=prize_dicts, return_solution=False, return_counts=True
            )
        with pytest.raises(ValueError, match="return_counts=True"):
            bs.prize_collecting_forest(
                prizes=prize_dicts,
                num_trees=1,
                return_solution=False,
                return_counts=True,
            )
        with pytest.raises(ValueError, match="return_counts=True"):
            bs.steiner_tree(
                terminals=[[0, 1]], return_masks=True, return_counts=True
            )

    # Zero-edge graph
    g_e0 = Graph.from_arrays([], edge_costs=[], num_nodes=3)
    bs_e0 = BatchSolver(g_e0, workers=2)
    c_e0 = bs_e0.prize_collecting_tree(
        prizes=[[1.0, 5.0, 2.0], [4.0, 0.0, 1.0]],
        edge_costs=[],
        return_counts=True,
    )
    assert np.array_equal(c_e0.node_counts, [1, 1, 0])
    assert c_e0.edge_counts.shape == (0,)
    assert np.array_equal(c_e0.objectives, [3.0, 1.0])
