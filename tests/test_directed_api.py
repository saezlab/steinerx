"""Tests for directed Steiner arborescence API, adapters, batches, and experimental stages."""

from __future__ import annotations

import numpy as np
import pytest

import steinerx
from steinerx import (
    Arborescence,
    DiBatchSolver,
    DiGraph,
    DiSolver,
    DirectedBatchSummary,
    DirectedSolution,
    Graph,
    InfeasibleError,
    multi_source_distances,
    prize_collecting_arborescence,
    steiner_arborescence,
)
from steinerx.experimental import (
    DirectedProblem,
    DualAscentResult,
    directed_strong_prune,
    dual_ascent,
    extract_arborescence,
    score_directed,
)


def test_digraph_constructors_and_from_undirected():
    dg = DiGraph.from_edges(
        [("r", "k1", 1.0), ("k1", "tf1", 2.0), ("k1", "tf2", 1.5), ("r", "r", 0.0)],
        nodes=["r", "k1", "tf1", "tf2", "iso"],
    )
    assert dg.num_nodes == 5
    assert dg.num_edges == 4
    assert dg.out_degree("r") == 1  # self-loop excluded from CSR
    assert dg.in_degree("r") == 0
    assert dg.out_degree("k1") == 2
    assert dg.in_degree("tf1") == 1
    assert dg.out_degree("iso") == 0

    # from_arrays
    dg_arr = DiGraph.from_arrays(
        np.array([[0, 1], [1, 2]], dtype=np.int64),
        edge_costs=np.array([1.0, 2.5], dtype=np.float64),
        num_nodes=4,
    )
    assert dg_arr.num_nodes == 4
    assert dg_arr.num_edges == 2

    # from_undirected preserves labels and source_edge_ids
    ug = Graph.from_edges(
        [("a", "b", 1.5), ("b", "c", 2.0)],
        nodes=["a", "b", "c", "iso"],
        source_edge_ids=["e0", "e1"],
    )
    expanded = DiGraph.from_undirected(ug)
    assert expanded.num_nodes == 4
    assert expanded.num_edges == 4
    assert tuple(expanded.node_labels) == ("a", "b", "c", "iso")
    assert expanded.source_edge_ids == ("e0", "e0", "e1", "e1")


def test_high_level_directed_solvers_and_polymorphic_distances():
    digraph = DiGraph.from_edges(
        [
            ("receptor", "kinase_1", 5.0),
            ("kinase_1", "kinase_2", 5.0),
            ("kinase_2", "tf_1", 1.0),
            ("kinase_2", "tf_2", 1.0),
        ]
    )
    prizes = {"tf_1": 5.0, "tf_2": 4.0}

    # Fixed root
    sol_fixed = prize_collecting_arborescence(
        digraph, prizes=prizes, root="kinase_2"
    )
    assert isinstance(sol_fixed, DirectedSolution)
    assert sol_fixed.root == "kinase_2"
    assert sol_fixed.orientation == "out"
    assert sol_fixed.objective == pytest.approx(2.0)
    assert sol_fixed.dual_bound == pytest.approx(2.0)
    assert set(sol_fixed.nodes) == {"kinase_2", "tf_1", "tf_2"}
    assert not sol_fixed.node_indices.flags.writeable
    assert not sol_fixed.edge_indices.flags.writeable

    # Unrooted over entire graph selects deepest branching LCA kinase_2 (not receptor)
    sol_any = prize_collecting_arborescence(digraph, prizes=prizes, top_k_roots=64)
    assert sol_any.root == "kinase_2"
    assert sol_any.objective == pytest.approx(2.0)
    assert sol_any.dual_bound is None

    # Mandatory terminals exact |T| == 2 unrooted & candidate roots
    sol_st_any = steiner_arborescence(digraph, terminals=["tf_1", "tf_2"])
    assert sol_st_any.root == "kinase_2"
    assert sol_st_any.objective == pytest.approx(2.0)
    assert sol_st_any.dual_bound == pytest.approx(2.0)

    sol_st_cand = steiner_arborescence(
        digraph,
        terminals=["tf_1", "tf_2"],
        candidate_roots=["receptor", "kinase_1"],
    )
    assert sol_st_cand.root == "kinase_1"
    assert sol_st_cand.objective == pytest.approx(7.0)
    assert sol_st_cand.dual_bound == pytest.approx(7.0)

    # Polymorphic multi_source_distances
    dists_out, nearest_out = multi_source_distances(digraph, sources=["receptor"])
    assert dists_out.tolist() == [0.0, 5.0, 10.0, 11.0, 11.0]
    assert nearest_out.tolist() == [0, 0, 0, 0, 0]

    dists_in, nearest_in = multi_source_distances(
        digraph, sources=["tf_1"], orientation="in"
    )
    assert dists_in.tolist() == [11.0, 6.0, 1.0, 0.0, float("inf")]
    assert nearest_in[4] == -1

    # Passing orientation on undirected Graph raises ValueError
    ug = Graph.from_edges([("a", "b", 1.0)])
    with pytest.raises(ValueError, match="orientation"):
        multi_source_distances(ug, sources=["a"], orientation="out")


def test_exception_mapping_infeasible_and_overflow():
    assert issubclass(InfeasibleError, ValueError)
    assert "InfeasibleError" in steinerx.__all__

    dg = DiGraph.from_edges([("a", "b", 1.0), ("c", "d", 1.0)])
    with pytest.raises(InfeasibleError):
        steiner_arborescence(dg, terminals=["d"], root="a")
    with pytest.raises(InfeasibleError):
        prize_collecting_arborescence(dg, prizes=None, required_terminals=["b", "d"])
    with pytest.raises(ValueError, match="mutually exclusive"):
        prize_collecting_arborescence(dg, prizes={}, root="a", candidate_roots=["a"])
    with pytest.raises(KeyError):
        steiner_arborescence(dg, terminals=["missing"], root="a")

    # OverflowError on f64::MAX + f64::MAX
    fmax = float(np.finfo(np.float64).max)
    dg_ov = DiGraph.from_arrays(
        np.array([[0, 1], [0, 2]], dtype=np.int64),
        edge_costs=np.array([fmax, fmax], dtype=np.float64),
        num_nodes=3,
    )
    with pytest.raises(OverflowError):
        steiner_arborescence(dg_ov, terminals=[1, 2], root=0)

    # Batch InfeasibleError and OverflowError propagation
    batch = DiBatchSolver(dg, workers=2)
    with pytest.raises(InfeasibleError):
        batch.steiner_arborescence(terminals=[["b"], ["d"]], root="a")

    batch_ov = DiBatchSolver(dg_ov, workers=2)
    with pytest.raises(OverflowError):
        batch_ov.steiner_arborescence(terminals=[[1, 2]], root=0)


def test_di_solver_and_di_batch_solver_sparse_dense_and_summaries():
    dg = DiGraph.from_arrays(
        np.array([[0, 1], [1, 2], [1, 3], [0, 2]], dtype=np.int64),
        edge_costs=np.array([1.0, 1.5, 2.0, 4.0], dtype=np.float64),
        num_nodes=4,
    )
    solver = DiSolver(dg)
    s1 = solver.prize_collecting_arborescence(prizes={2: 5.0, 3: 4.0}, root=0)
    s2 = solver.prize_collecting_arborescence(
        prizes=np.array([0.0, 0.0, 5.0, 4.0]), root=0
    )
    assert s1.objective == pytest.approx(s2.objective)
    assert s1.node_indices.tolist() == s2.node_indices.tolist()

    d, n = solver.multi_source_distances(sources=[0], targets=[2, 3])
    assert d.tolist() == [2.5, 3.0]
    assert n.tolist() == [0, 0]

    # Batch: mappings, dense 2D matrix, CSR sparse, terminals, summaries
    prize_dicts = [{2: 5.0, 3: 4.0}, {1: 3.0, 2: 4.0}]
    prize_mat = np.array([[0.0, 0.0, 5.0, 4.0], [0.0, 3.0, 4.0, 0.0]])

    batch = DiBatchSolver(dg, workers=2)
    sols_map = batch.prize_collecting_arborescence(prizes=prize_dicts, root=0)
    sols_dense = batch.prize_collecting_arborescence(prizes=prize_mat, root=0)
    sum_dense = batch.prize_collecting_arborescence(
        prizes=prize_mat, root=0, return_solution=False
    )
    assert isinstance(sum_dense, DirectedBatchSummary)
    assert len(sum_dense) == 2
    for q in range(2):
        assert sols_map[q].objective == pytest.approx(sols_dense[q].objective)
        assert sum_dense.objectives[q] == pytest.approx(sols_dense[q].objective)
        assert sum_dense.roots[q] == 0
        assert sum_dense.dual_bounds[q] is not None

    sols_st = batch.steiner_arborescence(terminals=[[2, 3], [1, 2]], root=0)
    assert [s.objective for s in sols_st] == [pytest.approx(4.5), pytest.approx(2.5)]


def test_experimental_composable_directed_pipeline_and_mip_gap_filter():
    # 5-arc shared-hub regression where ReverseSph & Edmonds recover 1.1 vs ShortestPath 2.1
    dg = DiGraph.from_edges(
        [
            ("r", "t1", 1.0),
            ("r", "u", 1.1),
            ("u", "t1", 0.0),
            ("u", "t2", 0.0),
            ("r", "t2", 5.0),
        ]
    )
    prob = DirectedProblem(
        dg, prizes=None, required_terminals=["t1", "t2"], root="r", orientation="out"
    )
    dual = dual_ascent(prob)
    assert isinstance(dual, DualAscentResult)
    assert dual.dual_bound == pytest.approx(1.1)
    assert not dual.reduced_costs.flags.writeable

    for ext in ("reverse_sph", "edmonds"):
        cand = extract_arborescence(dual, problem=prob, extractor=ext)
        assert isinstance(cand, Arborescence)
        pruned = directed_strong_prune(cand, problem=prob)
        obj = score_directed(pruned, problem=prob)
        assert obj == pytest.approx(1.1)
        gap_ub = dual.gap_upper_bound(obj)
        assert gap_ub >= 0.0
        # Optimal arcs survive the certified reduced-cost filter; expensive 5.0 arc is pruned!
        for idx in pruned.edge_indices:
            assert dual.reduced_costs[int(idx)] <= gap_ub
        assert dual.reduced_costs[4] > gap_ub

    # Arborescence.from_indices validation
    manual = Arborescence.from_indices(
        dg, root=0, node_indices=[0, 1, 2, 3], edge_indices=[1, 2, 3], orientation="out"
    )
    assert score_directed(manual, problem=prob) == pytest.approx(1.1)


def test_networkx_directed_adapters_and_strict_antiparallel_validation():
    nx = pytest.importorskip("networkx")

    # DiGraph round-trip
    g = nx.DiGraph(name="signaling")
    g.add_node("r", role="receptor")
    g.add_node("a", role="kinase")
    g.add_node("b", role="tf")
    g.add_edge("r", "a", weight=1.0, kind="activate")
    g.add_edge("a", "b", weight=2.0, kind="phosphorylate")
    g.add_edge("b", "a", weight=0.5, kind="feedback")

    dg = DiGraph.from_networkx(g)
    sol = steiner_arborescence(dg, terminals=["b"], root="r")
    sub = sol.to_networkx(g)
    assert isinstance(sub, nx.DiGraph)
    assert sub.graph["name"] == "signaling"
    assert sub.nodes["r"]["role"] == "receptor"
    assert list(sub.edges(data=True)) == [
        ("r", "a", {"weight": 1.0, "kind": "activate"}),
        ("a", "b", {"weight": 2.0, "kind": "phosphorylate"}),
    ]

    # MultiDiGraph antiparallel 2-cycle: strict ordered endpoint validation!
    mg = nx.MultiDiGraph()
    mg.add_edge("u", "v", key="fwd", weight=1.0, dir="u->v")
    mg.add_edge("v", "u", key="rev", weight=1.0, dir="v->u")

    dmg = DiGraph.from_networkx(mg)
    sol_mg = steiner_arborescence(dmg, terminals=["v"], root="u")
    sub_mg = sol_mg.to_networkx(mg)
    assert isinstance(sub_mg, nx.MultiDiGraph)
    assert list(sub_mg.edges(keys=True, data=True)) == [
        ("u", "v", "fwd", {"weight": 1.0, "dir": "u->v"})
    ]

    # Corrupted source_edge_ids pointing to antiparallel (v, u, 'rev') MUST be rejected!
    bad_dmg = DiGraph.from_edges(
        [("u", "v", 1.0)],
        source_edge_ids=[("v", "u", "rev")],
    )
    bad_sol = steiner_arborescence(bad_dmg, terminals=["v"], root="u")
    with pytest.raises(ValueError, match="directed arc endpoints"):
        bad_sol.to_networkx(mg)

    # Undirected nx.Graph rejected by DiGraph.from_networkx
    with pytest.raises(TypeError, match="DiGraph"):
        DiGraph.from_networkx(nx.Graph([(0, 1)]))


def test_rustworkx_directed_adapters_and_strict_antiparallel_validation():
    rx = pytest.importorskip("rustworkx")

    g = rx.PyDiGraph(attrs={"name": "rx_sig"})
    removed = g.add_node("deleted")
    r = g.add_node("R")
    u = g.add_node("U")
    v = g.add_node("V")
    e_ru = g.add_edge(r, u, 1.0)
    e_uv = g.add_edge(u, v, 2.0)
    e_vu = g.add_edge(v, u, 0.5)
    g.remove_node(removed)

    dg = DiGraph.from_rustworkx(g)
    sol = steiner_arborescence(dg, terminals=[v], root=r)
    sub, node_map = sol.to_rustworkx(g, return_node_map=True)
    assert isinstance(sub, rx.PyDiGraph)
    assert sub.attrs == {"name": "rx_sig"}
    assert set(node_map.values()) == {r, u, v}
    assert sorted(sub.edges()) == [1.0, 2.0]

    # Antiparallel source_edge_id mismatch MUST raise ValueError!
    bad_dg = DiGraph.from_edges(
        [(u, v, 2.0)],
        nodes=[u, v],
        source_edge_ids=[e_vu],  # e_vu is (v -> u), NOT (u -> v)!
    )
    bad_sol = steiner_arborescence(bad_dg, terminals=[v], root=u)
    with pytest.raises(ValueError, match="directed endpoints"):
        bad_sol.to_rustworkx(g)

    # PyGraph rejected by DiGraph.from_rustworkx
    with pytest.raises(TypeError, match="PyDiGraph"):
        DiGraph.from_rustworkx(rx.PyGraph())


def test_digraph_degree_none_and_gap_upper_bound_validation():
    dg = DiGraph.from_edges([("A", "B", 1.0), ("B", "C", 2.0)])
    with pytest.raises(KeyError):
        dg.out_degree(None)
    with pytest.raises(KeyError):
        dg.in_degree(None)

    prob = DirectedProblem(dg, prizes={"C": 5.0}, root="A")
    dual = dual_ascent(prob)
    assert dual.gap_upper_bound(3.0) >= 0.0
    for bad in (True, False, -1.0, float("nan"), float("inf"), "3.0"):
        with pytest.raises(ValueError, match="upper_bound"):
            dual.gap_upper_bound(bad)  # type: ignore[arg-type]


def test_candidates_zero_cost_chain_fast_paths_no_panic_and_tie_break():
    # |T| == 1: zero-cost chain between candidate roots 1 -> 3 -> 2
    dg1 = DiGraph.from_edges([(1, 3, 0.0), (3, 2, 1.0)], nodes=[0, 1, 2, 3])
    sol1 = steiner_arborescence(dg1, terminals=[2], candidate_roots=[1, 3])
    assert sol1.root == 1
    assert sol1.objective == pytest.approx(1.0)
    assert sol1.dual_bound == pytest.approx(1.0)
    assert set(sol1.nodes) == {1, 2, 3}

    # |T| == 2: smallest candidate root tie-break across zero-cost chain
    dg2 = DiGraph.from_edges(
        [(1, 3, 0.0), (3, 2, 1.0), (2, 4, 1.0), (2, 5, 1.0)],
        nodes=[0, 1, 2, 3, 4, 5],
    )
    sol2 = steiner_arborescence(dg2, terminals=[4, 5], candidate_roots=[1, 3])
    assert sol2.root == 1
    assert sol2.objective == pytest.approx(3.0)
    assert sol2.dual_bound == pytest.approx(3.0)
    assert set(sol2.nodes) == {1, 2, 3, 4, 5}


def test_exact_small_terminal_dual_bound_is_floored_below_exact_sum():
    # Binary float sum 0.1 + 0.2 rounds up to 0.30000000000000004, so the
    # certified dual_bound must floor to 0.3 (strictly <= exact rational sum).
    dg = DiGraph.from_edges([(0, 1, 0.1), (1, 2, 0.2)])
    sol = steiner_arborescence(dg, terminals=[2], root=0)
    assert sol.objective == 0.1 + 0.2
    assert sol.dual_bound == 0.3
    assert sol.dual_bound < sol.objective

    dg2 = DiGraph.from_edges([(0, 1, 0.1), (0, 2, 0.2)])
    for kwargs in ({"root": 0}, {}, {"candidate_roots": [0]}):
        sol2 = steiner_arborescence(dg2, terminals=[1, 2], **kwargs)
        assert sol2.objective == 0.1 + 0.2
        assert sol2.dual_bound == 0.3


def test_extractor_best_portfolio_mode_in_python():
    dg = DiGraph.from_edges(
        [
            (0, 1, 2.0),
            (0, 2, 2.5),
            (1, 3, 1.0),
            (2, 3, 0.5),
            (2, 4, 0.5),
            (3, 4, 2.0),
            (1, 5, 3.0),
            (4, 5, 0.2),
        ]
    )
    prizes = {3: 5.0, 4: 5.0, 5: 5.0}
    sol_rev = prize_collecting_arborescence(dg, prizes=prizes, root=0, extractor="reverse_sph")
    sol_edm = prize_collecting_arborescence(dg, prizes=prizes, root=0, extractor="edmonds")
    sol_best = prize_collecting_arborescence(dg, prizes=prizes, root=0, extractor="best")
    assert sol_best.objective == min(sol_rev.objective, sol_edm.objective)
    assert sol_best.dual_bound == sol_rev.dual_bound

    solver_best = DiSolver(dg, extractor="best")
    assert solver_best.prize_collecting_arborescence(prizes=prizes, root=0).objective == sol_best.objective

    batch_best = DiBatchSolver(dg, workers=2, extractor="best")
    out = batch_best.prize_collecting_arborescence(prizes=[prizes, prizes], root=0)
    assert [s.objective for s in out] == [sol_best.objective, sol_best.objective]

    prob = DirectedProblem(dg, prizes=prizes, root=0)
    dual = dual_ascent(prob)
    arb = extract_arborescence(dual, problem=prob, extractor="best")
    assert arb.root == 0
