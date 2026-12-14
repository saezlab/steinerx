"""Tests for optional rustworkx integration."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from steinerx import (
    BatchSolver,
    Forest,
    Graph,
    Solver,
    multi_source_distances,
    prize_collecting_forest,
    prize_collecting_tree,
    steiner_tree,
)


def test_missing_rustworkx_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rustworkx", None)

    with pytest.raises(ImportError, match="pip install rustworkx"):
        Graph.from_rustworkx(object())

    g = Graph.from_edges([("a", "b", 1.0)])
    sol = prize_collecting_tree(g, prizes={"a": 5.0, "b": 5.0})

    with pytest.raises(ImportError, match="pip install rustworkx"):
        sol.to_rustworkx()
    with pytest.raises(ImportError, match="pip install rustworkx"):
        sol.forest.to_rustworkx()


class TestRustworkxAdapter:
    @pytest.fixture(autouse=True)
    def _rx(self) -> None:
        self.rx = pytest.importorskip("rustworkx")

    def test_dense_fast_path_and_repeated_solver_workflow(self) -> None:
        rx = self.rx
        attrs = {"name": "pathway"}
        G = rx.PyGraph(attrs=attrs)
        a, b, c, d = G.add_nodes_from(
            [{"gene": "A"}, {"gene": "B"}, {"gene": "C"}, {"gene": "D"}]
        )
        e_ab = G.add_edge(a, b, {"cost": 1.0, "id": "ab"})
        e_bc = G.add_edge(b, c, {"cost": 2.0, "id": "bc"})
        e_cd = G.add_edge(c, d, {"cost": 1.5, "id": "cd"})
        e_ad = G.add_edge(a, d, {"cost": 5.0, "id": "ad"})

        graph = Graph.from_rustworkx(G, weight_fn=lambda data: data["cost"])
        assert graph.num_nodes == 4
        assert graph.num_edges == 4
        # Contiguous 0..n-1 uses the dense array fast path without label dicts.
        assert isinstance(graph.node_labels, range)
        assert list(graph.node_labels) == [0, 1, 2, 3]
        assert graph.source_edge_ids == (e_ab, e_bc, e_cd, e_ad)

        solver = Solver(graph)
        sol = solver.prize_collecting_tree(prizes={a: 4.0, c: 5.0})
        assert sol.nodes == (a, b, c)
        assert sol.objective == pytest.approx(3.0)

        # Dense NumPy prize array matches mapping query.
        sol_dense = solver.prize_collecting_tree(prizes=np.array([4.0, 0.0, 5.0, 0.0]))
        assert sol_dense.nodes == sol.nodes
        assert sol_dense.objective == pytest.approx(sol.objective)

        sub, node_map = sol.to_rustworkx(G, return_node_map=True)
        assert isinstance(sub, rx.PyGraph)
        assert sub.attrs is attrs
        assert sub.multigraph is True
        # Follows rustworkx subgraph_with_nodemap() convention: {new_idx: orig_idx}.
        assert node_map == {0: a, 1: b, 2: c}
        for new_idx, orig_idx in node_map.items():
            assert sub[new_idx] is G[orig_idx]
        assert sub.num_edges() == 2
        assert {e["id"] for e in sub.edges()} == {"ab", "bc"}

        # Default return_node_map=False returns PyGraph directly.
        sub_only = sol.to_rustworkx(G)
        assert isinstance(sub_only, rx.PyGraph)
        assert sub_only.num_nodes() == 3
        assert sub_only.num_edges() == 2

    def test_non_contiguous_indices_index_space_semantics(self) -> None:
        rx = self.rx
        G = rx.PyGraph()
        n0 = G.add_node("n0")
        n1 = G.add_node("deleted_1")
        n2 = G.add_node("n2")
        n3 = G.add_node("deleted_3")
        n4 = G.add_node("deleted_4")
        n5 = G.add_node("n5")
        G.remove_node(n1)
        G.remove_node(n3)
        G.remove_node(n4)
        assert list(G.node_indices()) == [0, 2, 5]

        G.add_edge(n0, n2, 1.0)
        G.add_edge(n2, n5, 1.5)
        G.add_edge(n0, n5, 10.0)

        graph = Graph.from_rustworkx(G)
        assert graph.num_nodes == 3
        assert graph.node_labels == (0, 2, 5)

        # Label-based APIs use original rustworkx indices {0, 2, 5}.
        sol = prize_collecting_tree(graph, prizes={0: 5.0, 5: 6.0}, required_node=5)
        assert sol.nodes == (0, 2, 5)
        assert list(sol.node_indices) == [0, 1, 2]
        assert sol.objective == pytest.approx(2.5)

        st = steiner_tree(graph, terminals=[0, 5])
        assert st.nodes == (0, 2, 5)
        assert list(st.node_indices) == [0, 1, 2]
        assert st.objective == pytest.approx(2.5)

        # Dense NumPy prize arrays use internal dense indices [0, 1, 2].
        sol_arr = prize_collecting_tree(graph, prizes=np.array([5.0, 0.0, 6.0]))
        assert sol_arr.nodes == (0, 2, 5)
        assert sol_arr.objective == pytest.approx(2.5)

        # CSR sparse batch nodes use internal dense indices [0, 1, 2].
        batch = BatchSolver(graph, workers=2)
        sol_csr = batch.prize_collecting_tree_sparse(
            offsets=[0, 2],
            nodes=[0, 2],
            prizes=[5.0, 6.0],
        )
        assert sol_csr[0].nodes == (0, 2, 5)
        assert sol_csr[0].objective == pytest.approx(2.5)

        # Mapping batch uses original rustworkx indices.
        sol_map_batch = batch.prize_collecting_tree(prizes=[{0: 5.0, 5: 6.0}])
        assert sol_map_batch[0].nodes == (0, 2, 5)

        # multi_source_distances takes original rustworkx labels, returns dense indices.
        dists, nearest = multi_source_distances(graph, sources=[0, 5], targets=[5, 2, 0])
        assert np.allclose(dists, [0.0, 1.0, 0.0])
        assert list(nearest) == [2, 0, 0]

        # Export restores original payloads and maps {new_idx: orig_idx} like subgraph_with_nodemap().
        sub, node_map = sol.to_rustworkx(G, return_node_map=True)
        assert node_map == {0: 0, 1: 2, 2: 5}
        if hasattr(G, "subgraph_with_nodemap"):
            _, rx_ref_map = G.subgraph_with_nodemap([0, 2, 5])
            assert node_map == dict(rx_ref_map)
        assert [sub[i] for i in sub.node_indices()] == ["n0", "n2", "n5"]
        # Extra expensive edge (0, 5) must NOT be copied (not a node-induced subgraph).
        assert sub.num_edges() == 2
        assert sorted(sub.edges()) == [1.0, 1.5]

        # Unknown (deleted) rustworkx index raises KeyError in label-based APIs.
        with pytest.raises(KeyError):
            prize_collecting_tree(graph, prizes={1: 5.0})
        with pytest.raises(KeyError):
            steiner_tree(graph, terminals=[0, 1])

    def test_consistent_integer_node_id_validation_contiguous_and_holed(self) -> None:
        rx = self.rx

        # Contiguous graph with surviving indices [0, 1, 2].
        G_dense = rx.PyGraph()
        G_dense.add_nodes_from(["a", "b", "c"])
        G_dense.add_edges_from([(0, 1, 1.0), (1, 2, 1.0)])
        g_dense = Graph.from_rustworkx(G_dense)

        # Holed graph with surviving indices [0, 1, 3] (node 2 deleted).
        G_holed = rx.PyGraph()
        G_holed.add_nodes_from(["a", "b", "deleted", "c"])
        G_holed.remove_node(2)
        G_holed.add_edges_from([(0, 1, 1.0), (1, 3, 1.0)])
        g_holed = Graph.from_rustworkx(G_holed)

        for g in (g_dense, g_holed):
            solver = Solver(g)
            batch = BatchSolver(g)

            # Booleans and floats must be rejected identically on both graphs.
            for bad_seq in (
                [False, True],
                [0.0, 1.0],
                np.array([False, True], dtype=np.bool_),
                np.array([0.0, 1.0], dtype=np.float64),
            ):
                with pytest.raises(ValueError):
                    steiner_tree(g, terminals=bad_seq)
                with pytest.raises(ValueError):
                    solver.steiner_tree(terminals=bad_seq)
                with pytest.raises(ValueError):
                    batch.steiner_tree(terminals=[bad_seq])
                with pytest.raises(ValueError):
                    multi_source_distances(g, sources=bad_seq)

            for bad_key in (False, True, 0.0, 1.0):
                with pytest.raises(KeyError):
                    prize_collecting_tree(g, prizes={bad_key: 5.0})
                with pytest.raises(KeyError):
                    solver.prize_collecting_tree(prizes={bad_key: 5.0})
                with pytest.raises(KeyError):
                    batch.prize_collecting_tree(prizes=[{bad_key: 5.0}])
                with pytest.raises(KeyError):
                    prize_collecting_tree(g, prizes={0: 5.0}, required_node=bad_key)

            # NumPy integer scalars and integer arrays remain accepted on both graphs.
            sol_np = solver.prize_collecting_tree(
                prizes={np.int64(0): 5.0, np.int32(1): 5.0},
                required_node=np.int64(0),
            )
            assert sol_np.nodes == (0, 1)
            st_np = solver.steiner_tree(terminals=np.array([0, 1], dtype=np.int64))
            assert st_np.nodes == (0, 1)

        # Arbitrary hashable labels in Graph.from_edges remain unaffected.
        g_arb = Graph.from_edges([(0, 1, 1.0)])
        assert steiner_tree(g_arb, terminals=[0.0, 1.0]).nodes == (0, 1)

    def test_non_contiguous_edge_ids_node_deletions_and_parallel_edges(self) -> None:
        rx = self.rx
        G = rx.PyGraph(multigraph=True, attrs={"kind": "complex"})
        n0 = G.add_node({"name": "n0"})
        n1 = G.add_node({"name": "removed_n1"})
        n2 = G.add_node({"name": "n2"})
        n3 = G.add_node({"name": "removed_n3"})
        n4 = G.add_node({"name": "n4"})

        # Create edges and delete several to introduce non-contiguous edge indices.
        e_del0 = G.add_edge(n0, n1, {"cost": 1.0, "tag": "del0"})
        e_del1 = G.add_edge(n1, n2, {"cost": 1.0, "tag": "del1"})
        e_par_slow = G.add_edge(n0, n2, {"cost": 5.0, "tag": "slow"})
        e_del2 = G.add_edge(n2, n3, {"cost": 1.0, "tag": "del2"})
        e_par_fast_a = G.add_edge(n0, n2, {"cost": 1.0, "tag": "fast_a"})
        e_par_fast_b = G.add_edge(n0, n2, {"cost": 1.0, "tag": "fast_b"})
        e_del3 = G.add_edge(n3, n4, {"cost": 1.0, "tag": "del3"})
        e_tail = G.add_edge(n2, n4, {"cost": 2.0, "tag": "tail"})
        e_loop = G.add_edge(n2, n2, {"cost": 0.1, "tag": "loop"})

        G.remove_edge_from_index(e_del0)
        G.remove_edge_from_index(e_del1)
        G.remove_edge_from_index(e_del2)
        G.remove_edge_from_index(e_del3)
        G.remove_node(n1)
        G.remove_node(n3)

        surviving_nodes = list(G.node_indices())
        surviving_edges = list(G.edge_indices())
        assert surviving_nodes == [0, 2, 4]
        assert surviving_edges == [e_par_slow, e_par_fast_a, e_par_fast_b, e_tail, e_loop]
        assert surviving_edges != list(range(len(surviving_edges)))

        graph = Graph.from_rustworkx(G, weight_fn=lambda d: d["cost"])
        assert graph.node_labels == (0, 2, 4)
        assert graph.source_edge_ids == tuple(surviving_edges)

        sol = prize_collecting_tree(graph, prizes={0: 6.0, 4: 6.0})
        assert sol.nodes == (0, 2, 4)
        assert sol.objective == pytest.approx(3.0)

        sub, node_map = sol.to_rustworkx(G, return_node_map=True)
        assert node_map == {0: 0, 1: 2, 2: 4}
        assert sub.num_edges() == 2
        selected_src_edge_ids = [graph.source_edge_ids[i] for i in sol.edge_indices]
        expected_edge_payloads = [G.get_edge_data_by_index(eid) for eid in selected_src_edge_ids]
        # Verify exact payload identity (shared references) for selected parallel edges.
        exported_payloads = list(sub.edges())
        assert len(exported_payloads) == len(expected_edge_payloads)
        assert all(any(ep is exp for ep in exported_payloads) for exp in expected_edge_payloads)
        assert {p["tag"] for p in exported_payloads} in ({"fast_a", "tail"}, {"fast_b", "tail"})

        # Explicit selection of each tied parallel edge recovers its exact distinct payload.
        idx_a = surviving_edges.index(e_par_fast_a)
        idx_b = surviving_edges.index(e_par_fast_b)
        fa = Forest.from_indices(graph, node_indices=[0, 1], edge_indices=[idx_a])
        fb = Forest.from_indices(graph, node_indices=[0, 1], edge_indices=[idx_b])
        assert list(fa.to_rustworkx(G).edges())[0] is G.get_edge_data_by_index(e_par_fast_a)
        assert list(fb.to_rustworkx(G).edges())[0] is G.get_edge_data_by_index(e_par_fast_b)

    def test_unhashable_none_and_duplicate_node_payloads(self) -> None:
        rx = self.rx
        G = rx.PyGraph()
        n0 = G.add_node(None)
        n1 = G.add_node({"tags": ["a", "b"]})
        n2 = G.add_node({"tags": ["a", "b"]})  # duplicate unhashable payload
        n3 = G.add_node([1, 2, 3])
        G.add_edge(n0, n1, 1.0)
        G.add_edge(n1, n2, 1.0)
        G.add_edge(n2, n3, 1.0)

        graph = Graph.from_rustworkx(G)
        sol = steiner_tree(graph, terminals=[n0, n3])
        sub, node_map = sol.to_rustworkx(G, return_node_map=True)
        orig_to_new = {orig: new for new, orig in node_map.items()}
        assert sub[orig_to_new[n0]] is None
        assert sub[orig_to_new[n1]] is G[n1]
        assert sub[orig_to_new[n2]] is G[n2]
        assert sub[orig_to_new[n3]] is G[n3]

    def test_empty_and_isolated_nodes(self) -> None:
        rx = self.rx
        empty = rx.PyGraph(multigraph=False, attrs="empty")
        sx_empty = Graph.from_rustworkx(empty)
        assert sx_empty.num_nodes == 0
        assert sx_empty.num_edges == 0

        f_empty = Forest.from_indices(sx_empty, node_indices=[], edge_indices=[])
        out_empty, nmap_empty = f_empty.to_rustworkx(empty, return_node_map=True)
        assert out_empty.num_nodes() == 0
        assert out_empty.num_edges() == 0
        assert out_empty.multigraph is False
        assert out_empty.attrs == "empty"
        assert nmap_empty == {}

        # Isolated selected nodes preserved in 2-tree forest.
        G = rx.PyGraph()
        a, b, iso = G.add_nodes_from(["A", "B", "ISO"])
        G.add_edge(a, b, 1.0)
        graph = Graph.from_rustworkx(G)
        sol = prize_collecting_forest(graph, prizes={a: 5.0, b: 5.0, iso: 4.0}, num_trees=2)
        assert set(sol.nodes) == {a, b, iso}
        assert sol.num_components == 2

        sub, node_map = sol.to_rustworkx(G, return_node_map=True)
        assert sub.num_nodes() == 3
        assert sub.num_edges() == 1
        orig_to_new = {orig: new for new, orig in node_map.items()}
        assert sub[orig_to_new[iso]] == "ISO"

    def test_multigraph_parallel_edges_distinct_and_tied_weights(self) -> None:
        rx = self.rx
        G = rx.PyGraph(multigraph=True)
        a, b = G.add_nodes_from(["A", "B"])
        G.add_edge(a, b, {"cost": 5.0, "label": "slow"})
        e_fast = G.add_edge(a, b, {"cost": 1.0, "label": "fast"})
        G.add_edge(a, a, {"cost": 0.5, "label": "self_loop"})

        graph = Graph.from_rustworkx(G, weight_fn=lambda d: d["cost"])
        sol = prize_collecting_tree(graph, prizes={a: 5.0, b: 5.0})
        assert [graph.source_edge_ids[i] for i in sol.edge_indices] == [e_fast]

        sub = sol.to_rustworkx(G)
        assert sub.num_edges() == 1
        assert list(sub.edges()) == [{"cost": 1.0, "label": "fast"}]

        # Equal-weight parallel edges with distinct payloads are disambiguated via source_edge_ids.
        G_tied = rx.PyGraph(multigraph=True)
        u, v = G_tied.add_nodes_from(["U", "V"])
        e0 = G_tied.add_edge(u, v, {"cost": 1.0, "tag": "first"})
        e1 = G_tied.add_edge(u, v, {"cost": 1.0, "tag": "second"})
        g_tied = Graph.from_rustworkx(G_tied, weight_fn=lambda d: d["cost"])

        f0 = Forest.from_indices(g_tied, node_indices=[0, 1], edge_indices=[0])
        f1 = Forest.from_indices(g_tied, node_indices=[0, 1], edge_indices=[1])
        assert g_tied.source_edge_ids == (e0, e1)
        assert list(f0.to_rustworkx(G_tied).edges()) == [{"cost": 1.0, "tag": "first"}]
        assert list(f1.to_rustworkx(G_tied).edges()) == [{"cost": 1.0, "tag": "second"}]

    def test_standalone_export_without_source_graph(self) -> None:
        rx = self.rx
        g_labeled = Graph.from_edges([("EGFR", "GRB2", 1.2), ("GRB2", "KRAS", 0.8)])
        sol = prize_collecting_tree(g_labeled, prizes={"EGFR": 5.0, "KRAS": 5.0})

        out, node_map = sol.to_rustworkx(return_node_map=True)
        assert isinstance(out, rx.PyGraph)
        assert set(node_map.values()) == {"EGFR", "GRB2", "KRAS"}
        for new_idx, label in node_map.items():
            assert out[new_idx] == label
        assert out.num_edges() == 2
        assert sorted(out.edges()) == [0.8, 1.2]

        # Forest.to_rustworkx matches Solution.to_rustworkx.
        out_f = sol.forest.to_rustworkx()
        assert out_f.num_nodes() == out.num_nodes()
        assert out_f.num_edges() == out.num_edges()

    def test_edge_payload_modes_and_validation(self) -> None:
        rx = self.rx
        # None payload uses default_cost.
        G_none = rx.PyGraph()
        u, v = G_none.add_nodes_from(["u", "v"])
        G_none.add_edge(u, v, None)

        g_def = Graph.from_rustworkx(G_none)
        assert steiner_tree(g_def, terminals=[u, v]).objective == pytest.approx(1.0)

        g_custom = Graph.from_rustworkx(G_none, default_cost=2.5)
        assert steiner_tree(g_custom, terminals=[u, v]).objective == pytest.approx(2.5)

        with pytest.raises(ValueError, match="default_cost is None"):
            Graph.from_rustworkx(G_none, default_cost=None)

        # NumPy scalar and int edge payloads accepted when weight_fn is None.
        G_num = rx.PyGraph()
        a, b, c = G_num.add_nodes_from([0, 1, 2])
        G_num.add_edge(a, b, 3)
        G_num.add_edge(b, c, np.float32(1.5))
        g_num = Graph.from_rustworkx(G_num)
        assert steiner_tree(g_num, terminals=[a, c]).objective == pytest.approx(4.5)

        # Dict / str / bool edge payload rejected when weight_fn is None.
        for bad_payload in ({"weight": 1.0}, "1.0", True):
            G_bad = rx.PyGraph()
            x, y = G_bad.add_nodes_from([0, 1])
            G_bad.add_edge(x, y, bad_payload)
            with pytest.raises(TypeError, match="weight_fn"):
                Graph.from_rustworkx(G_bad)

        # Invalid numeric edge weights rejected.
        for bad_weight in (-1.0, math.nan, math.inf):
            G_bad_w = rx.PyGraph()
            x, y = G_bad_w.add_nodes_from([0, 1])
            G_bad_w.add_edge(x, y, bad_weight)
            with pytest.raises(ValueError, match="finite and nonnegative"):
                Graph.from_rustworkx(G_bad_w)

        # Invalid weight_fn return values rejected.
        G_fn = rx.PyGraph()
        x, y = G_fn.add_nodes_from([0, 1])
        G_fn.add_edge(x, y, "payload")
        with pytest.raises(ValueError, match="real number"):
            Graph.from_rustworkx(G_fn, weight_fn=lambda _: True)
        with pytest.raises(ValueError, match="finite and nonnegative"):
            Graph.from_rustworkx(G_fn, weight_fn=lambda _: -0.5)
        with pytest.raises(TypeError, match="callable"):
            Graph.from_rustworkx(G_fn, weight_fn="weight")  # type: ignore[arg-type]

        # Invalid default_cost rejected.
        with pytest.raises(ValueError, match="finite and nonnegative"):
            Graph.from_rustworkx(G_none, default_cost=-1.0)
        with pytest.raises(ValueError, match="real number"):
            Graph.from_rustworkx(G_none, default_cost=True)  # type: ignore[arg-type]

    def test_mutated_source_graph_validation_on_export(self) -> None:
        rx = self.rx

        # 1. Deleting a selected edge raises IndexError on export.
        G1 = rx.PyGraph()
        a, b = G1.add_nodes_from(["a", "b"])
        e = G1.add_edge(a, b, "ab")
        sx1 = Graph.from_rustworkx(G1, weight_fn=lambda _: 1.0)
        sol1 = steiner_tree(sx1, terminals=[a, b])
        G1.remove_edge_from_index(e)
        with pytest.raises(IndexError, match="does not exist"):
            sol1.to_rustworkx(G1)

        # 2. Reused edge index pointing to different endpoints raises ValueError.
        G2 = rx.PyGraph()
        a, b, c = G2.add_nodes_from(["a", "b", "c"])
        e_ab = G2.add_edge(a, b, "ab")
        sx2 = Graph.from_rustworkx(G2, weight_fn=lambda _: 1.0)
        sol2 = steiner_tree(sx2, terminals=[a, b])
        G2.remove_edge_from_index(e_ab)
        e_new = G2.add_edge(b, c, "bc")
        assert e_new == e_ab
        with pytest.raises(ValueError, match="connects endpoints"):
            sol2.to_rustworkx(G2)

        # Explicit mismatched source_edge_ids raises ValueError; reversed endpoints succeed.
        G3 = rx.PyGraph()
        u, v, w = G3.add_nodes_from(["u", "v", "w"])
        e_uv = G3.add_edge(u, v, "uv")
        e_vw = G3.add_edge(v, w, "vw")
        sx_bad = Graph.from_arrays(
            [[0, 1]], edge_costs=[1.0], num_nodes=3, source_edge_ids=[e_vw]
        )
        sol_bad = steiner_tree(sx_bad, terminals=[0, 1])
        with pytest.raises(ValueError, match="connects endpoints"):
            sol_bad.to_rustworkx(G3)

        sx_rev = Graph.from_arrays(
            [[1, 0]], edge_costs=[1.0], num_nodes=3, source_edge_ids=[e_uv]
        )
        sol_rev = steiner_tree(sx_rev, terminals=[0, 1])
        assert list(sol_rev.to_rustworkx(G3).edges()) == ["uv"]

        # 3. Deleting a selected node raises IndexError on export.
        G4 = rx.PyGraph()
        a, b = G4.add_nodes_from(["a", "b"])
        G4.add_edge(a, b, 1.0)
        sx4 = Graph.from_rustworkx(G4)
        sol4 = steiner_tree(sx4, terminals=[a, b])
        G4.remove_node(b)
        with pytest.raises(IndexError, match="does not exist"):
            sol4.to_rustworkx(G4)

        # 4. Negative source_edge_ids raises ValueError.
        sx_neg = Graph.from_arrays(
            [[0, 1]], edge_costs=[1.0], num_nodes=2, source_edge_ids=[-1]
        )
        sol_neg = steiner_tree(sx_neg, terminals=[0, 1])
        with pytest.raises(ValueError, match="nonnegative"):
            sol_neg.to_rustworkx(G3)

    def test_to_rustworkx_fallback_without_source_edge_ids(self) -> None:
        rx = self.rx
        G_single = rx.PyGraph()
        a, b = G_single.add_nodes_from(["A", "B"])
        G_single.add_edge(a, b, {"tag": "only"})

        sx_plain = Graph.from_arrays([[0, 1]], edge_costs=[1.0], num_nodes=2)
        sol_plain = steiner_tree(sx_plain, terminals=[0, 1])
        sub = sol_plain.to_rustworkx(G_single)
        assert list(sub.edges()) == [{"tag": "only"}]

        # Parallel edges without source_edge_ids cannot be disambiguated.
        G_par = rx.PyGraph(multigraph=True)
        a, b = G_par.add_nodes_from(["A", "B"])
        G_par.add_edge(a, b, "e1")
        G_par.add_edge(a, b, "e2")
        with pytest.raises(ValueError, match="cannot disambiguate"):
            sol_plain.to_rustworkx(G_par)

        # Missing edge in source PyGraph raises KeyError.
        G_no_edge = rx.PyGraph()
        G_no_edge.add_nodes_from(["A", "B"])
        with pytest.raises(KeyError, match="no edge between"):
            sol_plain.to_rustworkx(G_no_edge)

        # Non-integer node labels cannot index a source PyGraph.
        sx_str = Graph.from_edges([("a", "b", 1.0)])
        sol_str = steiner_tree(sx_str, terminals=["a", "b"])
        with pytest.raises(TypeError, match="integer node index"):
            sol_str.to_rustworkx(G_single)

    def test_rejects_directed_and_invalid_graph_types(self) -> None:
        rx = self.rx
        dg = rx.PyDiGraph()
        u, v = dg.add_nodes_from(["u", "v"])
        dg.add_edge(u, v, 1.0)

        with pytest.raises(TypeError, match="PyDiGraph"):
            Graph.from_rustworkx(dg)
        with pytest.raises(TypeError, match="PyGraph"):
            Graph.from_rustworkx({"not": "a graph"})

        g = Graph.from_arrays([[0, 1]], edge_costs=[1.0], num_nodes=2)
        sol = steiner_tree(g, terminals=[0, 1])
        with pytest.raises(TypeError, match="PyDiGraph"):
            sol.to_rustworkx(dg)
        with pytest.raises(TypeError, match="PyGraph"):
            sol.to_rustworkx({"not": "a graph"})
