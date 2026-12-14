"""Audit regression tests for numerical accuracy, PyO3 array views, modularization, and invariants."""

from __future__ import annotations

from fractions import Fraction
import itertools
import math
import random
import subprocess
import sys

import numpy as np
import pytest

import steinerx
from steinerx import (
    BatchSolver,
    BatchSummary,
    Forest,
    Graph,
    PruningMethod,
    Solution,
    Solver,
    _core,
    multi_source_distances,
    prize_collecting_forest,
    prize_collecting_tree,
    steiner_tree,
)
from steinerx import experimental as exp

_FINDING1_WEIGHTS = (
    5.26997861866169e307,
    5.014558995967927e307,
    7.69239373399354e307,
)


class TestFinding1ExactSummationAndOverflow:
    """Finding 1: order-invariant exact summation near f64::MAX, subnormals, and genuine overflow."""

    @pytest.mark.parametrize("perm", list(itertools.permutations(_FINDING1_WEIGHTS)))
    def test_score_all_six_edge_permutations_exact_f64_max(
        self, perm: tuple[float, float, float]
    ) -> None:
        edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
        costs = np.array(perm, dtype=np.float64)
        g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=4)
        prob = exp.PrizeCollectingProblem.tree(g, prizes=np.zeros(4, dtype=np.float64))
        forest = Forest.from_indices(g, node_indices=[0, 1, 2, 3], edge_indices=[0, 1, 2])
        assert exp.score(forest, problem=prob) == sys.float_info.max

    @pytest.mark.parametrize("perm", list(itertools.permutations(_FINDING1_WEIGHTS)))
    def test_score_omitted_prizes_near_f64_max(
        self, perm: tuple[float, float, float]
    ) -> None:
        edges = np.array([[0, 1]], dtype=np.int64)
        costs = np.array([0.0], dtype=np.float64)
        g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=4)
        prizes = np.array([0.0, perm[0], perm[1], perm[2]], dtype=np.float64)
        prob = exp.PrizeCollectingProblem.tree(g, prizes=prizes)
        # Select only vertex 0 so vertices 1, 2, 3 are omitted.
        forest = Forest.from_indices(g, node_indices=[0], edge_indices=[])
        assert exp.score(forest, problem=prob) == sys.float_info.max

    def test_subnormal_weights(self) -> None:
        sub = float(np.nextafter(0.0, 1.0))
        assert sub > 0.0 and sub < sys.float_info.min
        edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
        costs = np.array([sub, sub, sub], dtype=np.float64)
        g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=4)

        prob = exp.PrizeCollectingProblem.tree(g, prizes=np.zeros(4, dtype=np.float64))
        forest = Forest.from_indices(g, node_indices=[0, 1, 2, 3], edge_indices=[0, 1, 2])
        assert exp.score(forest, problem=prob) == 3.0 * sub

        sol = steiner_tree(g, terminals=[0, 3])
        assert sol.objective == 3.0 * sub
        assert sorted(sol.edge_indices.tolist()) == [0, 1, 2]

        dists, nearest = multi_source_distances(g, sources=[0], targets=[3])
        assert float(dists[0]) == 3.0 * sub
        assert int(nearest[0]) == 0

    def test_genuine_overflow_raises_overflow_error(self) -> None:
        edges = np.array([[0, 1], [1, 2]], dtype=np.int64)
        costs = np.array([sys.float_info.max, sys.float_info.max], dtype=np.float64)
        g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=3)
        prob = exp.PrizeCollectingProblem.tree(g, prizes=np.zeros(3, dtype=np.float64))
        forest = Forest.from_indices(g, node_indices=[0, 1, 2], edge_indices=[0, 1])
        with pytest.raises(OverflowError):
            exp.score(forest, problem=prob)

        # Omitted prizes exceeding f64::MAX should also raise OverflowError.
        g_prizes = Graph.from_arrays(
            np.empty((0, 2), dtype=np.int64), edge_costs=np.empty(0), num_nodes=3
        )
        prob_overflow = exp.PrizeCollectingProblem.tree(
            g_prizes,
            prizes=np.array([0.0, sys.float_info.max, sys.float_info.max], dtype=np.float64),
        )
        forest_zero = Forest.from_indices(g_prizes, node_indices=[0], edge_indices=[])
        with pytest.raises(OverflowError):
            exp.score(forest_zero, problem=prob_overflow)

    def test_multi_source_distances_vs_steiner_tree_parity_near_f64_max(self) -> None:
        weights = [
            _FINDING1_WEIGHTS[1],
            _FINDING1_WEIGHTS[2],
            _FINDING1_WEIGHTS[0],
        ]
        edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
        costs = np.array(weights, dtype=np.float64)
        g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=4)

        dists, nearest = multi_source_distances(g, sources=[0], targets=[3])
        sol = steiner_tree(g, terminals=[0, 3])
        assert float(dists[0]) == sys.float_info.max
        assert int(nearest[0]) == 0
        assert sol.objective == sys.float_info.max
        assert sorted(sol.edge_indices.tolist()) == [0, 1, 2]


class TestFinding2MixedScaleShortestPath:
    """Finding 2: mixed-scale two-terminal shortest path avoiding catastrophic float absorption."""

    @staticmethod
    def _build_mixed_scale_graph(direct_cost: float) -> Graph:
        chain_edges = [[i, i + 1] for i in range(10)]
        edges = np.array(chain_edges + [[0, 10]], dtype=np.int64)
        costs = np.array([1e16] + [1.0] * 8 + [1e16, direct_cost], dtype=np.float64)
        return Graph.from_arrays(edges, edge_costs=costs, num_nodes=11)

    def test_selects_direct_edge_when_cheaper(self) -> None:
        g = self._build_mixed_scale_graph(2e16 + 4.0)
        sol = steiner_tree(g, terminals=[0, 10])
        np.testing.assert_array_equal(sol.edge_indices, [10])
        assert sol.objective == 20_000_000_000_000_004.0

        dists, nearest = multi_source_distances(g, sources=[0], targets=[10])
        assert float(dists[0]) == 20_000_000_000_000_004.0
        assert int(nearest[0]) == 0

    def test_selects_chain_when_direct_edge_more_expensive(self) -> None:
        g = self._build_mixed_scale_graph(2e16 + 12.0)
        sol = steiner_tree(g, terminals=[0, 10])
        assert sorted(sol.edge_indices.tolist()) == list(range(10))
        assert sol.objective == 20_000_000_000_000_008.0

        dists, nearest = multi_source_distances(g, sources=[0], targets=[10])
        assert float(dists[0]) == 20_000_000_000_000_008.0
        assert int(nearest[0]) == 0


class TestFinding3NonContiguousAndStridedArrays:
    """Finding 3: C-contiguous, Fortran-contiguous, transposed, strided, and empty arrays."""

    @staticmethod
    def _make_edge_variants() -> dict[str, tuple[np.ndarray, np.ndarray]]:
        base_edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
        base_costs = np.array([1.0, 2.0, 1.5], dtype=np.float64)

        f_edges = np.asfortranarray(base_edges)
        assert f_edges.flags.f_contiguous and not f_edges.flags.c_contiguous

        t_edges = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64).T
        assert not t_edges.flags.c_contiguous

        padded_edges = np.array(
            [[0, 1], [3, 3], [1, 2], [3, 3], [2, 3], [3, 3]], dtype=np.int64
        )
        strided_edges = padded_edges[::2]
        assert not strided_edges.flags.c_contiguous

        padded_costs = np.array([1.0, 99.0, 2.0, 99.0, 1.5, 99.0], dtype=np.float64)
        strided_costs = padded_costs[::2]
        assert not strided_costs.flags.c_contiguous

        return {
            "c_contiguous": (base_edges, base_costs),
            "fortran": (f_edges, base_costs),
            "transposed": (t_edges, base_costs),
            "strided": (strided_edges, strided_costs),
        }

    @staticmethod
    def _make_prize_matrix_variants() -> dict[str, np.ndarray]:
        base = np.array(
            [
                [5.0, 0.0, 0.0, 5.0],
                [0.0, 4.0, 4.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        f_mat = np.asfortranarray(base)
        assert f_mat.flags.f_contiguous and not f_mat.flags.c_contiguous

        t_mat = np.ascontiguousarray(base.T).T
        assert not t_mat.flags.c_contiguous

        padded = np.zeros((6, 4), dtype=np.float64)
        padded[::2] = base
        strided_mat = padded[::2]
        assert not strided_mat.flags.c_contiguous

        return {
            "c_contiguous": base,
            "fortran": f_mat,
            "transposed": t_mat,
            "strided": strided_mat,
        }

    def test_public_graph_and_batch_solver_layouts(self) -> None:
        edge_variants = self._make_edge_variants()
        prize_variants = self._make_prize_matrix_variants()

        ref_g = Graph.from_arrays(
            edge_variants["c_contiguous"][0],
            edge_costs=edge_variants["c_contiguous"][1],
            num_nodes=4,
        )
        ref_batch = BatchSolver(ref_g, workers=2)
        ref_sols = ref_batch.prize_collecting_tree(prizes=prize_variants["c_contiguous"])
        ref_sum = ref_batch.prize_collecting_tree(
            prizes=prize_variants["c_contiguous"], return_solution=False
        )

        for name, (e_arr, c_arr) in edge_variants.items():
            g = Graph.from_arrays(e_arr, edge_costs=c_arr, num_nodes=4)
            assert g.num_nodes == 4 and g.num_edges == 3, name
            batch = BatchSolver(g, workers=2)
            for pname, p_mat in prize_variants.items():
                sols = batch.prize_collecting_tree(prizes=p_mat)
                summary = batch.prize_collecting_tree(prizes=p_mat, return_solution=False)
                assert isinstance(summary, BatchSummary), (name, pname)
                np.testing.assert_array_equal(summary.objectives, ref_sum.objectives)
                for got, exp_sol in zip(sols, ref_sols):
                    assert got.objective == exp_sol.objective
                    np.testing.assert_array_equal(got.node_indices, exp_sol.node_indices)
                    np.testing.assert_array_equal(got.edge_indices, exp_sol.edge_indices)

        # Empty (0, 2) edges and empty (0, n) batch matrices
        empty_g = Graph.from_arrays(
            np.empty((0, 2), dtype=np.int64),
            edge_costs=np.empty(0, dtype=np.float64),
            num_nodes=4,
        )
        assert empty_g.num_nodes == 4 and empty_g.num_edges == 0
        empty_batch = BatchSolver(empty_g, workers=2)
        empty_mat = np.empty((0, 4), dtype=np.float64)
        assert empty_batch.prize_collecting_tree(prizes=empty_mat) == []
        empty_summary = empty_batch.prize_collecting_tree(
            prizes=empty_mat, return_solution=False
        )
        assert len(empty_summary) == 0

    def test_private_core_direct_layouts(self) -> None:
        edge_variants = self._make_edge_variants()
        prize_variants = self._make_prize_matrix_variants()

        ref_core_g = _core.Graph.from_arrays(
            edge_variants["c_contiguous"][0],
            edge_variants["c_contiguous"][1],
            4,
        )
        ref_core_batch = _core.BatchSolver(ref_core_g, 2)
        ref_sols = ref_core_batch.prize_collecting_trees_dense(
            prize_variants["c_contiguous"], None, "strong"
        )
        ref_objectives = [s.objective for s in ref_sols]

        for name, (e_arr, c_arr) in edge_variants.items():
            core_g = _core.Graph.from_arrays(e_arr, c_arr, 4)
            assert core_g.num_nodes == 4 and core_g.num_edges == 3, name
            core_batch = _core.BatchSolver(core_g, 2)
            for pname, p_mat in prize_variants.items():
                sols = core_batch.prize_collecting_trees_dense(p_mat, None, "strong")
                assert [s.objective for s in sols] == ref_objectives, (name, pname)
                summary = core_batch.summarize_trees_dense(p_mat, None, "strong")
                np.testing.assert_array_equal(summary.objectives, ref_objectives)

        # Strided 1D inputs to _core.Solver / _core.multi_source_distances
        core_solver = _core.Solver(ref_core_g)
        strided_prizes = np.array([5.0, 99.0, 0.0, 99.0, 0.0, 99.0, 5.0, 99.0])[::2]
        assert not strided_prizes.flags.c_contiguous
        sol = core_solver.prize_collecting_tree(strided_prizes, None, "strong")
        assert sol.objective == ref_objectives[0]

        strided_terms = np.array([0, 99, 3, 99], dtype=np.int64)[::2]
        assert not strided_terms.flags.c_contiguous
        st_sol = core_solver.steiner_tree(strided_terms)
        assert st_sol.objective == 4.5

        dists, nearest = core_solver.multi_source_distances(
            strided_terms[:1], strided_terms[1:], None
        )
        assert float(dists[0]) == 4.5
        assert int(nearest[0]) == 0

        # Empty (0, 2) and (0, n) direct _core calls
        empty_core_g = _core.Graph.from_arrays(
            np.empty((0, 2), dtype=np.int64),
            np.empty(0, dtype=np.float64),
            4,
        )
        assert empty_core_g.num_nodes == 4 and empty_core_g.num_edges == 0
        empty_core_batch = _core.BatchSolver(empty_core_g, 2)
        empty_mat = np.empty((0, 4), dtype=np.float64)
        assert empty_core_batch.prize_collecting_trees_dense(empty_mat, None, "strong") == []
        assert len(empty_core_batch.summarize_trees_dense(empty_mat, None, "strong")) == 0


class TestWorkspaceReuseAndBatchParity:
    """Workspace reuse after errors and serial vs parallel BatchSolver input-order parity."""

    def test_solver_workspace_reuse_after_errors(self) -> None:
        edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int64)
        costs = np.array([1.0, 1.0, 1.0, 5.0], dtype=np.float64)
        g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=4)
        solver = Solver(g)

        baseline_tree = prize_collecting_tree(g, prizes={0: 10.0, 2: 10.0})
        baseline_st = steiner_tree(g, terminals=[0, 3])

        # Trigger multiple error types on the same solver workspace.
        with pytest.raises(ValueError):
            solver.prize_collecting_tree(prizes={0: -1.0})
        with pytest.raises(KeyError):
            solver.prize_collecting_tree(prizes={99: 1.0})
        with pytest.raises(ValueError):
            solver.prize_collecting_tree(prizes={0: 1.0}, pruning="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            solver.prize_collecting_forest(prizes={0: 1.0}, num_trees=-1)
        with pytest.raises(ValueError):
            solver.steiner_tree(terminals=[0, 99])
        with pytest.raises(ValueError):
            solver.multi_source_distances(sources=[0], cutoff=-1.0)

        # Subsequent valid solves must match fresh stateless solves exactly.
        got_tree = solver.prize_collecting_tree(prizes={0: 10.0, 2: 10.0})
        assert got_tree.objective == baseline_tree.objective
        np.testing.assert_array_equal(got_tree.node_indices, baseline_tree.node_indices)
        np.testing.assert_array_equal(got_tree.edge_indices, baseline_tree.edge_indices)

        got_st = solver.steiner_tree(terminals=[0, 3])
        assert got_st.objective == baseline_st.objective
        np.testing.assert_array_equal(got_st.node_indices, baseline_st.node_indices)
        np.testing.assert_array_equal(got_st.edge_indices, baseline_st.edge_indices)

    def test_batch_solver_serial_vs_parallel_parity_and_error_recovery(self) -> None:
        rng = random.Random(2026)
        n = 24
        edge_list = [[i, (i + 1) % n] for i in range(n)]
        for _ in range(30):
            u = rng.randrange(n)
            v = rng.randrange(n)
            if u != v:
                edge_list.append([u, v])
        edges = np.array(edge_list, dtype=np.int64)
        costs = np.array([rng.uniform(0.5, 5.0) for _ in range(len(edge_list))], dtype=np.float64)
        g = Graph.from_arrays(edges, edge_costs=costs, num_nodes=n)

        serial = BatchSolver(g, workers=1)
        parallel = BatchSolver(g, workers=4)

        # Error recovery on parallel BatchSolver before valid runs.
        with pytest.raises(ValueError):
            parallel.prize_collecting_tree(prizes=[{0: -5.0}])
        with pytest.raises(ValueError):
            parallel.prize_collecting_tree(prizes=np.zeros((2, n + 1)))

        prize_dicts = [
            {rng.randrange(n): rng.uniform(1.0, 10.0) for _ in range(rng.randint(1, 5))}
            for _ in range(20)
        ]
        dense_prizes = np.zeros((len(prize_dicts), n), dtype=np.float64)
        for q, mapping in enumerate(prize_dicts):
            for k, v in mapping.items():
                dense_prizes[q, k] = v

        # Tree batch parity (mapping + dense, solution + summary)
        for prizes_in in (prize_dicts, dense_prizes):
            s_sols = serial.prize_collecting_tree(prizes=prizes_in)
            p_sols = parallel.prize_collecting_tree(prizes=prizes_in)
            assert len(s_sols) == len(p_sols) == len(prize_dicts)
            for s_sol, p_sol in zip(s_sols, p_sols):
                assert s_sol.objective == p_sol.objective
                np.testing.assert_array_equal(s_sol.node_indices, p_sol.node_indices)
                np.testing.assert_array_equal(s_sol.edge_indices, p_sol.edge_indices)

            s_sum = serial.prize_collecting_tree(prizes=prizes_in, return_solution=False)
            p_sum = parallel.prize_collecting_tree(prizes=prizes_in, return_solution=False)
            np.testing.assert_array_equal(s_sum.objectives, p_sum.objectives)
            np.testing.assert_array_equal(s_sum.node_counts, p_sum.node_counts)
            np.testing.assert_array_equal(s_sum.edge_counts, p_sum.edge_counts)
            np.testing.assert_array_equal(s_sum.component_counts, p_sum.component_counts)

        # Forest batch parity
        sf_sols = serial.prize_collecting_forest(prizes=prize_dicts, num_trees=2)
        pf_sols = parallel.prize_collecting_forest(prizes=prize_dicts, num_trees=2)
        for s_sol, p_sol in zip(sf_sols, pf_sols):
            assert s_sol.objective == p_sol.objective
            np.testing.assert_array_equal(s_sol.node_indices, p_sol.node_indices)
            np.testing.assert_array_equal(s_sol.edge_indices, p_sol.edge_indices)

        # Steiner tree batch parity
        term_batches = [rng.sample(range(n), rng.randint(2, 5)) for _ in range(20)]
        st_serial = serial.steiner_tree(terminals=term_batches)
        st_parallel = parallel.steiner_tree(terminals=term_batches)
        for s_sol, p_sol in zip(st_serial, st_parallel):
            assert s_sol.objective == p_sol.objective
            np.testing.assert_array_equal(s_sol.node_indices, p_sol.node_indices)
            np.testing.assert_array_equal(s_sol.edge_indices, p_sol.edge_indices)


class TestSeededRandomizedMultigraphs:
    """Fast seeded randomized integer-weight multigraph checks vs NetworkX."""

    def test_shortest_path_and_multi_terminal_invariants(self) -> None:
        nx = pytest.importorskip("networkx")
        rng = random.Random(1337)

        for trial in range(12):
            n = rng.randint(8, 16)
            mg = nx.MultiGraph()
            mg.add_nodes_from(range(n))

            # Ensure base connectivity with a random spanning tree.
            for v in range(1, n):
                u = rng.randrange(v)
                mg.add_edge(u, v, weight=float(rng.randint(1, 20)))

            # Add extra random edges including parallel edges and self-loops.
            for _ in range(n * 2):
                u = rng.randrange(n)
                v = rng.randrange(n)
                mg.add_edge(u, v, weight=float(rng.randint(0, 20)))

            g = Graph.from_networkx(mg)

            # Build simple min-weight graph for NetworkX Dijkstra reference.
            simple = nx.Graph()
            simple.add_nodes_from(range(n))
            for u, v, data in mg.edges(data=True):
                if u == v:
                    continue
                w = float(data["weight"])
                if not simple.has_edge(u, v) or w < simple[u][v]["weight"]:
                    simple.add_edge(u, v, weight=w)

            # 1. Two-terminal shortest path vs NetworkX
            for _ in range(5):
                s, t = rng.sample(range(n), 2)
                nx_dist = float(nx.shortest_path_length(simple, s, t, weight="weight"))
                st = steiner_tree(g, terminals=[s, t])
                st_rev = steiner_tree(g, terminals=[t, s])
                dists, nearest = multi_source_distances(g, sources=[s], targets=[t])
                assert st.objective == nx_dist, f"trial={trial} pair=({s},{t})"
                assert st_rev.objective == nx_dist
                assert float(dists[0]) == nx_dist
                assert int(nearest[0]) == s
                np.testing.assert_array_equal(st.node_indices, st_rev.node_indices)
                np.testing.assert_array_equal(st.edge_indices, st_rev.edge_indices)

            # 2. Multi-terminal feasibility & terminal-reversal invariance
            k = rng.randint(3, min(6, n))
            terms = rng.sample(range(n), k)
            sol = steiner_tree(g, terminals=terms)
            sol_rev = steiner_tree(g, terminals=list(reversed(terms)))

            assert sol.num_components == 1
            assert set(terms).issubset(set(sol.nodes))
            assert len(sol.edge_indices) == len(sol.node_indices) - 1
            assert math.isclose(
                sol.objective,
                sum(cost for _, _, cost in sol.edges),
                rel_tol=0.0,
                abs_tol=0.0,
            )
            assert sol.objective == sol_rev.objective
            np.testing.assert_array_equal(sol.node_indices, sol_rev.node_indices)
            np.testing.assert_array_equal(sol.edge_indices, sol_rev.edge_indices)


class TestPackageModularizationAndImports:
    """Verify clean modular imports in either order and public API exports."""

    def test_import_orders_in_fresh_subprocesses(self) -> None:
        scripts = [
            "import steinerx; from steinerx import experimental; assert hasattr(experimental, 'score')",
            "from steinerx import experimental; import steinerx; assert hasattr(steinerx, 'Graph')",
        ]
        for script in scripts:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr

    def test_public_exports_and_typing_alias(self) -> None:
        assert PruningMethod is not None
        for name in steinerx.__all__:
            assert hasattr(steinerx, name)
        assert issubclass(Graph, object)
        assert issubclass(Forest, object)
        assert issubclass(Solution, object)
        assert issubclass(Solver, object)
        assert issubclass(BatchSolver, object)
        assert issubclass(BatchSummary, object)


def _exact_sum(weights: list[float] | tuple[float, ...] | object) -> Fraction:
    return sum((Fraction(w) for w in weights), Fraction())


class TestWave1RationalOracleProbes:
    """Rational-oracle (fractions.Fraction) regression tests ported from wave1_probes.py."""

    _A = 2.0**-53
    _B = 2.0**-110

    def test_rounded_distance_matches_steiner_tree_objective(self) -> None:
        a, b = self._A, self._B
        g = Graph.from_edges([(0, 1, 1.0), (1, 2, a), (2, 3, b)], nodes=range(4))
        reference = float(_exact_sum([1.0, a, b]))
        assert reference == 1.0000000000000002

        # One-shot APIs (targeted and full distances, plus two-terminal steiner_tree).
        dists_t, nearest_t = multi_source_distances(g, sources=[0], targets=[3])
        assert float(dists_t[0]) == reference
        assert int(nearest_t[0]) == 0

        dists_all, nearest_all = multi_source_distances(g, sources=[0])
        assert float(dists_all[3]) == reference
        assert int(nearest_all[3]) == 0

        sol = steiner_tree(g, terminals=[0, 3])
        assert sol.objective == reference
        assert _exact_sum([e[2] for e in sol.edges]) == _exact_sum([1.0, a, b])

        # Reused Solver workspace across repeated queries.
        solver = Solver(g)
        for _ in range(2):
            s_dists_t, s_nearest_t = solver.multi_source_distances(
                sources=[0], targets=[3]
            )
            assert float(s_dists_t[0]) == reference
            assert int(s_nearest_t[0]) == 0

            s_dists_all, s_nearest_all = solver.multi_source_distances(sources=[0])
            assert float(s_dists_all[3]) == reference
            assert int(s_nearest_all[3]) == 0

            s_sol = solver.steiner_tree(terminals=[0, 3])
            assert s_sol.objective == reference

    @pytest.mark.parametrize(
        "perm",
        [
            (0, 1, 2, 3, 4, 5),
            (1, 0, 2, 3, 4, 5),
            (5, 4, 3, 2, 1, 0),
            (3, 5, 0, 2, 1, 4),
        ],
    )
    @pytest.mark.parametrize("reverse_sources", [False, True])
    def test_nearest_source_prefers_strictly_shorter_exact_path(
        self, perm: tuple[int, ...], reverse_sources: bool
    ) -> None:
        a, b = self._A, self._B
        assert _exact_sum([1.0, a]) < _exact_sum([1.0, a, b])
        expected_dist = float(_exact_sum([1.0, a]))

        # Original topology:
        # source 0 -> 2 (1.0) -> 3 (a) -> 4 (b)   [total: 1 + a + b]
        # source 1 -> 5 (1.0) -> 4 (a)            [total: 1 + a]
        base_edges = [
            (0, 2, 1.0),
            (2, 3, a),
            (3, 4, b),
            (1, 5, 1.0),
            (5, 4, a),
        ]
        relabeled_edges = [(perm[u], perm[v], w) for u, v, w in base_edges]
        g = Graph.from_edges(relabeled_edges, nodes=range(6))

        src_slow = perm[0]
        src_fast = perm[1]
        target = perm[4]
        sources = [src_fast, src_slow] if reverse_sources else [src_slow, src_fast]
        expected_src_dense = src_fast
        target_dense = target

        # One-shot targeted & full distance queries.
        d_t, n_t = multi_source_distances(g, sources=sources, targets=[target])
        assert int(n_t[0]) == expected_src_dense
        assert float(d_t[0]) == expected_dist

        d_all, n_all = multi_source_distances(g, sources=sources)
        assert int(n_all[target_dense]) == expected_src_dense
        assert float(d_all[target_dense]) == expected_dist

        # Repeated queries on a reused Solver workspace.
        solver = Solver(g)
        for _ in range(2):
            sd_t, sn_t = solver.multi_source_distances(
                sources=sources, targets=[target]
            )
            assert int(sn_t[0]) == expected_src_dense
            assert float(sd_t[0]) == expected_dist

            sd_all, sn_all = solver.multi_source_distances(sources=sources)
            assert int(sn_all[target_dense]) == expected_src_dense
            assert float(sd_all[target_dense]) == expected_dist

    @pytest.mark.parametrize(
        "perm",
        [
            (0, 1, 2, 3, 4, 5, 6),
            (6, 5, 4, 3, 2, 1, 0),
            (0, 1, 4, 3, 2, 5, 6),
            (2, 6, 0, 5, 1, 4, 3),
        ],
    )
    @pytest.mark.parametrize("reverse_terminals", [False, True])
    def test_seven_node_midpoint_graph_selects_optimal_route(
        self, perm: tuple[int, ...], reverse_terminals: bool
    ) -> None:
        a, b = self._A, self._B
        base_edges = [
            (0, 1, 1.0),
            (1, 2, a),
            (2, 3, b),
            (1, 4, a),
            (4, 3, 0.0),
            (3, 6, 3 * a),
            (6, 5, 4.0),
        ]
        relabeled_edges = [(perm[u], perm[v], w) for u, v, w in base_edges]
        g = Graph.from_edges(relabeled_edges, nodes=range(7))

        best = _exact_sum([1.0, a, 0.0, 3 * a, 4.0])
        assert float(best) == 5.0
        costlier = _exact_sum([1.0, a, b, 3 * a, 4.0])
        assert float(costlier) == 5.000000000000001

        terminals = [perm[5], perm[0]] if reverse_terminals else [perm[0], perm[5]]
        expected_edges = [0, 3, 4, 5, 6]

        def assert_optimal(sol: Solution) -> None:
            assert sol.objective == float(best)
            assert _exact_sum([e[2] for e in sol.edges]) - best == 0
            assert sorted(sol.edge_indices.tolist()) == expected_edges

        # One-shot steiner_tree
        assert_optimal(steiner_tree(g, terminals=terminals))

        # Reused Solver across repeated calls
        solver = Solver(g)
        for _ in range(2):
            assert_optimal(solver.steiner_tree(terminals=terminals))

        # BatchSolver (serial and parallel, solutions and summary)
        for workers in (1, 2):
            batch = BatchSolver(g, workers=workers)
            batch_terms = [terminals, list(reversed(terminals))]
            sols = batch.steiner_tree(terminals=batch_terms)
            for sol in sols:
                assert_optimal(sol)
            summary = batch.steiner_tree(terminals=batch_terms, return_solution=False)
            np.testing.assert_array_equal(summary.objectives, [float(best), float(best)])
            np.testing.assert_array_equal(summary.edge_counts, [5, 5])

    def test_cutoff_round_trip_contract_on_decimal_pair(self) -> None:
        g = Graph.from_edges([(0, 1, 0.1), (1, 2, 0.4)], nodes=range(3))
        # Exact sum of binary64 0.1 + 0.4 exceeds 0.5 by 2^-55, but rounds to 0.5.
        assert _exact_sum([0.1, 0.4]) > Fraction(0.5)
        assert float(_exact_sum([0.1, 0.4])) == 0.5

        cutoff_exact = 0.5
        cutoff_below = float(np.nextafter(0.5, 0.0))
        cutoff_above = float(np.nextafter(0.5, 1.0))

        def check_runner(runner: object) -> None:
            # Unbounded
            d_unb, n_unb = runner(sources=[0], targets=[2])  # type: ignore[operator]
            assert float(d_unb[0]) == 0.5
            assert int(n_unb[0]) == 0

            # cutoff == rounded distance (0.5) must round-trip as included.
            for targets in ([2], None):
                idx = 0 if targets is not None else 2

                d_eq, n_eq = runner(sources=[0], targets=targets, cutoff=cutoff_exact)  # type: ignore[operator]
                assert float(d_eq[idx]) == 0.5
                assert int(n_eq[idx]) == 0

                d_below, n_below = runner(sources=[0], targets=targets, cutoff=cutoff_below)  # type: ignore[operator]
                assert math.isinf(float(d_below[idx]))
                assert int(n_below[idx]) == -1

                d_above, n_above = runner(sources=[0], targets=targets, cutoff=cutoff_above)  # type: ignore[operator]
                assert float(d_above[idx]) == 0.5
                assert int(n_above[idx]) == 0

        check_runner(lambda **kw: multi_source_distances(g, **kw))
        solver = Solver(g)
        check_runner(solver.multi_source_distances)


class TestWave2SourceTieAndSharedPrefixProbes:
    """Regression tests ported from wave2_probes.py (zero-cost source ties & shared midpoint prefixes)."""

    def test_four_node_zero_cost_edge_selects_smaller_source_id(self) -> None:
        graph = Graph.from_edges([(0, 3, 1.0), (3, 1, 0.0), (2, 1, 1.0)], nodes=range(4))
        solver = Solver(graph)
        for sources in ([0, 2], [2, 0]):
            for runner in (
                lambda **kw: multi_source_distances(graph, **kw),
                solver.multi_source_distances,
            ):
                d_all, n_all = runner(sources=sources, targets=None)
                assert float(d_all[1]) == 1.0
                assert int(n_all[1]) == 0
                assert int(n_all[0]) == 0
                assert int(n_all[2]) == 2

                d_tgt, n_tgt = runner(sources=sources, targets=[1])
                assert float(d_tgt[0]) == 1.0
                assert int(n_tgt[0]) == 0

    def test_zero_cost_component_with_multiple_sources_preserves_self_ownership(
        self,
    ) -> None:
        # 0 --0-- 4 --0-- 2 --0-- 5 --1.5-- 3 with sources [4, 2, 0]
        graph = Graph.from_edges(
            [(0, 4, 0.0), (4, 2, 0.0), (2, 5, 0.0), (5, 3, 1.5)],
            nodes=range(6),
        )
        for sources in ([0, 2, 4], [4, 2, 0]):
            d_all, n_all = multi_source_distances(graph, sources=sources)
            assert int(n_all[0]) == 0
            assert int(n_all[2]) == 2
            assert int(n_all[4]) == 4
            assert int(n_all[5]) == 0
            assert int(n_all[3]) == 0
            assert float(d_all[3]) == 1.5

            for target in (5, 3):
                _, n_tgt = multi_source_distances(
                    graph, sources=sources, targets=[target]
                )
                assert int(n_tgt[0]) == 0

    def test_shared_midpoint_prefix_chain_4000_nodes_exact_rounding(self) -> None:
        a = 2.0**-53
        for tiny, expected in ((0.0, 1.0), (2.0**-110, 1.0000000000000002)):
            n = 4000
            edges = [(0, 1, 1.0), (1, 2, a), (2, 3, tiny)]
            edges.extend((i, i + 1, 0.0) for i in range(3, n - 1))
            graph = Graph.from_edges(edges, nodes=range(n))
            solver = Solver(graph)

            ds, ns = solver.multi_source_distances(sources=[0])
            assert float(ds[3]) == expected
            assert float(ds[-1]) == expected
            np.testing.assert_array_equal(ds[3:], np.full(n - 3, expected))
            np.testing.assert_array_equal(ns, np.zeros(n, dtype=np.int64))

            ds_rep, ns_rep = solver.multi_source_distances(
                sources=[0], targets=[n - 1, n - 1, n // 2, 3]
            )
            np.testing.assert_array_equal(ds_rep, np.full(4, expected))
            np.testing.assert_array_equal(ns_rep, np.zeros(4, dtype=np.int64))


class TestFinalAuditNearMaxF64Overflow:
    """Regression tests for uncertain overflow recovery near f64::MAX across all 24 permutations."""

    def test_four_edge_near_max_f64_all_permutations_match_fraction_oracle(
        self,
    ) -> None:
        maximum = sys.float_info.max
        x = 2.0**968
        y = math.nextafter(x, 0.0)
        weights = (maximum, x, y, 2.0 * x)

        exact = sum(map(Fraction, weights))
        assert exact == Fraction(maximum) + 2**970 - 2**915
        assert float(exact) == maximum

        for perm in itertools.permutations(weights):
            g = Graph.from_edges([(i, i + 1, c) for i, c in enumerate(perm)])

            forest = Forest.from_indices(g, node_indices=range(5), edge_indices=range(4))
            assert exp.score(forest, problem=exp.PrizeCollectingProblem.tree(g, prizes={})) == maximum

            for src, tgt in ((0, 4), (4, 0)):
                d_unb, n_unb = multi_source_distances(g, sources=[src], targets=[tgt])
                assert float(d_unb[0]) == maximum
                assert int(n_unb[0]) == src

                d_cut, n_cut = multi_source_distances(
                    g, sources=[src], targets=[tgt], cutoff=maximum
                )
                assert float(d_cut[0]) == maximum
                assert int(n_cut[0]) == src

            assert steiner_tree(g, terminals=[0, 4]).objective == maximum
            assert steiner_tree(g, terminals=[0, 2, 4]).objective == maximum
            assert Solver(g).steiner_tree(terminals=[0, 4]).objective == maximum
            summary = BatchSolver(g, workers=2).steiner_tree(
                terminals=[[0, 4], [4, 0]], return_solution=False
            )
            assert list(summary.objectives) == [maximum, maximum]

    def test_four_edge_exact_overflow_boundary_and_five_edge_extensions(self) -> None:
        maximum = sys.float_info.max
        x = 2.0**968
        y = math.nextafter(x, 0.0)

        # Exact boundary: M + 2^970 rounds to +inf across all 24 permutations.
        at_boundary = (maximum, x, x, 2.0 * x)
        assert sum(map(Fraction, at_boundary)) == Fraction(maximum) + 2**970
        for perm in itertools.permutations(at_boundary):
            g = Graph.from_edges([(i, i + 1, c) for i, c in enumerate(perm)])
            with pytest.raises(OverflowError):
                multi_source_distances(g, sources=[0], targets=[4])
            with pytest.raises(OverflowError):
                steiner_tree(g, terminals=[0, 4])
            with pytest.raises(OverflowError):
                steiner_tree(g, terminals=[0, 2, 4])
            d_cut, n_cut = multi_source_distances(g, sources=[0], targets=[4], cutoff=maximum)
            assert math.isinf(float(d_cut[0]))
            assert int(n_cut[0]) == -1

        # 5-edge extensions: +2^914 remains strictly below overflow; +2^915 overflows.
        below_5 = (maximum, x, y, 2.0 * x, 2.0**914)
        at_5 = (maximum, x, y, 2.0 * x, 2.0**915)
        for seq in (below_5, tuple(reversed(below_5))):
            g_ok = Graph.from_edges([(i, i + 1, c) for i, c in enumerate(seq)])
            assert float(multi_source_distances(g_ok, sources=[0], targets=[5])[0][0]) == maximum
            assert steiner_tree(g_ok, terminals=[0, 5]).objective == maximum
        for seq in (at_5, tuple(reversed(at_5))):
            g_ov = Graph.from_edges([(i, i + 1, c) for i, c in enumerate(seq)])
            with pytest.raises(OverflowError):
                multi_source_distances(g_ov, sources=[0], targets=[5])
            with pytest.raises(OverflowError):
                steiner_tree(g_ov, terminals=[0, 5])
