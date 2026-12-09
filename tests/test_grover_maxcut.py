"""Regression tests for the reusable Notebook 06 implementation."""
import unittest
import numpy as np
from src.grover_maxcut import (
    Graph, EdgeValueRegister, MaxCutProblem, adaptive_maxcut, bbht_search,
    bounded_success_curve, classical_target_budget, complete_graph, cut_value,
    cycle_graph, decode, exact_bounded_success, exhaustive_maxcut,
    expected_hitting_counts, expected_search_counts, first_attaining,
    objective_table, path_graph, space_size,
)


class TestGroverMaxCut(unittest.TestCase):
    def test_graph_and_objective(self):
        g = Graph(2, ((0, 1, np.uint64(3)),))
        self.assertEqual(objective_table(g).tolist(), [0, 3])
        self.assertEqual(exhaustive_maxcut(g).value, 3)
        self.assertEqual(space_size(g), 2)
        for n in range(3, 8):
            c = exhaustive_maxcut(cycle_graph(n))
            self.assertEqual(c.value, n - n % 2)
            self.assertEqual(c.multiplicity, 1 if n % 2 == 0 else n)

    def test_reversible_register(self):
        g = path_graph(4)
        reg = EdgeValueRegister(g)
        rng = np.random.default_rng(42)
        joint = rng.normal(size=(reg.N, reg.R)) + 1j*rng.normal(size=(reg.N, reg.R))
        np.testing.assert_array_equal(reg.uncompute(reg.compute(joint)), joint)
        psi = joint[:, 0].copy()
        for tau in (-1, 0, 1, 2, 3, 4):
            target = np.zeros_like(joint)
            target[:, 0] = np.where(objective_table(g) > tau, -psi, psi)
            np.testing.assert_array_equal(reg.marked_joint(psi, tau), target)
        for fn in (reg.compute, reg.uncompute):
            with self.assertRaises(ValueError):
                fn(np.zeros((1, reg.R)))

    def test_adaptive_budget_and_coupling(self):
        for g in (Graph(1, ()), cycle_graph(5), complete_graph(5)):
            for a in (1, 2):
                for L in (1, 4, 17, 32):
                    for seed in range(3):
                        runs = [adaptive_maxcut(MaxCutProblem(g, b), L,
                                                np.random.default_rng(seed), a, True)
                                for b in ('statevector', 'reversible', 'probability')]
                        self.assertEqual(runs[0], runs[1])
                        for r in runs:
                            self.assertEqual(r.cost(a), 1 if g.n == 1 else L)
                            self.assertEqual(r.value, cut_value(g, decode(r.index, g)))
                            self.assertTrue(all(x.value < y.value for x, y in zip(r.history, r.history[1:])))

    def test_exact_budget_and_reliability(self):
        groups = (10, 5, 1)
        self.assertAlmostEqual(exact_bounded_success(groups, 3, 1), 485/512, places=14)
        self.assertAlmostEqual(exact_bounded_success(groups, 4, 1), 61475/65536, places=14)
        self.assertAlmostEqual(exact_bounded_success(groups, 4, 2), 4015/4096, places=14)
        self.assertAlmostEqual(exact_bounded_success(groups, 5, 2), 247745/262144, places=14)
        curve = bounded_success_curve(groups, 12, 2)
        self.assertEqual(first_attaining(curve, .97), 4)
        self.assertEqual(classical_target_budget(16, 16, .95), 1)

    def test_reference_validation(self):
        for groups in ((), (0, 8), (-1, 9), (1.5, 2.5), (3, 2)):
            with self.assertRaises((ValueError, TypeError)):
                expected_hitting_counts(groups)
            with self.assertRaises((ValueError, TypeError)):
                exact_bounded_success(groups, 5)
        for counts in expected_search_counts(16):
            self.assertFalse(counts.flags.writeable)
            with self.assertRaises(ValueError):
                counts.setflags(write=True)
        oracle = MaxCutProblem(path_graph(3)).threshold_oracle(0)
        for bad in (True, 1.0, -1):
            with self.assertRaises((ValueError, TypeError)):
                bbht_search(oracle, bad, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            exact_bounded_success((1,)*128, 100000)


if __name__ == '__main__':
    unittest.main()
