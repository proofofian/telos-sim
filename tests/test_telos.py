import unittest

import numpy as np

from telos import capital, tsvf


class CapitalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = {r: capital.simulate(r, M=1500, seed=1) for r in capital.REGIMES}

    def test_share_never_exceeds_ceiling(self):
        for h in self.h.values():
            self.assertTrue(np.all(h.a <= h.c + 1e-12))

    def test_fixed_ceiling_regimes_never_reach_the_end_state(self):
        for r in ("external", "endogenous"):
            self.assertEqual(self.h[r].reached().sum(), 0)
            self.assertTrue(np.all(self.h[r].c == self.h[r].params.c0))

    def test_endogenous_reaches_its_ceiling_faster(self):
        rows = {r["regime"]: r for r in capital.summary(M=1500, seed=1)}
        self.assertLess(rows["endogenous"]["median_steps_to_ceiling"],
                        rows["external"]["median_steps_to_ceiling"])

    def test_self_modifying_regime_has_mixed_endings(self):
        f = self.h["self_mod"].reached().mean()
        self.assertGreater(f, 0.2)
        self.assertLess(f, 0.6)

    def test_forward_dynamics_ignore_the_end_state(self):
        # Changing the terminal condition changes which histories are selected,
        # never the histories themselves.
        a = capital.simulate("self_mod", M=300, seed=7, params=capital.Params(terminal=0.9))
        b = capital.simulate("self_mod", M=300, seed=7, params=capital.Params(terminal=0.5))
        self.assertTrue(np.array_equal(a.a, b.a))
        self.assertNotEqual(a.reached().sum(), b.reached().sum())

    def test_capture_makes_the_ending_readable_earlier(self):
        with_cap = capital.teleology(capital.simulate("self_mod", M=3000, seed=2), step=5)
        no_cap = capital.teleology(
            capital.simulate("self_mod", M=3000, seed=2, params=capital.Params(capture=0.0)), step=5)
        self.assertLess(with_cap["readable_at"], no_cap["readable_at"])

    def test_auc_basics(self):
        self.assertAlmostEqual(capital.auc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)
        self.assertAlmostEqual(capital.auc([4, 3, 2, 1], [0, 0, 1, 1]), 0.0)
        self.assertAlmostEqual(capital.auc([1, 1, 1, 1], [0, 1, 0, 1]), 0.5)


class TsvfTests(unittest.TestCase):
    def test_three_box(self):
        p = tsvf.three_box()
        self.assertAlmostEqual(p["box 1"], 1.0)
        self.assertAlmostEqual(p["box 2"], 1.0)
        self.assertAlmostEqual(p["box 3"], 0.2)

    def test_weak_value_formula(self):
        for a, b in ((0.4, -0.3), (np.pi / 4, -np.pi / 4 + 0.01)):
            wv = tsvf.weak_value(tsvf.SZ, tsvf.qubit(a), tsvf.qubit(b)).real
            self.assertAlmostEqual(wv, np.cos(a + b) / np.cos(a - b), places=9)

    def test_pointer_reads_the_weak_value_when_coupling_is_weak(self):
        psi = tsvf.qubit(np.pi / 4)
        phi = tsvf.qubit(-np.pi / 4 + 0.03)
        wv = tsvf.weak_value(tsvf.SZ, psi, phi).real
        _, m = tsvf.pointer(tsvf.SZ, psi, phi, g=0.001)
        self.assertAlmostEqual(m / 0.001, wv, delta=0.01 * wv)

    def test_strong_coupling_breaks_the_weak_reading(self):
        psi = tsvf.qubit(np.pi / 4)
        phi = tsvf.qubit(-np.pi / 4 + 0.01)
        _, m = tsvf.pointer(tsvf.SZ, psi, phi, g=0.05)
        self.assertLess(m / 0.05, 50)

    def test_no_signal_for_any_future_basis(self):
        psi = tsvf.qubit(np.pi / 5)
        for b in (0.0, 0.3, 0.7, 1.3, 2.0):
            basis = [tsvf.qubit(b), tsvf.qubit(b + np.pi / 2)]
            avg, m0, total = tsvf.no_signal(tsvf.SZ, psi, basis, g=0.05)
            self.assertAlmostEqual(total, 1.0, places=6)
            self.assertAlmostEqual(avg, m0, places=9)
            self.assertAlmostEqual(m0 / 0.05, np.cos(2 * np.pi / 5), places=6)


if __name__ == "__main__":
    unittest.main()
