"""Cross-checks for the integrated solver."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose

from vortexbeam import (Beamline, Dipole, Drift, Electron, LaguerreGaussian,
                        Spin, Quadrupole, add_spin)
from vortexbeam.output import save_history
from vortexbeam.quantum import ANOMALY, PAULI
from vortexbeam.units import MeV, deg, e, um, hbar


class SpinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.el = Electron(200*MeV)
        cls.lg = LaguerreGaussian(3, 3*um, .3*um)
        angle = 35*deg
        rho = .325/angle
        cls.line = Beamline([Drift(.4), Dipole(cls.el.p_0/(e*rho), rho, angle, .01), Drift(.4)])

    def test_bad_inputs(self):
        for args in [dict(polarization_xyz=(0., 2., 0.)), dict(order=3), dict(step_fraction=0)]:
            with self.assertRaises(ValueError):
                Spin(**args)
        with self.assertRaises(ValueError):
            LaguerreGaussian(1, um, um, -1)

    def test_drift_unpolarized_radial_and_large_ell(self):
        for ell, n in [(-3, 1), (64, 0)]:
            r = Beamline([Drift(.01)]).propagate(
                self.el, LaguerreGaussian(ell, 3*um, .3*um, n), samples=3,
                spin=Spin(entrance_wigner=False), radiation="full")
            assert_allclose(r.rho_spin, np.tile(.5*np.eye(2),(3,1,1)), atol=1e-13)
            assert_allclose(r.laboratory.mean_hbar, [0., ell, 0.], atol=1e-11)
            assert_allclose(r.laboratory.W, 0., atol=1e-12)
            rms = r.rest_series[0].rms_sizes
            assert_allclose(np.linalg.norm(rms[[0,2]]), 3*um, rtol=1e-7)
            self.assertEqual(r.expected_photons, 0.)

    def test_bmt_and_decoupled_channels(self):
        for mode in ("none", "simple", "full", "recoils"):
            r = self.line.propagate(self.el, self.lg, samples=4, histories=1000,
                                    seed=42, radiation=mode,
                                    spin=Spin((0,1,0), order=0, entrance_wigner=False))
            with self.subTest(mode=mode):
                for rest in (False, True):
                    x = r.observables_at(rest=rest)
                    y = r.orbital.observables_at(rest=rest)
                    assert_allclose(x.mean_hbar, y.mean_hbar, atol=1e-8, rtol=1e-8)
                    assert_allclose(x.V/hbar**2, y.V/hbar**2, atol=1e-5, rtol=1e-8)
                    assert_allclose(x.W, y.W, atol=1e-9)
                assert_allclose(np.trace(r.rho_spin, axis1=1, axis2=2), 1., atol=1e-12)
                if mode == "none":
                    p = r.points[-1].pi_0
                    angle = np.arctan2(-p[0],p[1])*(1+ANOMALY*self.el.gamma)
                    pol = np.einsum("ijk,kj->i", PAULI, r.rho_spin[-1])
                    assert_allclose(pol, [-np.sin(angle), np.cos(angle), 0.], atol=2e-8)
                else:
                    self.assertGreater(r.expected_photons, 0.)
                    self.assertLess(r.points[-1].K, r.points[0].K)
                    assert_allclose(r.points[-1].energy_radiated_J, r.expected_radiated_energy, rtol=1e-5)

    def test_spin_gradient_reversal(self):
        line = Beamline([Drift(.08), Quadrupole(2.,.03,.002), Drift(.08)])
        base = line.propagate(Electron(2*MeV), LaguerreGaussian(1,10*um,um),samples=3)
        x = [add_spin(base, Spin((0.,0.,sign), entrance_wigner=False)).laboratory.mean_r[0]
             for sign in [1, -1]]
        self.assertLess(x[0], -1e-15)
        assert_allclose(x[1], -x[0], rtol=1e-6)

    def test_mixed_state_export(self):
        r = Beamline([Drift(.05)]).propagate(self.el, self.lg, samples=3, radiation="recoils",
                  histories=10, seed=2, spin=Spin((.3,.4,0)))
        with tempfile.TemporaryDirectory() as out:
            rows = save_history(r, out)
            self.assertEqual(len(rows), 3)
            with np.load(Path(out)/"density_history.npz", allow_pickle=False) as data:
                A = data["factors"]
                assert_allclose(np.einsum("tnsk,tnuk->tsu", A, A.conj()), data["rho_spin"])
                assert_allclose(data["W_lab"], [v["W_lab"] for v in rows])
                self.assertEqual(data["photon_count"].sum(), 0)
                assert_allclose(rows[-1]['spin_purity'], .625, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
