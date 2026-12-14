"""Контроль физики MVP. python -m unittest discover -s tests -v"""

import unittest
from math import pi, sqrt

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from vortexbeam import (
    Beamline, Dipole, Drift, Electron, FieldSample, FieldSum, Incidence,
    LaguerreGaussian, Potential, Quadrupole, RFCavity, Solenoid,
    schott_shape, schott_spectrum, synchrotron_recoils, track,
)
from vortexbeam._synchrotron import FREQUENCY_SCORE_SECOND, F_NUMBER
from vortexbeam.packet import _Incoming, _with_gaussian_noise
from vortexbeam.radiation import _mixture, _sample_spectrum
from vortexbeam.transport import J, _kinetic_conversion, _kinematics, _rest_slice
from vortexbeam.units import MeV, c, deg, e, hbar, m_e, mm, um


class RadiationModeTests(unittest.TestCase):
    def test_oam_after_gaussian_vacuum_attenuation(self):
        length = um
        scale = np.diag(np.r_[np.full(3, length), np.full(3, hbar/length)])
        incoming = _Incoming(np.full(3, length), 0., {(0, 0, 0): 1.}, 0., 0.)
        transmission = .6
        transported = incoming.observables(sqrt(transmission)*scale, np.zeros(6))
        Y = (1-transmission)/2*(scale @ scale.T)
        output = _with_gaussian_noise(transported, Y, hbar*J, (1-transmission)*hbar*J)
        assert_allclose(output.Sigma, scale @ scale.T/2, rtol=2e-15)
        assert_allclose(output.mean_hbar, 0., atol=1e-14)
        assert_allclose(output.V/hbar**2, 0., atol=1e-14)

    def test_schott_frequency_score(self):
        def score_integrand(log_x):
            x = np.exp(log_x)
            F, F_prime = schott_shape(x)
            return F, F*(x*F_prime/F)**2

        number = quad(lambda u: score_integrand(u)[0], -65., np.log(70.))[0]
        score_second = quad(lambda u: score_integrand(u)[1], -65., np.log(70.))[0]/number
        assert_allclose(number, F_NUMBER, rtol=2e-8)
        assert_allclose(score_second, FREQUENCY_SCORE_SECOND, rtol=2e-8)

    def test_schott_derivatives_at_fixed_laboratory_photon(self):
        def potentials(r, t):
            x, y, _ = r
            return -4e6*y+1e6*x*x, np.array([0., .3*x+2*x*x, t*1e8*x])

        source = Potential(potentials, length_scale=.1, time_scale=1e-9)
        r = np.array([.04, .02, -.03])
        t = 1.2e-9
        electron = Electron(20*MeV)
        pi_0 = electron.p_0*np.array([0., 1., 0.])
        p = pi_0-e*source.sample(r, t).A
        direction = np.array([.5/electron.gamma, 1., .3/electron.gamma])
        direction /= np.linalg.norm(direction)
        omega = 2.e14
        power, gradient = schott_spectrum(source, r, pi_0, t, omega, direction)
        self.assertGreater(power, 0)

        def spectral_power(Z):
            position, p_canonical = Z[:3], Z[3:]
            pi_kinetic = p_canonical+e*source.sample(position, t).A
            return schott_spectrum(source, position, pi_kinetic, t, omega, direction)[0]

        Z = np.r_[r, p]
        scales = np.r_[np.full(3, .01), np.full(3, electron.p_0/electron.gamma)]
        steps = np.diag(1e-4*scales)
        finite_difference = [(spectral_power(Z+step)-spectral_power(Z-step))/2e-4
                             for step in steps]
        assert_allclose(gradient*scales/power, np.array(finite_difference)/power,
                        rtol=2e-5, atol=1e-7)

    def test_four_modes_in_drift(self):
        line = Beamline([Drift(.1)])
        electron = Electron(60*MeV)
        packet = LaguerreGaussian(4, 3*um, .3*um)
        reference = line.propagate(electron, packet, samples=3)
        Sigma = reference.rest_linear.Sigma
        scales = np.sqrt(np.outer(np.diag(Sigma), np.diag(Sigma)))
        for mode in ("recoils", "simple", "full"):
            result = line.propagate(electron, packet, radiation=mode, samples=3, seed=3)
            with self.subTest(mode=mode):
                self.assertEqual(result.expected_photons, 0.)
                self.assertEqual(result.expected_radiated_energy, 0.)
                assert_allclose((result.rest_linear.Sigma-Sigma)/scales, 0., atol=1e-11)
                assert_allclose(result.rest_linear.mean_hbar, reference.rest_linear.mean_hbar,
                                atol=1e-10)
                assert_allclose(result.rest_linear.variance_hbar2, reference.rest_linear.variance_hbar2,
                                atol=1e-10)

    def test_dipole_recoils_and_gaussian_channels(self):
        electron = Electron(200*MeV)
        packet = LaguerreGaussian(8, 3*um, .3*um)
        theta, a = 35*deg, 10*mm
        rho = .325/theta
        line = Beamline([Drift(40*a), Dipole(electron.p_0/(e*rho), rho, theta, a), Drift(40*a)])
        reference, recoils, simple, full = (
            line.propagate(electron, packet, samples=5, radiation=mode, histories=20_000, seed=82)
            for mode in ("none", "recoils", "simple", "full")
        )
        self.assertAlmostEqual(simple.expected_photons, 2.5233, places=3)
        assert_allclose(simple.expected_radiated_energy/e, 24.507, rtol=1e-4)
        assert_allclose(full.final.pi_0, simple.final.pi_0, rtol=3e-7, atol=1e-27)
        assert_allclose(full.final.r_0, simple.final.r_0, rtol=3e-8, atol=1e-12)
        self.assertLess(simple.final.K, reference.final.K)
        self.assertLess(simple.symplectic_error, 1e-7)
        self.assertIsNone(full.symplectic_error)
        self.assertGreater(full.cp_min_eigenvalue, 0.)
        self.assertGreaterEqual(simple.cp_min_eigenvalue, -1e-11)
        self.assertTrue(np.any(full.final._commutator_defect))
        with self.assertRaises(ValueError):
            full.final.wavefunction(np.zeros((1, 3)))

        assert_allclose(recoils.photon_count.mean(), simple.expected_photons, rtol=.025)
        assert_allclose(recoils.radiated_energy.mean(), simple.expected_radiated_energy, rtol=.05)
        assert_allclose(np.linalg.norm(recoils.photon_direction, axis=1), 1., atol=3e-15)
        extra_simple = simple.laboratory.Sigma[4, 4]-reference.laboratory.Sigma[4, 4]
        extra_mc = recoils.laboratory.Sigma[4, 4]-reference.laboratory.Sigma[4, 4]
        assert_allclose(extra_mc/extra_simple, 1., rtol=.07)
        change_W = simple.rest_linear.W-reference.rest_linear.W
        assert_allclose((recoils.rest_linear.W-reference.rest_linear.W)/change_W, 1., rtol=.1)
        assert_allclose(full.rest_linear.W, simple.rest_linear.W, rtol=1e-5)
        fifth_history = recoils.history(5)
        assert_allclose(fifth_history._offset, recoils.coherent.final._offset+recoils.displacements()[5],
                        rtol=1e-12, atol=1e-35)


class TransportTests(unittest.TestCase):
    def test_drift_and_axial_oam(self):
        electron = Electron(4.6*MeV)
        packet = LaguerreGaussian(-5, 3*um, .3*um)
        dt = .2/electron.v
        result = track(FieldSum(()), electron, packet, t_span=(0, dt), samples=3)
        gamma = electron.gamma
        S = np.eye(6)
        S[:3, 3:] = dt*np.diag([1, gamma**-2, 1])/(gamma*m_e)
        assert_allclose(result.final.S, S, rtol=1e-13, atol=1e-14)
        assert_allclose(result.final_rest.mean_hbar, [0, packet.ell, 0], atol=1e-10)
        self.assertLess(result.final_rest.variance_hbar2[1], 1e-18)
        expected = sqrt(np.trace(result.initial.laboratory.Sigma[3:, 3:])
                        +sum(result.initial.laboratory.mean_pi**2))/(gamma*m_e*c)
        assert_allclose(result.max_epsilon_p, expected, rtol=1e-12)

    def test_waist_position_in_free_drift(self):
        electron = Electron(4.6*MeV)
        packet = LaguerreGaussian(3, 1*um, .3*um)
        distance = .15
        result = Beamline([Drift(distance)]).propagate(electron, packet, waist_distance=distance, samples=3)
        waist = result.final.free_rest()
        assert_allclose(waist.rms_sizes/um, [1/sqrt(2), .3, 1/sqrt(2)], rtol=1e-9)
        self.assertGreater(result.initial.laboratory.rms_sizes[0], result.final.laboratory.rms_sizes[0])

    def test_full_boost_for_compact_packet(self):
        lambda_C = hbar/(m_e*c)
        packet = LaguerreGaussian(8, 60*lambda_C, 10*lambda_C)
        result = track(FieldSum(()), Electron(20*MeV), packet,
                       t_span=(0, 1e-17), samples=2, boost_order=18)
        rounded = result.initial.free_rest()
        assert_allclose(rounded.rms_sizes/lambda_C, [60/sqrt(2), 10, 60/sqrt(2)], rtol=2e-8)
        assert_allclose(rounded.mean_hbar, [0, 8, 0], atol=1e-9)
        assert_allclose(rounded.variance_hbar2, [5.125, 0, 5.125], atol=2e-7)
        linear_rms = result.initial.rest_linear.rms_sizes[1]/lambda_C
        self.assertGreater(abs(linear_rms-10), .04)
        self.assertLess(result.input_projection_loss, 1e-10)

    def test_wavefunction_at_rest(self):
        packet = LaguerreGaussian(-3, 2*um, .5*um)
        result = track(FieldSum(()), Electron(0.), packet, t_span=(0, 1e-13), samples=2)
        q = um*np.array([[.6, .2, -.5], [0, 0, 0], [-.7, -.2, .2]])
        x, y, z = q.T
        w, R = packet.w, packet.R_parallel
        expected = ((x+1j*z)/w)**3*np.exp(-(x*x+z*z)/(2*w*w)-y*y/(4*R*R))
        expected /= sqrt(6*pi)*w*(2*pi*R*R)**.25
        assert_allclose(result.initial.wavefunction(q), expected, rtol=1e-13, atol=1e-10)

    def test_time_dependent_gauge(self):
        class PureGauge:
            length_scale = np.inf
            time_scale = 1e-9

            def sample(self, r, t):
                M_dot = np.array([[0., .3, .2], [.3, -.4, .1], [.2, .1, .2]])/self.time_scale
                M = np.diag([.04, .07, .09])+t*M_dot
                return FieldSample(-r @ M_dot @ r/2, M @ r, -M_dot @ r, M,
                                   -M_dot, np.zeros((3, 3, 3)), M_dot @ r)

        packet = LaguerreGaussian(4, 3*um, .3*um)
        args = (Electron(4.6*MeV), packet)
        options = dict(t_span=(0, .7e-9), samples=3)
        empty = track(FieldSum(()), *args, **options)
        gauged = track(PureGauge(), *args, **options)
        assert_allclose(gauged.final.r_0, empty.final.r_0, atol=1e-14)
        assert_allclose(gauged.final_rest.variance_hbar2, empty.final_rest.variance_hbar2, atol=1e-10)
        assert_allclose(gauged.max_epsilon_p, empty.max_epsilon_p, rtol=1e-11)

    def test_dipole_fringe_overlap_and_continuation(self):
        a, rho, theta = 2*mm, .5, .3
        B_0 = .06
        magnets = (Dipole(B_0, rho, theta, a), Dipole(-B_0, rho, -theta, a))
        line = Beamline(magnets)
        _, origin, axes = line.sections[1]
        for s in (-2*a, a/2, 2*a):
            r = origin+s*axes[:, 1]
            assert_allclose(line.field.sample(r, 0).B,
                            [0, 0, -B_0*np.tanh(s/(2*a))], atol=1e-12)
        for z in (a/4, .75*a):
            local = magnets[0].local_sample(np.array([0., 0., z]), 0)
            assert_allclose(np.trace(local.gradient_B), 0., atol=1e-12)
            if z < a/2:
                assert_allclose(local.gradient_B, local.gradient_B.T, atol=1e-12)
        self.assertGreater(abs(magnets[0].local_sample(np.array([0., 0., .75*a]), 0).B[1]), 0)
        assert_allclose(magnets[0].local_sample(np.array([0., 0., 1.05*a]), 0).B, 0)
        # При pi вход и выход пересекают одну и ту же грань.
        half_turn = Dipole(B_0, rho, pi, a)
        assert_allclose(half_turn.local_sample(np.array([0., -40*a, 0.]), 0).B, 0, atol=1e-15)
        assert_allclose(half_turn.local_sample(np.array([-2*rho, 40*a, 0.]), 0).B, [0, 0, B_0])

    def test_quadrupole_thin_limit(self):
        a, length, G = .28*mm, 5*mm, 1.
        packet = LaguerreGaussian(6, 3*um, .3*um)
        line = Beamline([Drift(34*a), Quadrupole(G, length, a), Drift(34*a)])
        result = line.propagate(Electron(4.6*MeV), packet, samples=11)
        thin_W = e*G*length*packet.R_perp**2*sqrt((packet.n+2)/(packet.n+1))
        thin_W /= sqrt(2)*packet.n*hbar
        assert_allclose(result.final_rest.W, thin_W, rtol=3e-3)
        assert_allclose(result.final_rest.mean_hbar, [0, packet.ell, 0], atol=.01)
        self.assertLess(result.symplectic_error, 1e-8)

    def test_solenoid_kinetic_projection(self):
        a = 1.2*mm
        line = Beamline([Drift(33*a), Solenoid(.02, .03, a), Drift(33*a)])
        result = line.propagate(Electron(4.6*MeV), LaguerreGaussian(5, 3*um, .3*um), samples=9)
        inside = result.points[len(result.points)//2]
        self.assertGreater(inside.rest_linear.variance_hbar2[1], .01)
        assert_allclose(result.final_rest.mean_hbar, [0, 5, 0], atol=2e-8)
        self.assertLess(result.final_rest.variance_hbar2[1], 1e-16)
        with self.assertRaisesRegex(ValueError, "Свободный буст"):
            inside.free_rest()

    def test_rf_energy_and_variation_in_oblique_orbit(self):
        a = 2*mm
        before = 34*a
        electron = Electron(4.6*MeV)
        omega = 2*pi*2.856e9
        rf = RFCavity(4e6, .06, a, omega, k=omega/c, phase=-omega*before/electron.v)
        line = Beamline([Drift(before), rf, Drift(before)])
        result = line.propagate(electron, LaguerreGaussian(3, 3*um, .3*um),
                                incidence=Incidence(alpha=.5e-3, beta=.3e-3), samples=11)
        assert_allclose((result.final.K-electron.K)/(e*rf.E_acc*rf.length), 1., atol=1e-4)

        # Дифференцируем независимые решения полной классической задачи
        # между теми же двумя лабораторными временами.
        start, end = result.initial, result.final
        scale = np.r_[np.full(3, .1), np.full(3, electron.p_0)]
        t_duration = end.t-start.t

        def rhs(u, coordinates):
            r, momentum = (coordinates*scale).reshape(2, 3)
            velocity = c*momentum/np.sqrt((m_e*c)**2+momentum @ momentum)
            field = line.field.sample(r, start.t+t_duration*u)
            force = -e*(field.E+np.cross(velocity, field.B))
            return t_duration*np.r_[velocity, force]/scale

        initial = np.r_[start.r_0, start.pi_0]/scale

        def end_at(value):
            return solve_ivp(rhs, [0., 1.], value, rtol=2e-11, atol=8e-13,
                             method="DOP853", max_step=.018).y[:, -1]

        T_in = _kinetic_conversion(start.field.A_prime)
        T_out = _kinetic_conversion(end.field.A_prime)
        M = (T_out @ end.S @ np.linalg.inv(T_in))*scale[None, :]/scale[:, None]
        for j in (0, 1, 4):
            step = 1e-5*np.eye(6)[j]
            column = (end_at(initial+step)-end_at(initial-step))/(2e-5)
            assert_allclose(column, M[:, j], atol=3e-7, rtol=3e-5)

    def test_potential_with_scalar_part(self):
        V_0, a, midpoint = 4e4, .004, .04
        potentials = Potential(
            lambda r, t: (V_0*np.exp(-((r[1]-midpoint)/a)**2/2), np.zeros(3)), a
        )
        electron = Electron(1*MeV)
        r = track(potentials, electron, LaguerreGaussian(0, 3*um, .3*um),
                  t_span=(0., 2*midpoint/electron.v), samples=7)
        phi = np.array([point.field.Phi for point in r.points])
        K = np.array([point.K for point in r.points])
        assert_allclose((K-e*phi)/MeV, electron.K/MeV, atol=4e-8)
        self.assertGreater(K.max()-electron.K, .03*MeV)

    def test_rest_slice_against_orbit_intersections(self):
        gamma = 3.
        v = c*sqrt(1-gamma**-2)
        v_0 = np.array([0, v, 0])
        tangent = np.array([0., 1., 0.])
        E = np.array([3e6, 2e6, -1e6])
        B = np.array([.01, .03, .05])
        force = -e*(E+np.cross(v_0, B))
        P, _ = _rest_slice(gamma, v_0, tangent, force)
        q_scale, dt_scale = um, 1e-13
        p_scale = 1e-4*m_e*c
        pi_0 = gamma*m_e*v_0
        perturbation = np.array([.3, .8, -.4, .7, -.5, .4])

        def intersection(amplitude):
            q, dp = (amplitude*perturbation).reshape(2, 3)
            initial_p = pi_0+p_scale*dp

            def rhs(u, value):
                momentum = initial_p+p_scale*value[3:]
                _, velocity, _ = _kinematics(momentum)
                return dt_scale*np.r_[velocity/q_scale, -e*(E+np.cross(velocity, B))/p_scale]

            sign = np.sign(amplitude)
            ray = solve_ivp(rhs, (0, sign*.4), np.r_[q, np.zeros(3)], dense_output=True,
                            atol=1e-13, rtol=1e-12)

            def time_star(u):
                return u-dt_scale**-1*v_0 @ (q_scale*ray.sol(u)[:3])/c**2

            u = brentq(time_star, min(0, sign*.4), max(0, sign*.4), xtol=1e-15)
            r = q_scale*ray.sol(u)[:3]
            momentum = initial_p+p_scale*ray.sol(u)[3:]
            energy = c*np.sqrt((m_e*c)**2+momentum @ momentum)
            r[1] /= gamma
            momentum[1] = gamma*(momentum[1]-v*energy/c**2)
            return np.r_[r, momentum]

        step = .03
        difference = (intersection(step)-intersection(-step))/(2*step)
        scale = np.r_[np.full(3, q_scale), np.full(3, p_scale)]
        assert_allclose(difference/scale, (P @ (scale*perturbation))/scale,
                        rtol=1e-7, atol=2e-9)


class RecoilTests(unittest.TestCase):
    def test_angular_spectrum_moments(self):
        rng = np.random.default_rng(180)
        x, u = _sample_spectrum(rng, 200_000)
        # Аналитические моменты углового спектра из J.6.
        for sample, expected in (
            (x, 8/(15*sqrt(3))), (x**2, 11/27), ((x*u)**2, 13/135),
            (x**4, 1309/405), (x**4*u**2, 133/405), ((x*u)**4, 49/405),
        ):
            error = sample.std()/sqrt(len(sample))
            self.assertLess(abs(sample.mean()-expected), 5*error)

    def test_center_of_mixture_and_oam_variance(self):
        result = track(FieldSum(()), Electron(0.), LaguerreGaussian(0, 3*um, .3*um),
                       t_span=(0., 1e-13), samples=2)
        coherent = result.initial.laboratory
        # Половина пакетов без фотона, четверть с каждым из двух сдвигов.
        # Для двух смещённых центров L_y = -d_x*d_pi_z.
        d_x, d_pi_z = um, hbar/um
        d = np.array([d_x, 0., 0., 0., 0., d_pi_z])
        mixture = _mixture(coherent, np.array([np.zeros(6), np.zeros(6), d, -d]))
        assert_allclose(mixture.mean_hbar[1], -0.5, atol=1e-14)
        delta_V_yy = (d_pi_z**2*coherent.Sigma[0, 0]+d_x**2*coherent.Sigma[5, 5])/2
        delta_V_yy += (d_x*d_pi_z)**2/4
        assert_allclose(mixture.variance_hbar2[1],
                        coherent.variance_hbar2[1]+delta_V_yy/hbar**2, rtol=1e-14)

    def test_drift_has_no_recoils(self):
        result = Beamline([Drift(.1)]).propagate(
            Electron(60*MeV), LaguerreGaussian(2, 3*um, .3*um), samples=3
        )
        recoil = synchrotron_recoils(result, 10, seed=1)
        self.assertEqual(recoil.expected_photons, 0)
        assert_allclose(recoil.displacements(), 0, atol=0.)
        assert_allclose(recoil.laboratory.variance_hbar2, result.final.laboratory.variance_hbar2)
        assert_allclose(recoil.rest_linear.mean_hbar, result.final.rest_linear.mean_hbar)

    def test_poisson_recoils_in_draft_dipole(self):
        electron = Electron(200*MeV)
        rho, a = .53204, 10*mm
        tail = 32*a
        line = Beamline([Drift(tail), Dipole(electron.p_0/(e*rho), rho, 35*deg, a), Drift(tail)])
        result = line.propagate(electron, LaguerreGaussian(64, 3*um, .3*um),
                                waist_distance=tail, samples=9)
        histories = 100_000
        recoil = synchrotron_recoils(result, histories, seed=42, angular=False)
        assert_allclose(recoil.expected_photons, 2.5, atol=.05, rtol=0.)
        loss_error = sqrt(recoil.expected_radiated_energy_variance/histories)
        self.assertLess(abs(recoil.radiated_energy.mean()-recoil.expected_radiated_energy), 5*loss_error)
        assert_allclose(recoil.rest_linear.W-result.final.rest_linear.W, 3.7e-4, rtol=.05)
        self.assertTrue(not recoil.displacements(0).any())
        self.assertGreater(np.sum(recoil.photon_count == 0), 0)
        emitted = int(recoil.photon_history[0])
        assert_allclose(recoil.history(emitted).laboratory.variance_hbar2,
                        result.final.laboratory.variance_hbar2, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
