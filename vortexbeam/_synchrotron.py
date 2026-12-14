"""Локальный спектр кривизны и его моменты по формулам (4)–(10), (18), (24)."""

from dataclasses import dataclass
from math import exp, isfinite, log, pi, sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.constants import epsilon_0
from scipy.integrate import quad
from scipy.special import gamma as gamma_function, kv, kve

from .units import c, e, hbar, m_e


F_POWER = 8*pi/(9*sqrt(3))      # ∫ F(x) dx
F_NUMBER = 5*pi/3              # ∫ F(x) dx/x
MEAN_X = F_POWER/F_NUMBER
MEAN_X2 = 11/27
# ∫ F(x) [x F'(x)/F(x)]² d(log x) / F_NUMBER.
FREQUENCY_SCORE_SECOND = 0.3036329661


def schott_shape(x):
    """Функция F(x) и её производная по x=ω/ω_c из (24). x — положительный скаляр."""
    if not isfinite(x) or x <= 0:
        raise ValueError("x должен быть конечным и положительным.")
    if x < 1e-8:
        F = 2**(2/3)*gamma_function(2/3)*x**(1/3)
        return F, F/(3*x)
    if x <= 1:
        integral = quad(lambda u: exp(u)*kv(5/3, exp(u)), log(x), log(70.),
                        epsabs=0., epsrel=1e-10)[0]
        return x*integral, integral-x*kv(5/3, x)
    # Выносим exp(-x) из интеграла, чтобы вычислять и экспоненциальный хвост.
    integral = quad(lambda u: exp(-u)*kve(5/3, x+u), 0., 70.,
                    epsabs=0., epsrel=1e-10)[0]
    return exp(-x)*x*integral, exp(-x)*(integral-x*kve(5/3, x))


@dataclass(frozen=True)
class _LocalSpectrum:
    gamma: float
    beta: float
    tangent: np.ndarray
    e_1: np.ndarray
    force: np.ndarray
    force_perp: float
    power: float
    omega_c: float

    @property
    def axes(self):
        return np.column_stack((self.e_1, np.cross(self.tangent, self.e_1), self.tangent))

    @property
    def photon_rate(self):
        return self.power/(hbar*self.omega_c) * F_NUMBER/F_POWER

    @property
    def b(self):
        return -self.power*self.beta/c * self.tangent


def _local_spectrum(momentum, gamma, velocity, force):
    """Спектр поперечного ускорения. Нет кривизны — нет источника фотонов."""
    p = np.linalg.norm(momentum)
    if p == 0:
        return None
    tangent = momentum/p
    force_perp = np.cross(tangent, np.cross(force, tangent))
    magnitude = np.linalg.norm(force_perp)
    if magnitude == 0:
        return None
    speed = np.linalg.norm(velocity)
    curvature = magnitude/(p*speed)
    power = e**2*gamma**2*magnitude**2/(6*pi*epsilon_0*m_e**2*c**3)
    omega_c = 1.5*c*gamma**3*curvature
    return _LocalSpectrum(gamma, speed/c, tangent, force_perp/magnitude,
                          force, magnitude, power, omega_c)


def _spectrum_derivatives(source, r, t, sample, momentum, D_velocity, local, phase_map):
    """Производные по отклонениям (r,p)=phase_map @ z от опорной точки."""
    d_r = phase_map[:3]
    d_pi = phase_map[3:] + e*sample.A_prime @ d_r
    d_v = D_velocity @ d_pi

    gradient_E = -sample.Phi_second
    if isfinite(source.time_scale):
        dt = 3e-4*source.time_scale
        dA_prime_dt = (source.sample(r, t+dt).A_prime-source.sample(r, t-dt).A_prime)/(2*dt)
        gradient_E = gradient_E-dA_prime_dt
    d_B = sample.gradient_B @ d_r
    velocity = c*local.beta*local.tangent
    d_force = -e*(gradient_E @ d_r + np.cross(d_v.T, sample.B).T
                  + np.cross(velocity, d_B.T).T)

    tangent, e_1 = local.tangent, local.e_1
    d_log_p = tangent @ d_pi / np.linalg.norm(momentum)
    d_tangent = (np.eye(3)-np.outer(tangent, tangent)) @ d_pi / np.linalg.norm(momentum)
    d_force_parallel = tangent @ d_force + local.force @ d_tangent
    d_force_perp = d_force-np.outer(tangent, d_force_parallel)-(tangent @ local.force)*d_tangent
    d_e_1 = (np.eye(3)-np.outer(e_1, e_1)) @ d_force_perp / local.force_perp
    d_log_force_perp = e_1 @ d_force_perp / local.force_perp
    d_log_gamma = local.beta**2*d_log_p
    d_beta = local.beta/local.gamma**2*d_log_p
    d_log_power = 2*(d_log_gamma+d_log_force_perp)
    # ω_c ∝ γ³ |F_perp|/(p |v|),  |v|=p/(γ m).
    d_log_omega_c = 4*d_log_gamma+d_log_force_perp-2*d_log_p
    return d_tangent, d_e_1, d_log_gamma, d_beta, d_log_power, d_log_omega_c


# Квадратура в переменной аберрации mu', чтобы разрешить конус шириной 1/γ.
_mu, _weights = leggauss(24)
_phi = 2*pi*(np.arange(48)+.5)/48
_MU = np.repeat(_mu, len(_phi))
_COS_PHI = np.tile(np.cos(_phi), len(_mu))
_SIN_PHI = np.tile(np.sin(_phi), len(_mu))
_WEIGHTS = np.repeat(_weights, len(_phi))*2*pi/len(_phi)


def _angular_nodes(mu_prime, cos_phi, sin_phi, gamma, beta):
    boosted = 1+beta*mu_prime
    sin_theta = np.sqrt(1-mu_prime**2)/(gamma*boosted)
    direction = np.stack((sin_theta*cos_phi, sin_theta*sin_phi,
                          (mu_prime+beta)/boosted), axis=-1)
    lam = np.sqrt(1-mu_prime**2)*cos_phi
    return direction, boosted, lam


def _angular_gradient(local, direction, n_3, d, lam, derivatives):
    """∂ ln W / ∂ z при фиксированном лабораторном направлении n из (8)."""
    d_tangent, d_e_1, d_log_gamma, d_beta, _, _ = derivatives
    d_log_d = -(n_3[..., None]*d_beta + local.beta*(direction @ d_tangent))/d[..., None]
    d_lam = (direction @ d_e_1)/(local.gamma*d[..., None])-lam[..., None]*(d_log_gamma+d_log_d)
    return -4*d_log_gamma - 3*d_log_d - (2*lam/(1-lam**2))[..., None]*d_lam


def schott_spectrum(source, r, pi_0, t, omega, direction):
    """Двойная плотность мощности dP/(dω dΩ) и её градиент по (r,p) в СИ.

    Входной pi_0 — кинетический импульс. При дифференцировании координат
    фиксирован p=pi_0-eA. ω и единичное лабораторное направление фиксированы.
    """
    if not isfinite(omega) or omega <= 0:
        raise ValueError("omega должна быть конечной и положительной.")
    r, pi_0, direction = (np.asarray(v, dtype=float) for v in (r, pi_0, direction))
    if direction.shape != (3,) or not np.isclose(np.linalg.norm(direction), 1.):
        raise ValueError("direction должен быть единичным вектором ЛСО.")
    sample = source.sample(r, t)
    gamma = sqrt(1+(pi_0 @ pi_0)/(m_e*c)**2)
    velocity = pi_0/(gamma*m_e)
    local = _local_spectrum(pi_0, gamma, velocity, -e*(sample.E+np.cross(velocity, sample.B)))
    if local is None:
        return 0., np.zeros(6)

    n_3 = np.clip(direction @ local.tangent, -1., 1.)
    # Устойчивая форма 1-β n_3 на оси конуса.
    d = 1/(gamma**2*(1+local.beta)) + local.beta*(1-n_3)
    lam = np.clip(direction @ local.e_1/(gamma*d), -1., 1.)
    if abs(lam) == 1:
        return 0., np.zeros(6)

    x = omega/local.omega_c
    F, F_prime = schott_shape(x)
    W = 3/(8*pi*gamma**4*d**3)*(1-lam**2)
    D_velocity = (np.eye(3)-np.outer(velocity, velocity)/c**2)/(gamma*m_e)
    derivatives = _spectrum_derivatives(source, r, t, sample, pi_0, D_velocity, local, np.eye(6))
    d_log_power, d_log_omega_c = derivatives[-2:]
    d_log_W = _angular_gradient(local, direction, n_3, np.asarray(d), np.asarray(lam), derivatives)
    prefactor = W*local.power/(local.omega_c*F_POWER)
    gradient = prefactor*(F*(d_log_power-d_log_omega_c+d_log_W)-x*F_prime*d_log_omega_c)
    return prefactor*F, gradient


def _radiation_matrices(local, phase_map_inverse, J, derivatives=None):
    """A_rad и D из (11), (37) в канонических переменных с [q,k]=i."""
    local_n, boosted, lam = _angular_nodes(_MU, _COS_PHI, _SIN_PHI, local.gamma, local.beta)
    lab_n = local_n @ local.axes.T
    weights = (3/(8*pi))*boosted*(1-lam**2)*_WEIGHTS  # W dΩ в переменной mu'.
    momentum_inverse = phase_map_inverse[:, 3:]
    kicks = -(hbar*local.omega_c/c)*(lab_n @ momentum_inverse.T)
    noise = local.photon_rate*MEAN_X2*(kicks.T @ (weights[:, None]*kicks))
    A_rad = np.zeros_like(noise)
    if derivatives is not None:
        d_tangent, _, _, d_beta, d_log_power, d_log_omega_c = derivatives
        d_b = -local.power/c*(np.outer(local.beta*local.tangent, d_log_power)
                              + local.beta*d_tangent+np.outer(local.tangent, d_beta))
        A_rad = momentum_inverse @ d_b

        d = 1/(local.gamma**2*boosted)
        d_log_W = _angular_gradient(local, lab_n, local_n[:, 2], d, lam, derivatives)
        score = d_log_power-d_log_omega_c+d_log_W
        # Частотный член -x F'/F * d ln ω_c. Его среднее в фотонной мере равно 0.
        gram = score.T @ (weights[:, None]*score)
        gram += FREQUENCY_SCORE_SECOND*np.outer(d_log_omega_c, d_log_omega_c)
        noise += local.photon_rate/4*(J @ gram @ J.T)
    return A_rad, noise
