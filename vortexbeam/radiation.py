"""Монте-Карло независимых фотонных отдач в квадратичном переносе."""

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from math import gamma as gamma_function
from math import pi, sqrt
from numbers import Integral

import numpy as np
from scipy.constants import fine_structure
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.special import kv

from ._synchrotron import MEAN_X, MEAN_X2, _angular_nodes, _local_spectrum
from .packet import Observables
from .transport import _block_rotation, _kinetic_conversion
from .units import c, hbar, m_e


@lru_cache(maxsize=2)
def _xi_distribution(nu):
    """Таблица CDF для плотности xi K_nu(xi)^2.

    z=xi^(2/3) убирает интегрируемую особенность при xi=0.
    Верхний хвост экспоненциально мал при xi>30.
    """
    z = np.linspace(0., 30.**(2/3), 4097)
    xi = z**1.5
    density = np.zeros_like(z)
    density[1:] = 1.5*np.sqrt(z[1:])*xi[1:]*kv(nu, xi[1:])**2
    if nu == 2/3:
        density[0] = 1.5*2**(-2/3)*gamma_function(2/3)**2
    cdf = cumulative_trapezoid(density, z, initial=0.)
    return cdf/cdf[-1], z


def _sample_spectrum(rng, size):
    """Совместные x=epsilon_gamma/epsilon_c и u=gamma*psi из J.6.

    Подстановка xi=x(1+u²)^(3/2)/2 разделяет два слагаемых спектра.
    Их веса 4/5 и 1/5. Для theta=atan(u) плотности угла пропорциональны
    1 и sin(theta)² соответственно.
    """
    first_polarization = rng.random(size) < 0.8
    xi = np.empty(size)
    theta = np.empty(size)
    for selected, nu in [(first_polarization, 2/3), (~first_polarization, 1/3)]:
        count = np.count_nonzero(selected)
        cdf, z = _xi_distribution(nu)
        xi[selected] = np.interp(rng.random(count), cdf, z)**1.5
        if nu == 2/3:
            theta[selected] = rng.uniform(-pi/2, pi/2, count)
        else:
            # Интеграл плотности sin(theta)^2 на [-pi/2, pi/2].
            angle = np.linspace(-pi/2, pi/2, 4097)
            angle_cdf = .5+(angle-np.sin(2*angle)/2)/pi
            theta[selected] = np.interp(rng.random(count), angle_cdf, angle)
    x = 2*xi*np.cos(theta)**3
    return x, np.tan(theta)


def _sample_time(rng, times, rate, count):
    """Обращение интеграла кусочно-линейной интенсивности."""
    cdf = cumulative_trapezoid(rate, times, initial=0.)
    target = cdf[-1]*rng.random(count)
    left = np.searchsorted(cdf, target, side="right")-1
    left = np.minimum(left, len(times)-2)
    dt = times[left+1]-times[left]
    rate_left = rate[left]
    rate_change = rate[left+1]-rate_left
    mass = (target-cdf[left])/dt
    # rate_left*f + rate_change*f²/2 = mass.
    denominator = rate_left+np.sqrt(np.maximum(rate_left**2+2*rate_change*mass, 0.))
    fraction = np.zeros(count)
    np.divide(2*mass, denominator, out=fraction, where=denominator > 0)
    fraction = np.clip(fraction, 0., 1.)
    return times[left]+fraction*dt, left, fraction


def _mixture(coherent, shifts):
    """ОУМ и ковариация смеси копий пакета, центрированных вместе."""
    mean_shift = shifts.mean(axis=0)
    centered = shifts-mean_shift
    d_q, d_pi = centered[:, :3], centered[:, 3:]

    # L = L_coh + q×d_pi + d_q×pi + d_q×d_pi.
    # Члены, линейные по одному d, исчезают при усреднении.
    basis = np.eye(3)[None, :, :]
    B_q = np.cross(basis, d_pi[:, None, :]).transpose(0, 2, 1)
    B_pi = np.cross(d_q[:, None, :], basis).transpose(0, 2, 1)
    B = np.concatenate((B_q, B_pi), axis=2)
    extra_covariance = np.einsum("hia,ab,hjb->ij", B, coherent.Sigma, B, optimize=True)

    L_shift = np.cross(d_q, d_pi)
    mean_L_shift = L_shift.mean(axis=0)
    L_shift -= mean_L_shift
    n = len(shifts)
    return Observables(
        coherent.mean_r+mean_shift[:3],
        coherent.mean_pi+mean_shift[3:],
        coherent.Sigma+centered.T @ centered/n,
        coherent.mean_L+mean_L_shift,
        coherent.V+(extra_covariance+L_shift.T @ L_shift)/n,
    )


@dataclass(frozen=True)
class RecoilResult:
    """Реализации на общей опорной траектории и общем срезе наблюдения."""

    coherent: object
    histories: int
    photon_history: np.ndarray
    photon_time: np.ndarray
    photon_energy: np.ndarray
    photon_angle: np.ndarray
    expected_photons: float
    expected_radiated_energy: float
    expected_radiated_energy_variance: float
    max_critical_fraction: float
    _entrance_displacement: np.ndarray
    photon_direction: np.ndarray | None = None

    @property
    def radiation(self):
        return "recoils"

    @property
    def max_epsilon_p(self):
        """Оценка по вторым моментам распределения отдач вдоль линии."""
        return self.coherent.max_epsilon_p

    @cached_property
    def photon_count(self):
        """Число фотонов в каждой истории, включая нули."""
        return np.bincount(self.photon_history, minlength=self.histories)

    @cached_property
    def radiated_energy(self):
        """Сумма энергий фотонов в каждой истории [Дж]."""
        return np.bincount(self.photon_history, weights=self.photon_energy,
                           minlength=self.histories)

    def displacements(self, index=-1):
        """Лабораторные канонические сдвиги (q, k) в выбранной точке."""
        point = self.coherent.points[index]
        occurred = self.photon_time <= point.t
        entrance = np.zeros((self.histories, 6))
        np.add.at(entrance, self.photon_history[occurred],
                  self._entrance_displacement[occurred])
        shifts = entrance @ point.S.T
        if point._mean_recoil is not None:
            shifts -= point._mean_recoil
        return shifts

    def observables_at(self, index=-1, *, rest=False):
        """ОУМ смеси в ЛСО или через линейный сопутствующий срез."""
        point = self.coherent.points[index]
        conversion = _kinetic_conversion(point.field.A_prime)
        if rest:
            P, _ = point._slice
            conversion = P @ conversion
        conversion = _block_rotation(point.axes.T) @ conversion
        coherent = point.rest_linear if rest else point.laboratory
        return _mixture(coherent, self.displacements(index) @ conversion.T)

    @cached_property
    def laboratory(self):
        return self.observables_at()

    @cached_property
    def rest_linear(self):
        return self.observables_at(rest=True)

    def history(self, index):
        """Пакет одной истории на выходе. Позволяет запросить wavefunction и free_rest."""
        index = range(self.histories)[index]
        point = self.coherent.final
        entrance_shift = self._entrance_displacement[self.photon_history == index].sum(axis=0)
        displacement = point.S @ entrance_shift
        if point._mean_recoil is not None:
            displacement -= point._mean_recoil
        return replace(point, _offset=point._offset+displacement)

    def plot_oam_transport(self):
        rest_moments, epsilon_p = [], []
        for i, point in enumerate(self.coherent.points):
            rest_moments.append(self.observables_at(i, rest=True))
            lab = self.observables_at(i)
            p_squared = np.trace(lab.Sigma[3:, 3:])+lab.mean_pi @ lab.mean_pi
            epsilon_p.append(sqrt(max(0., p_squared))/(point.gamma*m_e*c))
        return self.coherent._plot_oam_transport(rest_moments, epsilon_p)


def _sample_directions(rng, gamma, beta):
    """Выбор конуса Лиенара в переменных mu', phi из угловой квадратуры."""
    local_n = np.empty((len(gamma), 3))
    pending = np.arange(len(gamma))
    while len(pending):
        mu_prime = rng.uniform(-1., 1., len(pending))
        phi = rng.uniform(0., 2*pi, len(pending))
        directions, boosted, lam = _angular_nodes(mu_prime, np.cos(phi), np.sin(phi),
                                                 gamma[pending], beta[pending])
        selected = rng.random(len(pending)) < .5*boosted*(1-lam**2)
        local_n[pending[selected]] = directions[selected]
        pending = pending[~selected]
    return local_n


def _local_spectrum_recoils(result, histories, seed):
    """Сэмплируем то же ядро, которое даёт простой шум в (41)."""
    times = result._integration_times
    rate = np.zeros(len(times))
    epsilon_c = np.zeros(len(times))
    gamma = np.empty(len(times))
    beta = np.empty(len(times))
    axes = np.zeros((len(times), 3, 3))
    response = np.zeros((len(times), 6, 3))
    for i, time in enumerate(times):
        point = result.at_time(time)
        gamma[i], velocity, _ = point._kinematics
        beta[i] = np.linalg.norm(velocity)/c
        local = _local_spectrum(point.pi_0, gamma[i], velocity, point._force)
        if local is not None:
            rate[i] = local.photon_rate
            epsilon_c[i] = hbar*local.omega_c
            axes[i] = local.axes
            # S^(-1)(0,-n/c)^T — отклик во входных переменных на единицу энергии.
            response[i] = np.vstack((point.S[:3, 3:].T, -point.S[:3, :3].T)) @ axes[i]/c

    expected_photons = trapezoid(rate, times)
    expected_energy = MEAN_X*trapezoid(rate*epsilon_c, times)
    energy_variance = MEAN_X2*trapezoid(rate*epsilon_c**2, times)
    rng = np.random.default_rng(seed)
    photon_history = np.repeat(np.arange(histories), rng.poisson(expected_photons, size=histories))
    n_photons = len(photon_history)
    photon_time = np.empty(0)
    photon_energy = np.empty(0)
    photon_angle = np.empty(0)
    photon_direction = np.empty((0, 3))
    entrance_displacement = np.empty((0, 6))
    if n_photons:
        photon_time, left, fraction = _sample_time(rng, times, rate, n_photons)
        right = left+1
        x, _ = _sample_spectrum(rng, n_photons)
        photon_energy = x*((1-fraction)*epsilon_c[left]+fraction*epsilon_c[right])
        gamma_emission = (1-fraction)*gamma[left]+fraction*gamma[right]
        beta_emission = (1-fraction)*beta[left]+fraction*beta[right]
        local_n = _sample_directions(rng, gamma_emission, beta_emission)
        photon_angle = np.arcsin(local_n[:, 1])
        # На границе нулевой интенсивности базис берём со стороны поля.
        left_frame = np.where(rate[left] > 0., left, right)
        right_frame = np.where(rate[right] > 0., right, left)
        f = fraction[:, None, None]
        rotation = (1-f)*axes[left_frame]+f*axes[right_frame]
        at_emission = (1-f)*response[left_frame]+f*response[right_frame]
        photon_direction = (rotation @ local_n[..., None])[..., 0]
        direction_norm = np.linalg.norm(photon_direction, axis=1)
        photon_direction /= direction_norm[:, None]
        kicks_per_energy = (at_emission @ local_n[..., None])[..., 0]/direction_norm[:, None]
        entrance_displacement = photon_energy[:, None]*kicks_per_energy

    return RecoilResult(result, histories, photon_history, photon_time, photon_energy, photon_angle,
                        float(expected_photons), float(expected_energy), float(energy_variance),
                        float(np.max(epsilon_c/(gamma*m_e*c**2))), entrance_displacement,
                        photon_direction)


def synchrotron_recoils(result, histories=10_000, *, seed=None, angular=True):
    """Пуассоновские фотоны по локальному классическому спектру кривизны.

    Годится для релятивистской траектории с мягкой отдачей, когда изгиб
    меняется мало на длине формирования. Карта S общая для всех историй.
    angular=False сохраняет тот же спектр энергий с коллинеарной отдачей.
    """
    if result.radiation != "none":
        raise ValueError("synchrotron_recoils требует опорную траекторию с radiation='none'.")
    if isinstance(histories, bool) or not isinstance(histories, Integral) or histories <= 0:
        raise ValueError("histories должно быть положительным целым.")
    rng = np.random.default_rng(seed)
    times = result._integration_times
    if times is None:
        times = np.array([point.t for point in result.points])
        points = result.points
    else:
        points = (result.at_time(t) for t in times)
    count_rate = np.zeros(len(times))
    epsilon_c = np.zeros(len(times))
    gamma = np.empty(len(times))
    response = np.zeros((len(times), 2, 6))

    for i, point in enumerate(points):
        gamma[i], velocity, _ = point._kinematics
        speed = np.linalg.norm(velocity)
        if speed == 0:
            continue
        tangent = velocity/speed
        # t_hat × F даёт направление бинормали и модуль поперечной силы.
        transverse_force = np.cross(tangent, point._force)
        norm_force = np.linalg.norm(transverse_force)
        if norm_force == 0:
            continue
        binormal = transverse_force/norm_force
        curvature = norm_force/(gamma[i]*m_e*speed**2)
        epsilon_c[i] = 1.5*hbar*c*gamma[i]**3*curvature
        count_rate[i] = (5*fine_structure/(2*sqrt(3)))*gamma[i]*curvature*speed

        # Два импульсных отклика на единичную энергию и на energy*u.
        d_pi = -np.array([tangent/speed, binormal/(gamma[i]*c)])
        # S^(-1)(0, d_pi)^T = (-S_qp^T d_pi, S_qq^T d_pi)^T.
        response[i] = np.column_stack((-d_pi @ point.S[:3, 3:], d_pi @ point.S[:3, :3]))

    expected_photons = trapezoid(count_rate, times)
    expected_radiated_energy = (8/(15*sqrt(3)))*trapezoid(count_rate*epsilon_c, times)
    energy_variance = (11/27)*trapezoid(count_rate*epsilon_c**2, times)
    max_critical_fraction = np.max(epsilon_c/(gamma*m_e*c**2))

    counts = rng.poisson(expected_photons, size=histories)
    photon_history = np.repeat(np.arange(histories), counts)
    n_photons = len(photon_history)
    photon_time = np.empty(0)
    photon_energy = np.empty(0)
    photon_angle = np.empty(0)
    entrance_displacement = np.empty((0, 6))

    if n_photons:
        photon_time, left, f = _sample_time(rng, times, count_rate, n_photons)
        x, u = _sample_spectrum(rng, n_photons)
        photon_energy = x*((1-f)*epsilon_c[left]+f*epsilon_c[left+1])
        gamma_emission = (1-f)*gamma[left]+f*gamma[left+1]
        if not angular:
            u[:] = 0.
        photon_angle = u/gamma_emission
        at_emission = (1-f[:, None, None])*response[left]+f[:, None, None]*response[left+1]
        entrance_displacement = photon_energy[:, None]*(at_emission[:, 0]+u[:, None]*at_emission[:, 1])

    return RecoilResult(
        result, histories, photon_history, photon_time, photon_energy, photon_angle,
        float(expected_photons), float(expected_radiated_energy), float(energy_variance),
        float(max_critical_fraction), entrance_displacement,
    )
