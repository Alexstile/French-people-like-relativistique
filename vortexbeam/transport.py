"""Опорная траектория и квадратичный перенос в лабораторном времени."""

from dataclasses import dataclass, field
from functools import cached_property
from math import cos, inf, isfinite, pi, sin, sqrt
from numbers import Integral

import numpy as np
from scipy.integrate import solve_ivp

from ._synchrotron import _local_spectrum, _radiation_matrices, _spectrum_derivatives
from .fields import Dipole, Drift, FieldSum, PlacedField, Quadrupole, RFCavity, Solenoid, _positive
from .packet import _free_observables, _position_wavefunction, _prepare, _with_gaussian_noise
from .units import c, e, hbar, m_e


J = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])


def _vector(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"{name} должен быть конечным вектором формы (3,).")
    return value


def _unit(value, name):
    value = _vector(value, name)
    norm = np.linalg.norm(value)
    _positive(norm, name)
    return value/norm


def _beam_axes(tangent, vertical):
    y = _unit(tangent, "tangent")
    x = np.cross(y, vertical)
    if np.linalg.norm(x) < 1e-10:
        x = np.cross(y, np.eye(3)[np.argmin(abs(y))])
    x /= np.linalg.norm(x)
    return np.column_stack((x, y, np.cross(x, y)))


def _block_rotation(axes):
    zero = np.zeros((3, 3))
    return np.block([[axes, zero], [zero, axes]])


@dataclass(frozen=True)
class Electron:
    """Кинетическая энергия K [Дж] опорной частицы на входе."""

    K: float

    def __post_init__(self):
        if not isfinite(self.K) or self.K < 0:
            raise ValueError("K должна быть конечной неотрицательной энергией.")

    @property
    def gamma(self):
        return 1+self.K/(m_e*c**2)

    @property
    def p_0(self):
        u = self.K/(m_e*c**2)
        return m_e*c*sqrt(u*(u+2))

    @property
    def v(self):
        return self.p_0/(self.gamma*m_e)

    def orbit_radius(self, B_0):
        return self.p_0/(e*abs(B_0))


@dataclass(frozen=True)
class Incidence:
    """alpha к -x, beta к +z. Углы в радианах от проектной касательной."""

    alpha: float = 0.0
    beta: float = 0.0

    def __post_init__(self):
        if not (abs(self.alpha) < pi/2 and abs(self.beta) < pi/2):
            raise ValueError("Требуется |alpha|, |beta| < pi/2.")

    @property
    def direction(self):
        return np.array([-sin(self.alpha)*cos(self.beta),
                         cos(self.alpha)*cos(self.beta), sin(self.beta)])


def _kinematics(pi_0):
    gamma = sqrt(1+np.dot(pi_0, pi_0)/(m_e*c)**2)
    v_0 = pi_0/(gamma*m_e)
    D = (np.eye(3)-np.outer(v_0, v_0)/c**2)/(gamma*m_e)
    return gamma, v_0, D


def _hessian(v_0, D, sample):
    """Гессиан H_cl из драфта, порядок канонических переменных (q,k)."""
    A_prime = sample.A_prime
    # В производной v_0 фиксируется: C_ij = e ∂_i∂_j(v_0·A-Phi).
    C = e*(np.tensordot(v_0, sample.A_second, axes=1)-sample.Phi_second)
    H_qk = e*A_prime.T @ D
    H_qq = e*H_qk @ A_prime+C
    return np.block([[H_qq, H_qk], [H_qk.T, D]])


def _kinetic_conversion(A_prime):
    """(q, k) -> (q, d_1), d_1=k+e A_prime q."""
    conversion = np.eye(6)
    conversion[3:, :3] = e*A_prime
    return conversion


def _rest_slice(gamma, v_0, tangent, force):
    """Линеаризация пересечения орбит с t_*=0, затем буста импульсов.

    dt = gamma² v_0·q/c²; q_* = L q; pi_* = L_inv (d_1 + F_0 dt).
    Все три компоненты пока записаны в ориентации лабораторных осей.
    """
    parallel = np.outer(tangent, tangent)
    L = np.eye(3)+(gamma-1)*parallel
    L_inv = np.eye(3)+(1/gamma-1)*parallel
    dt_dq = gamma**2*v_0/c**2
    P = np.block([
        [L, np.zeros((3, 3))],
        [np.outer(L_inv @ force, dt_dq), L_inv],
    ])
    return P, dt_dq


def _field_strength(sample, extent=0):
    """В/м. Учитываем поперечный разброс даже на оси квадруполя."""
    return (np.linalg.norm(sample.E)+c*np.linalg.norm(sample.B)
            +extent*(np.linalg.norm(sample.Phi_second)+c*np.linalg.norm(sample.gradient_B)))


def _check_free(source, r_0, t, v_0, dt_dq, mean_q, Sigma_q, tolerance):
    """Проверка свободного участка на нескольких rms, включая наклонный срез."""
    eigenvalues, axes = np.linalg.eigh(Sigma_q)
    offsets = 4*axes*np.sqrt(np.maximum(eigenvalues, 0))[None, :]
    for q in [np.zeros(3), mean_q, *(mean_q+offsets.T), *(mean_q-offsets.T)]:
        dt = dt_dq @ q
        for fraction in (0., .5, 1.):
            sample = source.sample(r_0+q+v_0*(fraction*dt), t+fraction*dt)
            strength = _field_strength(sample)
            if strength > tolerance:
                raise ValueError(
                    f"Свободный буст требует слабого поля на всём пакете. "
                    f"Найдено |E|+c|B|={strength:.3g} В/м при допуске {tolerance:.3g} В/м. "
                    "Выберите свободное сечение дальше от поля."
                )


@dataclass(frozen=True)
class Diagnostics:
    epsilon_p: float
    epsilon_x: float
    epsilon_rho: float
    epsilon_omega: float
    aperture_ratio: float
    sigma_delta_t: float
    slice_field_change: float
    slice_velocity_change: float
    slice_position_error: float
    slice_boost_error: float

    @property
    def rest_slice_ratio(self):
        return max(self.slice_field_change, self.slice_velocity_change,
                   self.slice_position_error, self.slice_boost_error)

    def rest_linear_ok(self, limit=0.1):
        """Практический порог для графика. Локальные оценки дают сигнал о риске."""
        return self.aperture_ratio < 1 and self.rest_slice_ratio < limit


@dataclass(frozen=True)
class Point:
    """Состояние на лабораторном срезе t. S действует на канонические (q,k)."""

    t: float
    s: float
    r_0: np.ndarray
    pi_0: np.ndarray
    axes: np.ndarray
    S: np.ndarray
    det_phase: float
    _rows: np.ndarray = field(repr=False)
    _offset: np.ndarray = field(repr=False)
    _incoming: object = field(repr=False)
    _source: object = field(repr=False)
    _free_tol: float = field(repr=False)
    Y: np.ndarray | None = field(default=None, repr=False)
    _commutator_defect: np.ndarray | None = field(default=None, repr=False)
    _radiation_force: np.ndarray | None = field(default=None, repr=False)
    _mean_recoil: np.ndarray | None = field(default=None, repr=False)
    photons_expected: float = 0.
    energy_radiated_J: float = 0.

    @cached_property
    def _kinematics(self):
        return _kinematics(self.pi_0)

    @property
    def gamma(self):
        return self._kinematics[0]

    @property
    def K(self):
        u2 = np.dot(self.pi_0, self.pi_0)/(m_e*c)**2
        return m_e*c**2*u2/(self.gamma+1)

    @property
    def p_0(self):
        """Канонический опорный импульс в калибровке общего поля."""
        return self.pi_0-e*self.field.A

    @cached_property
    def field(self):
        return self._source.sample(self.r_0, self.t)

    @cached_property
    def _force(self):
        _, v_0, _ = self._kinematics
        return -e*(self.field.E+np.cross(v_0, self.field.B))

    @property
    def _trajectory_force(self):
        return self._force if self._radiation_force is None else self._force+self._radiation_force

    @cached_property
    def _kinetic(self):
        conversion = _kinetic_conversion(self.field.A_prime)
        return conversion @ self._rows, conversion @ self._offset

    def _observables(self, conversion):
        moment = self._incoming.observables(conversion @ self._rows, conversion @ self._offset)
        if self.Y is None:
            return moment
        omega = hbar*(conversion @ J @ conversion.T)
        defect = (np.zeros_like(J) if self._commutator_defect is None
                  else conversion @ self._commutator_defect @ conversion.T)
        return _with_gaussian_noise(moment, conversion @ self.Y @ conversion.T, omega, defect)

    @cached_property
    def laboratory(self):
        """Кинетические наблюдаемые в ЛСО. Оси повёрнуты вдоль опорного импульса."""
        rotation = _block_rotation(self.axes.T)
        return self._observables(rotation @ _kinetic_conversion(self.field.A_prime))

    @cached_property
    def _slice(self):
        gamma, v_0, _ = self._kinematics
        return _rest_slice(gamma, v_0, self.axes[:, 1], self._trajectory_force)

    @cached_property
    def rest_linear(self):
        """Сопутствующие моменты через линейное преобразование среза в поле."""
        P, _ = self._slice
        rotation = _block_rotation(self.axes.T)
        return self._observables(rotation @ P @ _kinetic_conversion(self.field.A_prime))

    def _require_pure(self):
        if self.Y is not None and np.any(self.Y):
            raise ValueError("Для состояния с радиационным шумом используйте laboratory или rest_linear.")

    def free_rest(self, order=None):
        """Сопутствующие моменты с полным свободным бустом на данном событии."""
        self._require_pure()
        gamma, v_0, _ = self._kinematics
        _, dt_dq = self._slice
        mean, Sigma_0 = self._incoming.moments
        mean_q = self._rows[:3] @ mean+self._offset[:3]
        Sigma_q = self._rows[:3] @ Sigma_0 @ self._rows[:3].T
        _check_free(self._source, self.r_0, self.t, v_0, dt_dq, mean_q, Sigma_q, self._free_tol)
        # В свободной области симметричный A_prime снимает локальную
        # квадратичную калибровочную фазу. Постоянная A уже учтена в p_0.
        gauge = _kinetic_conversion((self.field.A_prime+self.field.A_prime.T)/2)
        rotation = _block_rotation(self.axes.T)
        return _free_observables(rotation @ gauge @ self._rows,
                                 rotation @ gauge @ self._offset,
                                 self._incoming.coefficients,
                                 np.linalg.norm(self.pi_0), gamma, np.linalg.norm(v_0)/c, order)

    def wavefunction(self, q):
        """Комплексная лабораторная огибающая. q=r-r_0 в неподвижных осях ЛСО."""
        self._require_pure()
        return _position_wavefunction(self._rows, self._offset, self._incoming.coefficients,
                                      q, self.det_phase)

    @cached_property
    def diagnostics(self):
        gamma, v_0, D = self._kinematics
        speed = np.linalg.norm(v_0)
        tangent = self.axes[:, 1]
        rows, offset = self._kinetic
        mean_z, Sigma_0 = self._incoming.moments
        mean = rows @ mean_z+offset
        Sigma = rows @ Sigma_0 @ rows.T
        if self.Y is not None:
            conversion = _kinetic_conversion(self.field.A_prime)
            Sigma += conversion @ self.Y @ conversion.T
        second = Sigma+np.outer(mean, mean)  # От опорной траектории, не от среднего.
        sigma_r = sqrt(max(0., np.trace(second[:3, :3])))
        epsilon_p = sqrt(max(0., np.trace(second[3:, 3:])))/(gamma*m_e*c)
        acceleration = D @ self._trajectory_force
        acceleration_perp = acceleration-tangent*(tangent @ acceleration)
        epsilon_rho = sigma_r*np.linalg.norm(acceleration_perp)/speed**2 if speed else 0.0

        length_scale, time_scale, aperture_ratio = inf, inf, 0.
        sources = self._source.fields if isinstance(self._source, FieldSum) else (self._source,)
        extent = 4*sigma_r
        for source in sources:
            sample = source.sample(self.r_0, self.t)
            active = _field_strength(sample, extent) > self._free_tol
            if active:
                length_scale = min(length_scale, source.length_scale)
                time_scale = min(time_scale, source.time_scale)
            if isinstance(source, PlacedField) and (active or source.near_design(self.r_0, extent)):
                aperture_ratio = max(aperture_ratio, source.aperture_ratio(self.r_0, extent))

        # Типичные размеры отброшенных членов при смене одновременности.
        P, dt_dq = self._slice
        sigma_t = sqrt(max(0., dt_dq @ second[:3, :3] @ dt_dq))
        slice_field_change = sigma_t*(speed/length_scale+1/time_scale)
        d_velocity_parallel = (v_0 @ D)/c**2
        slice_velocity_change = gamma**2*(
            sqrt(max(0., d_velocity_parallel @ second[3:, 3:] @ d_velocity_parallel))
            +.5*abs(v_0 @ acceleration)*sigma_t/c**2
        )
        L = P[:3, :3]
        rest_rms = np.sqrt(np.maximum(np.diag(self.axes.T @ L @ Sigma[:3, :3] @ L @ self.axes), 0))
        delta_v = self.axes.T @ L @ D
        displacement = sigma_t*np.sqrt(np.maximum(
            np.diag(delta_v @ second[3:, 3:] @ delta_v.T), 0
        )) + .5*sigma_t**2*abs(self.axes.T @ L @ acceleration)
        slice_position_error = np.max(displacement/np.maximum(rest_rms, np.finfo(float).tiny))

        # Линейный буст пропускает -gamma beta delta(E)_quadratic / c
        # в продольном импульсе. Сравниваем его размер с продольным rms.
        crossing = np.column_stack((np.outer(self._trajectory_force, dt_dq), np.eye(3)))
        d_pi = crossing @ second @ crossing.T
        energy_correction = np.trace(D @ d_pi)/2
        rest_pi_y = tangent @ P[3:]
        rest_sigma_y = sqrt(max(0., rest_pi_y @ Sigma @ rest_pi_y))
        slice_boost_error = gamma*speed/c**2*energy_correction/max(rest_sigma_y, np.finfo(float).tiny)

        return Diagnostics(
            epsilon_p, sigma_r/length_scale, epsilon_rho,
            hbar/(time_scale*gamma*m_e*c**2), aperture_ratio,
            sigma_t, slice_field_change, slice_velocity_change,
            float(slice_position_error), float(slice_boost_error),
        )


@dataclass(frozen=True)
class Result:
    points: tuple
    max_epsilon_p: float
    symplectic_error: float | None
    input_projection_loss: float
    input_projection_change: float
    _evaluate: object = field(default=None, repr=False, compare=False)
    _integration_times: np.ndarray | None = field(default=None, repr=False, compare=False)
    radiation: str = "none"
    expected_photons: float = 0.
    expected_radiated_energy: float = 0.
    cp_min_eigenvalue: float | None = None

    @property
    def initial(self):
        return self.points[0]

    @property
    def final(self):
        return self.points[-1]

    def at_time(self, t):
        """Срез при лабораторном времени t [с] из плотного решения ОДУ."""
        if t == self.initial.t:
            return self.initial
        if t == self.final.t:
            return self.final
        if not self.initial.t < t < self.final.t:
            raise ValueError("t вне рассчитанного пролёта.")
        if self._evaluate is None:
            raise ValueError("У результата нет плотного решения ОДУ.")
        return self._evaluate(t)

    @cached_property
    def final_rest(self):
        return self.final.free_rest()

    def observables_at(self, index=-1, *, rest=False):
        point = self.points[index]
        return point.rest_linear if rest else point.laboratory

    @property
    def laboratory(self):
        return self.final.laboratory

    @property
    def rest_linear(self):
        return self.final.rest_linear

    def plot_oam_transport(self):
        return self._plot_oam_transport([point.rest_linear for point in self.points])

    def _plot_oam_transport(self, moments, epsilon_p=None):
        import matplotlib.pyplot as plt

        distances = [point.s for point in self.points]
        mean = np.stack([obs.mean_hbar for obs in moments])
        variance = np.stack([obs.variance_hbar2 for obs in moments])
        valid = np.array([point.diagnostics.rest_linear_ok() for point in self.points])
        figure, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7), layout="constrained")
        for j, label in enumerate("xyz"):
            axes[0].plot(distances, mean[:, j], label=label)
            axes[1].plot(distances, variance[:, j], label=label)
        for ax in axes[:2]:
            ax.fill_between(distances, 0, 1, where=~valid,
                            transform=ax.get_xaxis_transform(), color="0.8", alpha=.5)
        axes[0].legend(title="Проекция")
        axes[0].set_ylabel(r"$\langle\mathcal{L}_*\rangle/\hbar$")
        axes[1].set_ylabel(r"$\mathrm{Var}(\mathcal{L}_*)/\hbar^2$")
        if epsilon_p is None:
            epsilon_p = [p.diagnostics.epsilon_p for p in self.points]
        axes[2].semilogy(distances, epsilon_p, label=r"$\epsilon_p$ (ЛСО)")
        axes[2].semilogy(distances, [obs.eta_NR for obs in moments],
                         label=r"$\eta_{\mathrm{NR}}$ (линейный срез)")
        axes[2].legend()
        axes[2].set_xlabel("Путь опорной частицы, м")
        for ax in axes:
            ax.grid(alpha=.25)
        return figure, axes


def track(source, electron, packet, *, t_span, r_0=(0, 0, 0), direction=(0, 1, 0),
          vertical=(0, 0, 1), samples=101, rtol=3e-10, max_step=None,
          waist_distance=0., boost_order=10, boost_tol=1e-10, free_tol=1e-2,
          radiation="none", histories=10_000, seed=None, spin=None, _exit=None):
    """Перенос через пользовательские потенциалы, FieldSum или поле Beamline.

    t_span [с] задаёт начало и конец в ЛСО. waist_distance [м] задаёт
    положение перетяжки на свободном продолжении опорной орбиты.
    При положительном расстоянии входной пакет сходится к перетяжке.
    max_step [с] можно уменьшить для проверки сходимости.
    radiation выбирает none, recoils, simple или full. histories и seed
    используются в режиме recoils, который возвращает RecoilResult.
    """
    if spin is not None:
        from .spin import Spin
        if not isinstance(spin, Spin):
            raise TypeError("spin must be Spin(...) or None")
    if radiation not in ("none", "recoils", "simple", "full"):
        raise ValueError("radiation должен быть 'none', 'recoils', 'simple' или 'full'.")
    radiating = radiation != "none"
    full_noise = radiation == "full"
    sample_recoils = radiation == "recoils"
    if sample_recoils and (isinstance(histories, bool) or not isinstance(histories, Integral)
                           or histories <= 0):
        raise ValueError("histories должно быть положительным целым.")

    t_start, t_end = map(float, t_span)
    duration = t_end-t_start
    _positive(duration, "t_end-t_start")
    _positive(rtol, "rtol")
    _positive(free_tol, "free_tol")
    if not isfinite(t_start) or not isinstance(samples, Integral) or samples < 2:
        raise ValueError("Требуются конечное t_start и целое samples >= 2.")
    if not isfinite(waist_distance) or (waist_distance != 0 and electron.v == 0):
        raise ValueError("Для смещения перетяжки нужны конечное расстояние и ненулевая скорость.")
    if max_step is not None:
        _positive(max_step, "max_step")
    r_start = _vector(r_0, "r_0")
    vertical = _unit(vertical, "vertical")
    axes = _beam_axes(direction, vertical)
    pi_start = electron.p_0*axes[:, 1]
    gamma, v_0, D_start = _kinematics(pi_start)

    incoming = _prepare(packet, gamma, electron.v/c, boost_order, boost_tol)
    mean_z, Sigma_0 = incoming.moments
    scales = np.r_[incoming.lengths, hbar/incoming.lengths]
    rotation = _block_rotation(axes)
    # Готовим сходящийся/расходящийся вход свободным квадратичным дрейфом.
    dt_waist = -waist_distance/electron.v if waist_distance else 0.
    free_drift = np.eye(6)
    free_drift[:3, 3:] = dt_waist*D_start
    free_drift_inverse = np.eye(6)
    free_drift_inverse[:3, 3:] = -free_drift[:3, 3:]
    launch = free_drift @ rotation @ np.diag(scales)
    offset_waist = np.r_[np.zeros(3), incoming.k_y*axes[:, 1]]
    _, dt_dq = _rest_slice(gamma, v_0, axes[:, 1], np.zeros(3))
    mean_q_start = launch[:3] @ mean_z+(free_drift @ offset_waist)[:3]
    _check_free(source, r_start, t_start, v_0, dt_dq, mean_q_start,
                launch[:3] @ Sigma_0 @ launch[:3].T, free_tol)

    A_prime_start = source.sample(r_start, t_start).A_prime
    A_prime_start = (A_prime_start+A_prime_start.T)/2
    # Из свободной калибровки во входную калибровку общего поля.
    to_canonical = _kinetic_conversion(-A_prime_start)
    map_0 = to_canonical @ launch
    map_0_inverse = (np.diag(1/scales) @ rotation.T @ free_drift_inverse
                     @ _kinetic_conversion(A_prime_start))
    offset_0 = np.diag(1/scales) @ rotation.T @ offset_waist
    position_rows = np.diag(1/incoming.lengths) @ axes.T @ map_0[:3]
    C_q_0 = position_rows[:, :3]+1j*position_rows[:, 3:]
    phase_0 = np.angle(np.linalg.eigvals(C_q_0)).sum()

    # Обезразмеривание только для ODE. Сами поля и S выдаются в СИ.
    distance_scale = c*duration
    momentum_scale = max(electron.p_0, m_e*c)
    photon_statistics = slice(44, 46)  # Число фотонов и энергия [эВ].
    noise = slice(46, 82)
    # Полный канал: J-S J S^T. Случайные отдачи: компенсация среднего сдвига.
    extra = slice(82, 118 if full_noise else 88)

    def decode(u, values):
        t = t_start+duration*u
        position = r_start+distance_scale*values[:3]
        momentum = momentum_scale*values[3:6]
        S_scaled = values[6:42].reshape(6, 6)
        return t, position, momentum, S_scaled

    def rhs(u, values):
        t, position, momentum, S_scaled = decode(u, values)
        gamma, velocity, D = _kinematics(momentum)
        sample = source.sample(position, t)
        force = -e*(sample.E+np.cross(velocity, sample.B))
        H = _hessian(velocity, D, sample)
        G = map_0_inverse @ J @ H @ map_0

        if radiating:
            local = _local_spectrum(momentum, gamma, velocity, force)
            b, A_rad, D_rad = np.zeros(3), np.zeros_like(J), np.zeros_like(J)
            photon_rate, power = 0., 0.
            if local is not None:
                derivatives = None
                if full_noise:
                    derivatives = _spectrum_derivatives(source, position, t, sample, momentum,
                                                        D, local, map_0)
                A_rad, D_rad = _radiation_matrices(local, map_0_inverse, J, derivatives)
                b, photon_rate, power = local.b, local.photon_rate, local.power
            G += A_rad
            force += b

        dS_dt = G @ S_scaled
        q_rows = position_rows @ S_scaled
        dq_dt = position_rows @ dS_dt
        C_q = q_rows[:, :3]+1j*q_rows[:, 3:]
        dC_dt = dq_dt[:, :3]+1j*dq_dt[:, 3:]
        d_phase_dt = np.trace(np.linalg.solve(C_q, dC_dt)).imag
        rates = np.r_[velocity/distance_scale, force/momentum_scale,
                      dS_dt.ravel(), d_phase_dt, np.linalg.norm(velocity)/distance_scale]
        if radiating:
            Y = values[noise].reshape(6, 6)
            dY_dt = G @ Y+Y @ G.T+D_rad
            rates = np.r_[rates, photon_rate, power/e, dY_dt.ravel()]
            if full_noise:
                # Уравнение для J-S J S^T без вычитания близких матриц.
                delta_J = values[extra].reshape(6, 6)
                d_delta_J_dt = G @ delta_J+delta_J @ G.T-(A_rad @ J+J @ A_rad.T)
                rates = np.r_[rates, d_delta_J_dt.ravel()]
            if sample_recoils:
                mean_recoil = values[extra]
                rates = np.r_[rates, G @ mean_recoil+map_0_inverse[:, 3:] @ b]
        return duration*rates

    event = None
    if _exit is not None:
        exit_position, exit_normal = _exit

        def event(u, values):
            return ((r_start-exit_position)/distance_scale+values[:3]) @ exit_normal

        event.terminal = True
        event.direction = 1

    step = min(duration/20, source.length_scale/(3*c), source.time_scale/6)
    if max_step is not None:
        step = min(step, max_step)
    values_0 = np.r_[np.zeros(3), pi_start/momentum_scale, np.eye(6).ravel(), phase_0, 0.]
    if radiating:
        values_0 = np.r_[values_0, np.zeros(noise.stop-len(values_0))]
        if full_noise or sample_recoils:
            values_0 = np.r_[values_0, np.zeros(extra.stop-extra.start)]
    solution = solve_ivp(rhs, (0., 1.), values_0, method="DOP853", dense_output=True,
                         rtol=rtol, atol=rtol/25, max_step=step/duration, events=event)
    if not solution.success:
        raise RuntimeError(solution.message)
    if event is not None and len(solution.t_events[0]) == 0:
        raise RuntimeError("Опорная частица не достигла выходной плоскости. Задайте t_end явно.")

    def point_at(u, values):
        t, position, momentum, S_scaled = decode(u, values)
        rows = map_0 @ S_scaled
        S = rows @ map_0_inverse
        tangent = momentum if np.linalg.norm(momentum) > 0 else axes[:, 1]
        output_axes = _beam_axes(tangent, vertical)
        b, Y, commutator_defect, mean_recoil = None, None, None, None
        if radiating:
            gamma, velocity, _ = _kinematics(momentum)
            sample = source.sample(position, t)
            force = -e*(sample.E+np.cross(velocity, sample.B))
            local = _local_spectrum(momentum, gamma, velocity, force)
            b = None if local is None else local.b
            if sample_recoils:
                mean_recoil = map_0 @ values[extra]
            else:
                Y_scaled = values[noise].reshape(6, 6)
                Y = map_0 @ ((Y_scaled+Y_scaled.T)/2) @ map_0.T
            if full_noise:
                delta_J = values[extra].reshape(6, 6)
                commutator_defect = map_0 @ ((delta_J-delta_J.T)/2) @ map_0.T
        return Point(t, values[43]*distance_scale, position, momentum, output_axes, S,
                     values[42], rows, rows @ offset_0, incoming, source, free_tol,
                     Y, commutator_defect, b, mean_recoil,
                     float(values[44]) if radiating else 0.,
                     float(values[45])*e if radiating else 0.)

    u_output = np.linspace(0, solution.t[-1], samples)
    points = tuple(point_at(u, values) for u, values in zip(u_output, solution.sol(u_output).T))

    def evaluate(t):
        u = (t-t_start)/duration
        return point_at(u, solution.sol(u))

    def epsilon_p_at(u, values):
        t, position, momentum, S_scaled = decode(u, values)
        kinetic_rows = e*source.sample(position, t).A_prime @ map_0[:3] + map_0[3:]
        rows = kinetic_rows @ S_scaled
        mean = rows @ (mean_z+offset_0)
        moment2 = np.trace(rows @ Sigma_0 @ rows.T)+mean @ mean
        if radiating:
            Y_scaled = values[noise].reshape(6, 6)
            moment2 += np.trace(kinetic_rows @ Y_scaled @ kinetic_rows.T)
        return sqrt(max(0., moment2))/(sqrt(1+momentum @ momentum/(m_e*c)**2)*m_e*c)

    # Проверяем также середины шагов, даже если пользователь запросил мало срезов.
    middle = (solution.t[1:]+solution.t[:-1])/2
    u_check = np.unique(np.r_[solution.t, middle, u_output])
    max_epsilon_p = max(epsilon_p_at(u, values) for u, values in zip(u_check, solution.sol(u_check).T))
    S_scaled = solution.y[6:42, -1].reshape(6, 6)
    symplectic_error, cp_min_eigenvalue = None, None
    if not full_noise:
        symplectic_error = np.linalg.norm(S_scaled.T @ J @ S_scaled-J, ord=np.inf)
    if radiation in ("simple", "full"):
        Y = solution.y[noise, -1].reshape(6, 6)
        cp_matrix = (Y+Y.T)/2
        if full_noise:
            delta_J = solution.y[extra, -1].reshape(6, 6)
            cp_matrix = cp_matrix + .25j*(delta_J-delta_J.T)
        cp_min_eigenvalue = np.linalg.eigvalsh(cp_matrix)[0]
    photons, energy_eV = solution.y[photon_statistics, -1] if radiating else (0., 0.)
    integration_times = np.unique(t_start+duration*np.r_[solution.t, middle])
    result = Result(points, max_epsilon_p, symplectic_error,
                    incoming.projection_loss, incoming.projection_change,
                    evaluate, integration_times, radiation, photons, energy_eV*e, cp_min_eigenvalue)
    if sample_recoils:
        from .radiation import _local_spectrum_recoils
        result = _local_spectrum_recoils(result, histories, seed)
    if spin is not None:
        from .spin import add_spin
        return add_spin(result, spin)
    return result


class Beamline:
    """Проектная геометрия элементов и их суммарное поле в ЛСО."""

    def __init__(self, elements, *, origin=(0, 0, 0), tangent=(0, 1, 0),
                 vertical=(0, 0, 1), fields=()):
        self.elements = tuple(elements)
        self.origin = _vector(origin, "origin")
        self.vertical = _unit(vertical, "vertical")
        self.axes = _beam_axes(tangent, self.vertical)
        origin, axes = self.origin, self.axes
        self.sections = []
        sources = list(fields)
        self.length = 0.
        for element in self.elements:
            self.sections.append((element, origin, axes))
            self.length += element.length
            if not isinstance(element, Drift):
                field_axes = axes
                if isinstance(element, Quadrupole) and element.roll:
                    angle = element.roll
                    roll = np.array([[cos(angle), 0., sin(angle)], [0., 1., 0.],
                                     [-sin(angle), 0., cos(angle)]])
                    field_axes = axes @ roll
                sources.append(PlacedField(element, origin, field_axes))
            if isinstance(element, Dipole):
                origin = origin+axes @ element.end
                theta = element.theta
                rotation = np.array([[cos(theta), -sin(theta), 0.],
                                     [sin(theta), cos(theta), 0.], [0., 0., 1.]])
                axes = axes @ rotation
            else:
                origin = origin+element.length*axes[:, 1]
        self.end = origin
        self.end_normal = axes[:, 1]
        self.field = FieldSum(tuple(sources))

    def propagate(self, electron, packet, *, incidence=Incidence(), r_offset=(0, 0, 0),
                  t_start=0., t_end=None, radiation="none", **options):
        """При t_end=None остановка на последней проектной плоскости."""
        exit_plane = None
        if t_end is None:
            _positive(self.length, "длина линии")
            _positive(electron.v, "входная скорость")
            t_end = t_start+3*self.length/electron.v
            exit_plane = self.end, self.end_normal
        return track(self.field, electron, packet, t_span=(t_start, t_end),
                     r_0=self.origin+self.axes @ _vector(r_offset, "r_offset"),
                     direction=self.axes @ incidence.direction, vertical=self.vertical,
                     radiation=radiation, _exit=exit_plane, **options)

    def plot(self, ax=None):
        """Проектная линия в плоскости начальных x,y и значки элементов."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
        half_width = .015*self.length
        for element, origin, axes in self.sections:
            def to_plot(curve):
                r = self.axes.T @ (axes @ curve+(origin-self.origin)[:, None])
                return r[[1, 0]]

            if isinstance(element, Dipole):
                theta = np.linspace(0., element.theta, 60)
                curve = np.sign(element.theta)*element.rho*np.array(
                    [np.cos(theta)-1, np.sin(theta), np.zeros_like(theta)]
                )
                radial = np.array([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
                inside = to_plot(curve-half_width*radial)
                outside = to_plot(curve+half_width*radial)
                ax.fill(*np.column_stack((inside, outside[:, ::-1])),
                        color="#da8732", alpha=.35, edgecolor="#b46622")
            else:
                curve = np.array([[0., 0.], [0., element.length], [0., 0.]])
            r_plot = to_plot(curve)
            ax.plot(*r_plot, color="0.45", lw=1, zorder=1)
            if isinstance(element, Quadrupole):
                # Четыре полюса вокруг оси. Поперечный размер условный.
                for x in (-half_width, half_width):
                    for y in (.35*element.length, .65*element.length):
                        pole = to_plot(np.array([[x], [y], [0.]]))
                        ax.plot(*pole, "o", color="#8054a6", ms=5)
            if isinstance(element, (Solenoid, RFCavity)):
                phase = np.linspace(0, 8*pi, 180)
                x = half_width*np.sin(phase)
                y = element.length*phase/(8*pi)
                if isinstance(element, Solenoid):
                    coil = np.array([x, y+.35*half_width*np.cos(phase), np.zeros_like(x)])
                    ax.plot(*to_plot(coil), color="#277da8", lw=1.4)
                else:
                    for sign in (-1, 1):
                        wall = np.array([sign*(half_width+abs(x)), y, np.zeros_like(x)])
                        ax.plot(*to_plot(wall), color="#337e62", lw=1.4)
            if not isinstance(element, Drift):
                label_position = np.mean(r_plot, axis=1)
                ax.annotate(element.name, label_position, xytext=(0, 9), ha="center",
                            textcoords="offset points", fontsize=9)
        ax.set(xlabel="y, м", ylabel="x, м", aspect="equal")
        ax.grid(alpha=.2)
        return ax
