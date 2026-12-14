"""LG-пакет, свободный буст, квадратичный перенос и моменты ОУМ."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import inf, isfinite, pi, sqrt
from numbers import Integral

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_hermite

from .units import c, hbar, m_e


@dataclass(frozen=True)
class LaguerreGaussian:
    """Свободная перетяжка в сопутствующей системе, ось ОУМ y.

    R_perp² = <x²+z²>, R_parallel² = <y²>, радиальный индекс radial_n.
    ell=0 задаёт гауссов пакет. Радиусы в метрах.
    """

    ell: int
    R_perp: float
    R_parallel: float
    radial_n: int = 0

    def __post_init__(self):
        if isinstance(self.ell, bool) or not isinstance(self.ell, Integral):
            raise ValueError("ell должна быть целой.")
        if isinstance(self.radial_n, bool) or not isinstance(self.radial_n, Integral) or self.radial_n < 0:
            raise ValueError("radial_n должен быть целым и неотрицательным.")
        for name in ("R_perp", "R_parallel"):
            if not isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} должна быть положительной длиной.")

    @property
    def n(self):
        return abs(int(self.ell))

    @property
    def w(self):
        return self.R_perp/sqrt(self.n+2*self.radial_n+1)

    @property
    def lengths(self):
        return np.array([self.w, sqrt(2)*self.R_parallel, self.w])

    @property
    def occupation(self):
        j = int(self.radial_n)
        return (self.n+j, j, 0) if self.ell >= 0 else (j, self.n+j, 0)


# Q=r/length, P=p*length/hbar. Столбцы соответствуют (b_+, b_-, a_y).
_annihilation = np.array([
    [.5, .5, 0], [0, 0, 1/sqrt(2)], [-.5j, .5j, 0],
    [-.5j, -.5j, 0], [0, 0, -1j/sqrt(2)], [-.5, .5, 0],
])
_quadratures = np.stack((_annihilation, _annihilation.conj()), axis=1)


def _operators(rows):
    """Коэффициенты операторов рождения и уничтожения в линейной карте."""
    return np.tensordot(rows, _quadratures, axes=(1, 0))


def _apply(operator, state):
    """Действие линейного оператора на словарь {числа заполнения: амплитуда}."""
    result = {}
    for occupation, amplitude in state.items():
        for creation in (0, 1):
            for j, n in enumerate(occupation):
                coefficient = operator[creation, j]
                if coefficient == 0 or (creation == 0 and n == 0):
                    continue
                new_occupation = list(occupation)
                new_occupation[j] += 2*creation-1
                key = tuple(new_occupation)
                result[key] = result.get(key, 0) + sqrt(n+creation)*coefficient*amplitude
    return result


def _subtract(left, right, factor=1):
    return {key: left.get(key, 0)-factor*right.get(key, 0) for key in left.keys() | right.keys()}


def _inner(left, right):
    return sum(value.conjugate()*right.get(key, 0) for key, value in left.items())


def _linear_moments(state):
    actions = [_apply(operator, state) for operator in _quadratures]
    mean = np.array([_inner(state, action).real for action in actions])
    centered = [_subtract(action, state, mu) for action, mu in zip(actions, mean)]
    Sigma = np.array([[_inner(a, b).real for b in centered] for a in centered])
    return mean, Sigma


def _oam_linear(rows, state, mean_z):
    """Точный порядок операторов для линейных r и pi, включая LG негауссовость."""
    operators = _operators(rows)
    mean = rows @ mean_z
    L_mean = np.empty(3)
    L_fluctuations = []

    def centered_action(i, on_state):
        return _subtract(_apply(operators[i], on_state), on_state, mean[i])

    for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
        plus = centered_action(j, centered_action(3+k, state))
        minus = centered_action(k, centered_action(3+j, state))
        L_state = _subtract(plus, minus)
        L_mean[i] = _inner(state, L_state).real
        L_fluctuations.append(_subtract(L_state, state, L_mean[i]))
    V = np.array([[_inner(a, b).real for b in L_fluctuations] for a in L_fluctuations])
    return L_mean, (V+V.T)/2


def _oam_forms():
    forms = np.zeros((3, 6, 6))
    for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
        forms[i, j, 3+k] = forms[i, 3+k, j] = .5
        forms[i, k, 3+j] = forms[i, 3+j, k] = -.5
    return forms


_OAM_FORMS = _oam_forms()


def _with_gaussian_noise(transported, Y, omega, commutator_defect, *, weyl=False):
    """Добавка к моментам ОУМ по (44)–(45), включая порядок операторов."""
    Sigma = transported.Sigma
    Sigma_out = Sigma+Y
    omega_map = omega-commutator_defect
    mean_L = transported.mean_L + np.trace(_OAM_FORMS @ Y, axis1=1, axis2=2)
    V = transported.V.copy()
    # _oam_linear считает норму q_j*pi_k-q_k*pi_j. Убираем из неё
    # мнимую постоянную, прежде чем заменить коммутатор на выходной.
    imaginary = np.array([.5*(omega_map[j, 3+k]-omega_map[k, 3+j])
                          for j, k in ((1, 2), (2, 0), (0, 1))])
    if not weyl:  # symmetrized input actions have no imaginary constant
        V -= np.outer(imaginary, imaginary)
    for i, Q_i in enumerate(_OAM_FORMS):
        for j, Q_j in enumerate(_OAM_FORMS):
            # Разность попарных свёрток из (45); входной кумулянт уже перенесён.
            V[i, j] += 2*np.trace(Q_i @ Sigma @ Q_j @ Y + Q_i @ Y @ Q_j @ Sigma_out)
            V[i, j] += .5*np.trace(Q_i @ omega_map @ Q_j @ commutator_defect
                                   + Q_i @ commutator_defect @ Q_j @ omega)
    return Observables(transported.mean_r, transported.mean_pi, Sigma_out, mean_L, (V+V.T)/2)


@dataclass(frozen=True)
class Observables:
    """Моменты в локальных осях (x,y,z), где y направлена вдоль опорного импульса."""

    mean_r: np.ndarray
    mean_pi: np.ndarray
    Sigma: np.ndarray
    mean_L: np.ndarray
    V: np.ndarray
    normalization: float = 1.0

    @property
    def mean_hbar(self):
        return self.mean_L/hbar

    @property
    def variance_hbar2(self):
        return np.maximum(np.diag(self.V)/hbar**2, 0)

    @property
    def rms_sizes(self):
        return np.sqrt(np.maximum(np.diag(self.Sigma)[:3], 0))

    @property
    def eta_NR(self):
        """Имеет смысл как нерелятивистский параметр для сопутствующих моментов."""
        return sqrt(max(0, np.trace(self.Sigma[3:, 3:])))/(m_e*c)

    @property
    def W(self):
        magnitude = np.linalg.norm(self.mean_hbar)
        if magnitude < 1e-12:
            return np.nan
        n = self.mean_hbar/magnitude
        return sqrt(max(0, n @ (self.V/hbar**2) @ n))/magnitude

    @property
    def alpha_L(self):
        magnitude = np.linalg.norm(self.mean_hbar)
        if magnitude < 1e-12:
            return np.nan
        return np.arccos(np.clip(self.mean_hbar[1]/magnitude, -1, 1))


@dataclass(frozen=True)
class _Incoming:
    lengths: np.ndarray
    k_y: float
    coefficients: dict
    projection_loss: float
    projection_change: float

    @cached_property
    def moments(self):
        return _linear_moments(self.coefficients)

    def observables(self, rows, offset):
        mean_z, Sigma_0 = self.moments
        mean = rows @ mean_z + offset
        L_mean, V = _oam_linear(rows, self.coefficients, mean_z)
        return Observables(mean[:3], mean[3:], rows @ Sigma_0 @ rows.T, L_mean, V)


def _laguerre_nodes(order, n):
    """Квадратура для нормированной плотности u^n exp(-u)/n!."""
    j = np.arange(1., order)
    u, eigenvectors = eigh_tridiagonal(2*np.arange(order)+n+1., np.sqrt(j*(j+n)))
    return u, eigenvectors[0]**2


def _laguerre_polynomials(u, n, order):
    """Нормированные L_j^(n) при весе из _laguerre_nodes."""
    R = [np.ones_like(u)]
    previous = np.zeros_like(u)
    for j in range(order):
        next_R = ((2*j+n+1-u)*R[j]-sqrt(j*(j+n))*previous)/sqrt((j+1)*(j+n+1))
        previous = R[j]
        R.append(next_R)
    return R


def _hermite_polynomials(v, order):
    """H_j(v)/sqrt(2^j j!)."""
    H = [np.ones_like(v)]
    previous = np.zeros_like(v)
    for j in range(order):
        H_next = sqrt(2/(j+1))*v*H[j]-sqrt(j/(j+1))*previous
        previous = H[j]
        H.append(H_next)
    return H


def _prepare(packet, gamma, beta, boost_order, boost_tol):
    """Точная формула буста амплитуды, затем численная проекция в ЛСО.

    Буст сохраняет ell. Поэтому достаточно радиального индекса j и числа
    продольных возбуждений n_y. Суммируются 2*j+n_y <= 2*radial_n+boost_order.
    """
    if not isinstance(boost_order, Integral) or boost_order < 0:
        raise ValueError("boost_order должен быть целым и неотрицательным.")
    if not isfinite(boost_tol) or not 0 < boost_tol < 1:
        raise ValueError("Требуется 0 < boost_tol < 1.")
    if beta == 0:
        return _Incoming(packet.lengths, 0.0, {packet.occupation: 1.0}, 0.0, 0.0)

    boost_order += 2*packet.radial_n
    p_perp = hbar/packet.w
    p_parallel = hbar/packet.lengths[1]
    p_mass = m_e*c

    def project(order):
        u, w_u = _laguerre_nodes(order, packet.n)
        v, w_v = roots_hermite(order)
        weights = w_u[:, None]*w_v[None, :]/sqrt(pi)
        p2 = p_perp**2*u[:, None] + (p_parallel*v[None, :])**2
        E_star_over_c = np.sqrt(p_mass**2+p2)
        energy_excess_over_c = p2/(E_star_over_c+p_mass)
        k_y = gamma*(p_parallel*v[None, :] + beta*energy_excess_over_c)
        R = _laguerre_polynomials(u, packet.n, boost_order//2)
        radial_in = R[packet.radial_n][:, None]
        probability = weights * radial_in**2
        mean_k = np.sum(probability*k_y)
        scale = sqrt(2*np.sum(probability*(k_y-mean_k)**2))
        v_lab = (k_y-mean_k)/scale
        E_over_E_star = gamma*(1 + beta*p_parallel*v[None, :]/E_star_over_c)
        # Integral <phi_lab|psi_lab> in d^3p_*. dp_lab/dp_* = E/E_*.
        # transverse factors at fixed ell cancel, leaving R_j(u).
        factor = np.sqrt(E_over_E_star * p_parallel/scale) * np.exp(
            (v[None, :]**2-v_lab**2)/2
        )
        H = _hermite_polynomials(v_lab, boost_order)
        weights = weights * radial_in
        coefficients = {}
        n_plus, n_minus = max(int(packet.ell), 0), max(-int(packet.ell), 0)
        for j, radial in enumerate(R):
            for n_y in range(boost_order-2*j+1):
                value = np.sum(weights*factor*radial[:, None]*H[n_y])
                # Fourier phase (-i)^(|ell|+2*j+n_y), radial sign (-1)^j.
                coefficients[n_plus+j, n_minus+j, n_y] = 1j**n_y*value
        return coefficients, mean_k, scale

    quad_order = max(24, boost_order+10)
    low, _, _ = project(quad_order)
    coefficients, mean_k, scale = project(quad_order+12)
    change = max(abs(coefficients[key]-low[key]) for key in coefficients)
    coefficients = {key: value for key, value in coefficients.items() if abs(value) > 2e-14}
    norm = _inner(coefficients, coefficients).real
    if abs(1-norm) > boost_tol or change > boost_tol:
        raise ValueError(
            f"Проекция входного буста: норма²={norm:.8g}, "
            f"изменение коэффициентов={change:.3g}. Увеличьте boost_order."
        )
    coefficients = {key: value/sqrt(norm) for key, value in coefficients.items()}
    lengths = np.array([packet.w, hbar/scale, packet.w])
    return _Incoming(lengths, mean_k, coefficients, abs(1-norm), change)


# b_±† = (a_x† ∓ i a_z†)/sqrt(2); каждый столбец задаёт один мод.
_circular = np.array([[1, 1, 0], [0, 0, sqrt(2)], [-1j, 1j, 0]])/sqrt(2)


def _polynomials(rows, coordinates, states):
    """Vortex polynomial из драфта, с несколькими числами заполнения.

    rows переводит начальные (Q,P) в три текущие координаты представления.
    В импульсном представлении это три строки k. Вынесен общий гауссиан.
    """
    C_q = rows[:, :3] + 1j*rows[:, 3:]
    q_0 = np.linalg.solve(C_q, coordinates.T)
    a = sqrt(2)*(_circular.T @ q_0).T
    b_cartesian = 2j*np.linalg.solve(C_q, rows[:, 3:]) - np.eye(3)
    b = _circular.T @ b_cartesian @ _circular
    b = (b+b.T)/2

    @lru_cache(maxsize=None)
    def polynomial(occupation):
        if not any(occupation):
            return np.ones(len(coordinates), dtype=complex)
        j = int(np.argmax(occupation))
        previous = list(occupation)
        previous[j] -= 1
        normalization = sqrt(occupation[j])
        value = a[:, j]*polynomial(tuple(previous))/normalization
        for k, number in enumerate(previous):
            if number:
                lower = previous.copy()
                lower[k] -= 1
                value += b[j, k]*(sqrt(number)/normalization)*polynomial(tuple(lower))
        return value

    values = []
    for state in states:
        value = np.zeros(len(coordinates), dtype=complex)
        for occupation, amplitude in state.items():
            if amplitude != 0:
                value += amplitude*polynomial(occupation)
        values.append(value)
    polynomial.cache_clear()
    return np.column_stack(values)


def _position_wavefunction(rows, offset, coefficients, q, det_phase):
    """Огибающая на лабораторном срезе в координатах q=r-r_0."""
    q = np.asarray(q, dtype=float)
    if q.ndim == 0 or q.shape[-1] != 3:
        raise ValueError("q должна иметь форму (..., 3).")
    coordinates = q.reshape(-1, 3)-offset[:3]
    C_q = rows[:3, :3] + 1j*rows[:3, 3:]
    C_p = rows[3:, :3] + 1j*rows[3:, 3:]
    Q = np.linalg.solve(C_q.T, C_p.T).T
    _, log_abs_det = np.linalg.slogdet(C_q)
    exponent = 1j/(2*hbar)*np.einsum("ni,ij,nj->n", coordinates, Q, coordinates)
    exponent += 1j/hbar*(coordinates @ offset[3:])
    vacuum = pi**(-.75)*np.exp(exponent-log_abs_det/2-1j*det_phase/2)
    polynomial = _polynomials(rows[:3], coordinates, [coefficients])[:, 0]
    return (vacuum*polynomial).reshape(q.shape[:-1])


def _boost_momentum_to_rest(p, gamma, beta):
    """Точный свободный буст вдоль y в устойчивой записи через E/c+p_y."""
    p_mass = m_e*c
    transverse_mass2 = p_mass**2 + p[:, 0]**2+p[:, 2]**2
    E_over_c = np.sqrt(transverse_mass2+p[:, 1]**2)
    p_plus = np.where(p[:, 1] >= 0, E_over_c+p[:, 1], transverse_mass2/(E_over_c+abs(p[:, 1])))
    p_plus_star = p_plus/(gamma*(1+beta))
    p_minus_star = transverse_mass2/p_plus_star
    p_star = p.copy()
    p_star[:, 1] = (p_plus_star-p_minus_star)/2
    E_star_over_c = (p_plus_star+p_minus_star)/2
    return p_star, c*E_over_c, c*E_star_over_c


def _free_observables(rows, offset, coefficients, pi_0, gamma, beta, order):
    """Действие точного r_* на амплитуду. Интеграл считается в d^3p лаборатории.

    r_* psi = (dp/dp_*)^T r psi + i*hbar grad_{p_*} log sqrt(E/E_*) psi.
    Якобиан меры сокращается с множителем амплитуды при вычислении нормы.
    """
    degree = max(map(sum, coefficients))
    if order is None:
        order = max(20, degree+5)
    if not isinstance(order, Integral) or order < degree+2:
        raise ValueError(f"Для квадратуры требуется order >= {degree+2}.")
    nodes, weights = roots_hermite(order)
    weights /= sqrt(pi)

    # |psi_G|² dp = pi^(-3/2) exp(-u²) du, k-k_center = root @ u.
    p_rows = rows[3:]
    root = np.linalg.cholesky(p_rows @ p_rows.T)
    r_states = [_apply(op, coefficients) for op in _operators(rows[:3])]
    total = order**3
    psi = np.empty(total, dtype=complex)
    r_star_psi = np.empty((total, 3), dtype=complex)
    p_star = np.empty((total, 3))

    for start in range(0, total, 4096):
        indices = np.arange(start, min(start+4096, total))
        i, j, k = indices//order**2, indices//order % order, indices % order
        u = np.column_stack((nodes[i], nodes[j], nodes[k]))
        weighted = np.sqrt(weights[i]*weights[j]*weights[k])
        k_centered = u @ root.T
        values = _polynomials(p_rows, k_centered, [coefficients]+r_states)*weighted[:, None]
        psi_lab = values[:, 0]
        r_psi = values[:, 1:] + psi_lab[:, None]*offset[:3]
        p = k_centered+offset[3:]+np.array([0., pi_0, 0.])
        p_boosted, energy, energy_star = _boost_momentum_to_rest(p, gamma, beta)

        # Jacobian dp/dp_* = diag(1,gamma,1) + e_y tensor gamma*beta*c*p_*/E_*.
        diagonal = np.array([1., gamma, 1.])
        row_y = gamma*beta*c*p_boosted/energy_star[:, None]
        grad_E = c**2*p/energy[:, None]
        grad_E_star = c**2*p_boosted/energy_star[:, None]
        grad_E_composed = diagonal*grad_E + row_y*grad_E[:, 1, None]
        grad_log_sqrt = (grad_E_composed/energy[:, None]-grad_E_star/energy_star[:, None])/2

        psi[indices] = psi_lab
        p_star[indices] = p_boosted
        r_star_psi[indices] = (diagonal*r_psi + row_y*r_psi[:, 1, None]
                               + 1j*hbar*grad_log_sqrt*psi_lab[:, None])

    norm = np.vdot(psi, psi).real
    if abs(1-norm) > 1e-6:
        raise ArithmeticError(f"Квадратура свободного буста: норма²={norm:.7g}.")
    p_star_psi = p_star*psi[:, None]
    actions = np.column_stack((r_star_psi, p_star_psi))
    mean = (psi.conj() @ actions).real/norm
    actions -= psi[:, None]*mean
    Sigma = (actions.conj().T @ actions).real/norm
    # [r_{*,i},p_{*,j}]=i*hbar delta_ij, поэтому в cross порядок не меняет знак.
    L_psi = np.cross(actions[:, :3], p_star-mean[3:])/hbar
    mean_hbar = (psi.conj() @ L_psi).real/norm
    L_psi -= psi[:, None]*mean_hbar
    V = (L_psi.conj().T @ L_psi).real*hbar**2/norm
    return Observables(mean[:3], mean[3:], Sigma, mean_hbar*hbar, V, norm)
