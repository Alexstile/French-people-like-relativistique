"""Потенциалы (Phi, A) в СИ. Индексы производных: A_prime[i, j] = d_j A_i."""

from dataclasses import dataclass, field
from math import comb, cos, inf, isfinite, pi, sin

import numpy as np
from scipy.special import expit

from .units import c


@dataclass
class FieldSample:
    """Значения и производные в одной точке (r, t) в одной калибровке."""

    Phi: float = 0.0
    A: np.ndarray = field(default_factory=lambda: np.zeros(3))
    grad_Phi: np.ndarray = field(default_factory=lambda: np.zeros(3))
    A_prime: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    Phi_second: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    A_second: np.ndarray = field(default_factory=lambda: np.zeros((3, 3, 3)))
    dA_dt: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def E(self):
        return -self.grad_Phi - self.dA_dt

    @property
    def B(self):
        A = self.A_prime
        return np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])

    @property
    def gradient_B(self):
        A = self.A_second
        return np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])

    def add(self, other):
        self.Phi += other.Phi
        self.A += other.A
        self.grad_Phi += other.grad_Phi
        self.A_prime += other.A_prime
        self.Phi_second += other.Phi_second
        self.A_second += other.A_second
        self.dA_dt += other.dA_dt

    def rotated(self, axes):
        """Столбцы axes задают локальные оси элемента в ЛСО."""
        return FieldSample(
            self.Phi, axes @ self.A, axes @ self.grad_Phi,
            axes @ self.A_prime @ axes.T, axes @ self.Phi_second @ axes.T,
            np.einsum("ia,jb,kc,abc->ijk", axes, axes, axes, self.A_second),
            axes @ self.dA_dt,
        )


def _positive(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} должна быть конечной и положительной.")


def _finite(value, name):
    if not isfinite(value):
        raise ValueError(f"{name} должна быть конечной.")


@dataclass(frozen=True)
class Potential:
    """Пользовательская функция potentials(r, t) -> (Phi, A) в ЛСО.

    length_scale [м] и time_scale [с] задают наименьшие масштабы поля.
    time_scale=inf объявляет поле статическим. Производные берутся
    центральными разностями. Проверяйте сходимость по difference_step [м].
    Для аналитических производных можно передать объект с методом sample.
    """

    potentials: object
    length_scale: float
    time_scale: float = inf
    difference_step: float | None = None

    def __post_init__(self):
        _positive(self.length_scale, "length_scale")
        if self.time_scale != inf:
            _positive(self.time_scale, "time_scale")
        if self.difference_step is not None:
            _positive(self.difference_step, "difference_step")
        if not callable(self.potentials):
            raise TypeError("potentials должна быть функцией от (r, t).")

    def sample(self, r, t):
        r = np.asarray(r, dtype=float)
        h = self.difference_step or 3e-4 * self.length_scale
        shifts = h * np.eye(3)

        def value(position, time=t):
            Phi, A = self.potentials(position, time)
            A = np.asarray(A, dtype=float)
            if A.shape != (3,) or not np.isfinite(A).all() or not np.isfinite(Phi):
                raise ValueError("Потенциалы должны быть конечными, A должен иметь форму (3,).")
            return np.r_[Phi, A]

        center = value(r)
        first = np.empty((4, 3))
        second = np.empty((4, 3, 3))
        for j in range(3):
            plus, minus = value(r + shifts[j]), value(r - shifts[j])
            first[:, j] = (plus - minus) / (2 * h)
            second[:, j, j] = ((plus - center) + (minus - center)) / h**2
            for k in range(j):
                a, b = shifts[j], shifts[k]
                mixed = (value(r+a+b) - value(r+a-b) - value(r-a+b) + value(r-a-b))
                second[:, j, k] = second[:, k, j] = mixed / (4*h**2)

        dA_dt = np.zeros(3)
        if isfinite(self.time_scale):
            dt = 3e-4 * self.time_scale
            dA_dt = (value(r, t+dt)[1:] - value(r, t-dt)[1:]) / (2*dt)
        return FieldSample(center[0], center[1:], first[0], first[1:],
                           second[0], second[1:], dA_dt)


@dataclass(frozen=True)
class Drift:
    """Длина номинальной геометрии. Поля соседних элементов могут заходить сюда."""

    length: float
    name: str = "Drift"

    def __post_init__(self):
        _positive(self.length, "length")


def _logistic(s, a):
    """f и производные до пятой. Значения на обоих хвостах без вычитания 1-f."""
    f = expit(s / a)
    first = f * expit(-s / a)
    return np.array([
        f,
        first / a,
        first * (1 - 2*f) / a**2,
        first * (1 - 6*f + 6*f**2) / a**3,
        first * (1 - 14*f + 36*f**2 - 24*f**3) / a**4,
        first * (1 - 30*f + 150*f**2 - 240*f**3 + 120*f**4) / a**5,
    ])


def _profile(s, length, a):
    """Конечный прямой профиль f(s)-f(s-L) из драфта. Интеграл равен L."""
    b = _logistic(s, a) - _logistic(s-length, a)
    b[0] = -np.expm1(-length / a) * expit(s / a) * expit((length-s) / a)
    return b


def _window(u):
    """h, h', h'' для гладкого окна драфта на интервале 0 < u < 1."""
    if u <= 0:
        return 1.0, 0.0, 0.0
    if u >= 1:
        return 0.0, 0.0, 0.0
    g = 1/u - 1/(1-u)
    h = expit(g)
    factor = h * expit(-g)
    if factor == 0:
        return h, 0.0, 0.0
    g_prime = -1/u**2 - 1/(1-u)**2
    g_second = 2/u**3 - 2/(1-u)**3
    return h, factor*g_prime, factor*(g_second + (1-2*h)*g_prime**2)


def _dipole_window(r, a, R_c):
    """chi, grad chi, Hessian chi из Global continuation of the field."""
    z = r[2]
    xy = np.array([r[0], r[1], 0.0])
    radius = np.linalg.norm(xy)
    h_z, h_z_prime, h_z_second = np.array(_window((abs(z)-a/2)/(a/2))) / [1, a/2, (a/2)**2]
    h_r, h_r_prime, h_r_second = np.array(_window((radius-R_c)/R_c)) / [1, R_c, R_c**2]
    e_z = np.array([0.0, 0.0, 1.0])

    grad_z = np.sign(z)*h_z_prime*e_z
    second_z = h_z_second*np.outer(e_z, e_z)
    grad_r, second_r = np.zeros(3), np.zeros((3, 3))
    if h_r_prime != 0 or h_r_second != 0:
        e_r = xy/radius
        rr = np.outer(e_r, e_r)
        grad_r = h_r_prime*e_r
        second_r = h_r_second*rr + h_r_prime/radius*(np.diag([1, 1, 0])-rr)

    return (
        h_z*h_r,
        h_r*grad_z + h_z*grad_r,
        h_r*second_z + h_z*second_r + np.outer(grad_z, grad_r) + np.outer(grad_r, grad_z),
    )


@dataclass(frozen=True)
class Dipole:
    """Сектор из драфта. B_0 [Тл], rho [м], подписанный theta [рад], a [м].

    theta > 0 изгибает проектную линию к -x. При |theta|=pi используется
    полупространство с одной гранью, которую орбита пересекает дважды.
    """

    B_0: float
    rho: float
    theta: float
    a: float
    name: str = "Dipole"

    def __post_init__(self):
        _finite(self.B_0, "B_0")
        _positive(self.rho, "rho")
        _positive(self.a, "a")
        if not 0 < abs(self.theta) <= pi:
            raise ValueError("Требуется 0 < |theta| <= pi.")

    @property
    def length(self):
        return self.rho*abs(self.theta)

    @property
    def end(self):
        return np.sign(self.theta)*self.rho*np.array([
            cos(self.theta)-1, sin(self.theta), 0.0,
        ])

    @property
    def R_c(self):
        return 2*self.rho + 40*self.a

    def local_sample(self, r, t):
        chi, grad_chi, second_chi = _dipole_window(r, self.a, self.R_c)
        if chi == 0:
            return FieldSample()

        e_z = np.array([0.0, 0.0, 1.0])
        edges = [(np.array([0., 1., 0.]), np.zeros(3))]
        local = FieldSample()
        if abs(self.theta) < pi:
            edges.append((np.array([sin(self.theta), -cos(self.theta), 0.]), self.end))
            local.A[0] = self.B_0 * r[1]
            local.A_prime[0, 1] = self.B_0

        for normal, face in edges:
            s = normal @ (r-face)
            # F(s+i z), F'=f; две записи softplus устойчивы на хвостах.
            u = (s+1j*r[2])/self.a
            if u.real >= 0:
                small = np.exp(-u)
                F = self.a*(u + np.log1p(small))
                f, f_prime = 1/(1+small), small/(1+small)**2/self.a
            else:
                small = np.exp(u)
                F = self.a*np.log1p(small)
                f, f_prime = small/(1+small), small/(1+small)**2/self.a
            direction = normal + 1j*e_z
            amplitude = -self.B_0*np.cross(normal, e_z)
            local.A += amplitude*F.real
            local.A_prime += np.outer(amplitude, (f*direction).real)
            local.A_second += np.einsum("i,jk->ijk", amplitude,
                                        (f_prime*np.outer(direction, direction)).real)

        # A_g = chi A_loc. Производные окна входят и в B, и в гамильтониан.
        return FieldSample(
            A=chi*local.A,
            A_prime=chi*local.A_prime + np.outer(local.A, grad_chi),
            A_second=(chi*local.A_second + np.einsum("i,jk->ijk", local.A, second_chi)
                      + np.einsum("ij,k->ijk", local.A_prime, grad_chi)
                      + np.einsum("ik,j->ijk", local.A_prime, grad_chi)),
        )


def _add_monomial(sample, r, component, powers, profile):
    """Добавить x^m z^n b(y) к компоненте A, с первыми и вторыми производными."""
    x, _, z = r
    m, n = powers

    def derivative(dx, dy, dz):
        if dx > m or dz > n:
            return 0.0
        factors = (1, m, m*(m-1)), (1, n, n*(n-1))
        return factors[0][dx]*factors[1][dz]*x**(m-dx)*z**(n-dz)*profile[dy]

    sample.A[component] += derivative(0, 0, 0)
    derivatives = np.eye(3, dtype=int)
    for j in range(3):
        sample.A_prime[component, j] += derivative(*derivatives[j])
        for k in range(3):
            sample.A_second[component, j, k] += derivative(*(derivatives[j]+derivatives[k]))


@dataclass(frozen=True)
class Quadrupole:
    """G [Тл/м] со знаком из драфта: B_x=G z, B_z=G x в теле.

    roll [рад] поворачивает поле вокруг проектной оси y при сборке линии.
    """

    G: float
    length: float
    a: float
    roll: float = 0.0
    name: str = "Quadrupole"

    def __post_init__(self):
        _finite(self.G, "G")
        _positive(self.length, "length")
        _positive(self.a, "a")
        _finite(self.roll, "roll")

    def local_sample(self, r, t):
        G = self.G*_profile(r[1], self.length, self.a)
        sample = FieldSample()
        # A_y = G (x²-z²)/2 - G'' (x⁴-z⁴)/48
        # (A_x, A_z) = G' x z (z, -x)/4
        for i, powers, profile in [
            (1, (2, 0), G/2), (1, (0, 2), -G/2),
            (1, (4, 0), -G[2:]/48), (1, (0, 4), G[2:]/48),
            (0, (1, 2), G[1:]/4), (2, (2, 1), -G[1:]/4),
        ]:
            _add_monomial(sample, r, i, powers, profile)
        return sample


@dataclass(frozen=True)
class Solenoid:
    """B_0 [Тл] вдоль локальной оси y. A_phi = r B_0(y)/2 - r^3 B_0''(y)/16."""

    B_0: float
    length: float
    a: float
    name: str = "Solenoid"

    def __post_init__(self):
        _finite(self.B_0, "B_0")
        _positive(self.length, "length")
        _positive(self.a, "a")

    def local_sample(self, r, t):
        B = self.B_0*_profile(r[1], self.length, self.a)
        sample = FieldSample()
        for i, powers, profile in [
            (0, (0, 1), B/2), (2, (1, 0), -B/2),
            (0, (2, 1), -B[2:]/16), (0, (0, 3), -B[2:]/16),
            (2, (3, 0), B[2:]/16), (2, (1, 2), B[2:]/16),
        ]:
            _add_monomial(sample, r, i, powers, profile)
        return sample


@dataclass(frozen=True)
class RFCavity:
    """Осесимметричная ВЧ-секция вблизи оси.

    E_y(0,y,t) = -E_acc b(y) cos(omega*t-k*y+phase).
    omega [рад/с], k [рад/м], phase [рад], E_acc [В/м].
    """

    E_acc: float
    length: float
    a: float
    omega: float
    k: float = 0.0
    phase: float = 0.0
    name: str = "RF"

    def __post_init__(self):
        _finite(self.E_acc, "E_acc")
        _positive(self.length, "length")
        _positive(self.a, "a")
        _positive(self.omega, "omega")
        _finite(self.k, "k")
        _finite(self.phase, "phase")

    def local_sample(self, r, t):
        b = _profile(r[1], self.length, self.a)
        phase_factor = np.exp(1j*(self.omega*t - self.k*r[1] + self.phase))
        # Временная калибровка: Phi=0, E=-dA/dt. b и несущая дифференцируются вместе.
        A_0 = self.E_acc/self.omega * phase_factor * np.array([
            sum(comb(n, j)*b[j]*(-1j*self.k)**(n-j) for j in range(n+1))
            for n in range(6)
        ])
        wave_operator = A_0[2:] + (self.omega/c)**2*A_0[:-2]
        # A_y=A_0-r_perp²(∂_y²+omega²/c²)A_0/4.
        # A_r=-r_perp A_0'/2 + r_perp³ [(∂_y²+omega²/c²)A_0]'/16.
        terms = [
            (1, (0, 0), A_0), (1, (2, 0), -wave_operator/4),
            (1, (0, 2), -wave_operator/4),
            (0, (1, 0), -A_0[1:]/2), (2, (0, 1), -A_0[1:]/2),
        ]
        for i, powers in [(0, (3, 0)), (0, (1, 2)), (2, (2, 1)), (2, (0, 3))]:
            terms.append((i, powers, wave_operator[1:]/16))
        sample = FieldSample()
        for i, (m, n), profile in terms:
            _add_monomial(sample, r, i, (m, n), profile.imag)
            sample.dA_dt[i] += self.omega*profile[0].real*r[0]**m*r[2]**n
        return sample


@dataclass(frozen=True)
class PlacedField:
    element: object
    origin: np.ndarray
    axes: np.ndarray

    def __post_init__(self):
        origin = np.asarray(self.origin, dtype=float)
        axes = np.asarray(self.axes, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("origin должен быть конечным вектором формы (3,).")
        if (axes.shape != (3, 3) or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-12)
                or np.linalg.det(axes) <= 0):
            raise ValueError("Столбцы axes должны задавать правый ортонормированный базис.")
        object.__setattr__(self, "origin", origin.copy())
        object.__setattr__(self, "axes", axes.copy())

    @property
    def length_scale(self):
        return min(self.element.a, 1/abs(self.element.k)) if (
            isinstance(self.element, RFCavity) and self.element.k != 0
        ) else self.element.a

    @property
    def time_scale(self):
        return 1/self.element.omega if isinstance(self.element, RFCavity) else inf

    def sample(self, r, t):
        local_r = self.axes.T @ (r-self.origin)
        return self.element.local_sample(local_r, t).rotated(self.axes)

    def aperture_ratio(self, r, extent):
        """Расстояние от оси плюс несколько rms; 1 у границы рабочей области."""
        local = self.axes.T @ (r-self.origin)
        if isinstance(self.element, Dipole):
            z_ratio = (abs(local[2]) + extent)/(self.element.a/2)
            r_ratio = (np.linalg.norm(local[:2]) + extent)/self.element.R_c
            return max(z_ratio, r_ratio)
        # Для поперечного ряда прямых элементов оценка радиус/масштаб поля.
        return (np.linalg.norm(local[[0, 2]]) + extent)/self.length_scale

    def near_design(self, r, extent):
        """Проверяем апертуру в теле элемента, даже если его поле там нулевое."""
        local = self.axes.T @ (r-self.origin)
        margin = extent+10*self.element.a
        if not isinstance(self.element, Dipole):
            return -margin < local[1] < self.element.length+margin
        theta = self.element.theta
        n_out = np.array([sin(theta), -cos(theta), 0.])
        return (np.linalg.norm(local[:2]) < self.element.R_c+extent
                and min(local[1], n_out @ (local-self.element.end)) > -margin)


@dataclass(frozen=True)
class FieldSum:
    """Поля элементов суммируются через их потенциалы в общих осях ЛСО."""

    fields: tuple

    @property
    def length_scale(self):
        return min((f.length_scale for f in self.fields), default=inf)

    @property
    def time_scale(self):
        return min((f.time_scale for f in self.fields), default=inf)

    def sample(self, r, t):
        r = np.asarray(r, dtype=float)
        sample = FieldSample()
        for source in self.fields:
            sample.add(source.sample(r, t))
        return sample
