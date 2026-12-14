"""Joint spin and orbital observables on one radiation-corrected reference orbit."""
from dataclasses import dataclass
from numbers import Integral
import warnings

import numpy as np

from .packet import Observables, _with_gaussian_noise, _OAM_FORMS
from .quantum import ANOMALY, Basis, expansion, prepare_factors, spin_density, wigner_boundary
from .radiation import RecoilResult, _mixture
from .transport import J, _block_rotation, _kinetic_conversion
from .units import c, hbar


@dataclass(frozen=True)
class Spin:
    """Polarization uses fixed laboratory axes. Order 0, 1 or 2 in deviations."""
    polarization_xyz: tuple = (0., 0., 0.)
    anomaly: float = ANOMALY
    order: int = 2
    entrance_wigner: bool = True
    radius: int | None = None
    fd_step: float = 3e-4
    step_fraction: float = 0.75
    max_step: float | None = None

    def __post_init__(self):
        p = np.asarray(self.polarization_xyz, float)
        if p.shape != (3,) or not np.isfinite(p).all() or np.linalg.norm(p) > 1+1e-14:
            raise ValueError("polarization_xyz must be a finite vector of length <= 1")
        if self.order not in (0, 1, 2) or not np.isfinite(self.anomaly):
            raise ValueError("order must be 0, 1 or 2 and anomaly finite")
        if self.radius is not None and (not isinstance(self.radius, Integral) or self.radius < 2):
            raise ValueError("radius must be an integer >= 2")
        for value in (self.fd_step, self.step_fraction, self.max_step or 1.):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("steps must be positive finite numbers")
        if self.max_step == 0:
            raise ValueError("max_step must be positive")


def _advance(orbit, config, basis, state, start, end):
    """Fourth-order commutator-free Magnus step using two Gauss nodes."""
    source = orbit.initial._source
    limit = min(source.length_scale/c, source.time_scale)*config.step_fraction
    if config.max_step is not None:
        limit = min(limit, config.max_step)
    count = max(1, int(np.ceil((end-start)/limit)))
    h = (end-start)/count
    r = np.sqrt(3)/6
    a, b = .25+r, .25-r
    for j in range(count):
        mid = start+(j+.5)*h
        left = expansion(orbit.at_time(mid-r*h), config)
        right = expansion(orbit.at_time(mid+r*h), config)
        for u, v in ((a, b), (b, a)):
            combo = [u*x+v*y for x, y in zip(left, right)]
            state = basis.spin_evolve(state, *combo, h)
    return state


def _moments(point, basis, actions, shifts, rest):
    conversion = _kinetic_conversion(point.field.A_prime)
    if rest:
        conversion = point._slice[0] @ conversion
    conversion = _block_rotation(point.axes.T) @ conversion
    rows = conversion @ point._rows
    psi, X = actions[0], actions[1:7]
    mu = (X @ psi.conj()).real
    mean = rows @ mu + conversion @ point._offset
    centered = rows @ (X-mu[:, None]*psi)
    covariance = (centered @ centered.conj().T).real
    # Symmetric ordering of centered kinetic OAM. The norm of L|psi>
    # includes fourth moments of non-Gaussian states and two extra shells.
    Q = rows.T @ _OAM_FORMS @ rows
    linear = -2*(Q @ mu)
    coefficients = basis.coefficients(-.5*(linear @ mu), linear, Q)
    Lpsi = coefficients @ actions
    L = (Lpsi @ psi.conj()).real
    residual = Lpsi-L[:, None]*psi
    V = (residual @ residual.conj().T).real
    obs = Observables(mean[:3], mean[3:], covariance, L, V)
    if point.Y is not None:
        omega = hbar*(conversion @ J @ conversion.T)
        defect = (np.zeros_like(J) if point._commutator_defect is None else
                  conversion @ point._commutator_defect @ conversion.T)
        obs = _with_gaussian_noise(obs, conversion @ point.Y @ conversion.T, omega,
                                   defect, weyl=True)
    if shifts is not None:
        obs = _mixture(obs, shifts @ conversion.T)
    return obs


@dataclass(frozen=True)
class SpinResult:
    orbital: object
    config: Spin
    occupations: np.ndarray
    factors: np.ndarray
    rho_spin: np.ndarray
    edge_population: np.ndarray
    lab_series: tuple
    rest_series: tuple

    @property
    def points(self):
        return getattr(self.orbital, "coherent", self.orbital).points

    def observables_at(self, index=-1, *, rest=False):
        return (self.rest_series if rest else self.lab_series)[index]

    @property
    def laboratory(self):
        return self.lab_series[-1]

    @property
    def rest_linear(self):
        return self.rest_series[-1]

    @property
    def expected_photons(self):
        return self.orbital.expected_photons

    @property
    def expected_radiated_energy(self):
        return self.orbital.expected_radiated_energy

    @property
    def radiation(self):
        return self.orbital.radiation


def add_spin(result, config=Spin()):
    """Propagate spin on an existing scalar track. Noise acts once on output moments.

    For recoil histories the spin generator is common to all histories. For
    dissipative S this is an effective split approximation, not an exact
    interaction picture of an open quantum system.
    """
    if isinstance(result, SpinResult):
        raise TypeError("Pass a scalar Result or RecoilResult")
    recoil = isinstance(result, RecoilResult)
    orbit = result.coherent if recoil else result
    incoming = orbit.initial._incoming
    center = max(incoming.coefficients, key=lambda n: abs(incoming.coefficients[n]))
    width = max(sum(abs(i-j) for i, j in zip(n, center)) for n in incoming.coefficients)
    basis = Basis(center, config.radius or max(5, width+2))
    state = prepare_factors(basis, incoming, config.polarization_xyz)
    if config.entrance_wigner:
        state = wigner_boundary(basis, state, orbit.initial, -1)
    lab, rest, states, densities, edges = [], [], [], [], []
    for i, point in enumerate(orbit.points):
        if i:
            state = _advance(orbit, config, basis, state, orbit.points[i-1].t, point.t)
        states.append(state)
        densities.append(spin_density(state))
        edges.append(np.sum(abs(state[basis.edge])**2))
        acts = basis.measure_actions(state)
        actions = acts.reshape(len(acts), -1)
        shifts = result.displacements(i) if recoil else None
        lab.append(_moments(point, basis, actions, shifts, False))
        rest.append(_moments(point, basis, actions, shifts, True))
    if max(edges) > 1e-8:
        warnings.warn(f"Spin basis edge population {max(edges):.3g}. Increase Spin.radius.",
                      stacklevel=2)
    if np.max(abs(np.trace(densities, axis1=1, axis2=2)-1)) > 1e-8:
        raise ArithmeticError("Loss of normalization in spin integration")
    return SpinResult(result, config, basis.states, np.stack(states), np.stack(densities),
                      np.asarray(edges), tuple(lab), tuple(rest))
