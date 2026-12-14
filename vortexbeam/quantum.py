"""Oscillator representation in the interaction picture of the quadratic orbit."""
from itertools import combinations_with_replacement

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from scipy.constants import physical_constants

from .units import c, e, m_e

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
ANOMALY = abs(physical_constants["electron g factor"][0])/2 - 1
QUADRATIC_PAIRS = tuple(combinations_with_replacement(range(6), 2))



def _occupations(center, radius):
    # L1 ball around the dominant incoming occupation. Large |ell| does
    # not require storing all the shells down to vacuum.
    a, b, d = center
    for i in range(max(0, a-radius), a+radius+1):
        left = radius-abs(i-a)
        for j in range(max(0, b-left), b+left+1):
            last = left-abs(j-b)
            for k in range(max(0, d-last), d+last+1):
                yield (i, j, k)


class Basis:
    def __init__(self, center, radius):
        def distance(n):
            return sum(abs(i-j) for i, j in zip(center, n))
        padded = sorted(_occupations(center, radius+2), key=distance)
        self.states = np.array([n for n in padded if distance(n) <= radius])
        self.size = len(self.states)
        self.edge = np.abs(self.states-center).sum(axis=1) >= radius-1
        index = {n: i for i, n in enumerate(padded)}
        annihilators = []
        for axis in range(3):
            rows, cols, values = [], [], []
            for j, n in enumerate(padded):
                if n[axis]:
                    lower = list(n)
                    lower[axis] -= 1
                    if tuple(lower) not in index:
                        continue
                    rows.append(index[tuple(lower)])
                    cols.append(j)
                    values.append(np.sqrt(n[axis]))
            annihilators.append(sparse.csr_matrix((values, (rows, cols)),
                                                 shape=(len(padded), len(padded))))
        plus, minus, along = annihilators
        cartesian = [(plus+minus)/np.sqrt(2), along, -1j*(plus-minus)/np.sqrt(2)]
        coords = [(a+a.getH())/np.sqrt(2) for a in cartesian]
        momenta = [(a-a.getH())/(1j*np.sqrt(2)) for a in cartesian]
        linear = coords + momenta
        quadratic = [(linear[i] @ linear[j] + linear[j] @ linear[i])/2
                     for i, j in QUADRATIC_PAIRS]
        ops = [sparse.eye(len(padded), dtype=complex, format="csr"), *linear, *quadratic]
        self.actions = [op[:, :self.size].tocsr() for op in ops]
        self.square = [op[:self.size].tocsr() for op in self.actions]

        # Assemble any Weyl polynomial without repeatedly adding sparse matrices.
        coos = [op.tocoo() for op in self.square]
        keys, which = np.unique(np.concatenate([op.row*self.size+op.col for op in coos]),
                                return_inverse=True)
        self._indices = np.divmod(keys, self.size)
        monomials = np.repeat(np.arange(len(coos)), [op.nnz for op in coos])
        self._mix = sparse.csr_matrix((np.concatenate([op.data for op in coos]),
                                      (which, monomials)), shape=(len(keys), len(coos)))
    @staticmethod
    def coefficients(constant, linear, quadratic):
        """Polynomial c + g_i X_i + Q_ij (X_i X_j + X_j X_i)/2."""
        upper = [quadratic[..., i, j] if i == j
                 else quadratic[..., i, j]+quadratic[..., j, i]
                 for i, j in QUADRATIC_PAIRS]
        return np.concatenate((np.asarray(constant)[..., None], linear,
                               np.stack(upper, axis=-1)), axis=-1)

    def spin_evolve(self, factors, constant, linear, quadratic, ct):
        if not ct:
            return factors
        coefficients = self.coefficients(constant, linear, quadratic)

        x, y, z = (self._mix @ coefficients.T).T
        r, col = self._indices
        rows = np.concatenate([r, r, r+self.size, r+self.size])
        cols = np.concatenate([col, col+self.size, col, col+self.size])
        operator = sparse.csr_matrix((np.concatenate([z, x-1j*y, x+1j*y, -z]),
                                     (rows, cols)), shape=(2*self.size, 2*self.size))
        operator.eliminate_zeros()
        if not operator.nnz:
            return factors
        matrix = factors.transpose(1, 0, 2).reshape(2*self.size, -1)
        result = expm_multiply((-0.5j*ct)*operator, matrix, traceA=0j)
        return result.reshape(2, self.size, -1).transpose(1, 0, 2)

    def measure_actions(self, factors):
        """Actions of Weyl monomials on both spin components of A."""
        matrix = factors.reshape(self.size, -1)
        return np.stack([op @ matrix for op in self.actions])



def prepare_factors(basis, incoming, polarization):
    """Factor of the initial joint density operator, including the scalar boost."""
    spin_density = (np.eye(2)+np.einsum("i,ijk->jk", polarization, PAULI))/2
    eigenvalues, eigenvectors = np.linalg.eigh(spin_density)
    occupied = eigenvalues > 1e-14
    spin = eigenvectors[:, occupied]*np.sqrt(eigenvalues[occupied])
    amplitudes = np.array([incoming.coefficients.get(tuple(n), 0j) for n in basis.states])
    if len(np.flatnonzero(amplitudes)) != len(incoming.coefficients):
        raise ValueError("Increase spin.radius to include all boosted input coefficients.")
    return amplitudes[:, None, None]*spin[None, :, :]


def spin_density(factors):
    return np.einsum("nsk,ntk->st", factors, factors.conj())


def wigner_boundary(basis, factors, point, sign):
    """Free canonical-spin boost to quadratic order in kinetic deviations."""
    momentum = point.pi_0/(m_e*c)
    gamma = point.gamma
    rows, offset = point._kinetic
    pmap = np.column_stack((offset[3:], rows[3:]))/(m_e*c)
    kappa = momentum/(1+gamma)
    v = np.cross(kappa, pmap.T).T
    derivative = (momentum/gamma - kappa) @ pmap
    qform = -(v[:, :, None]*derivative + derivative[:, None]*v[:, None, :])/4

    return basis.spin_evolve(factors, sign*(v[:, 0]+qform[:, 0, 0]),
                             sign*(v[:, 1:]+2*qform[:, 0, 1:]), sign*qform[:, 1:, 1:], 1.)


def omega(momentum, electric, magnetic, anomaly):
    """Electron BMT frequency in rad/s. Momentum in mc, fields in SI."""
    gamma = np.sqrt(1+np.sum(momentum**2, axis=-1, keepdims=True))
    beta = momentum/gamma
    return e/m_e * (
        (anomaly+1/gamma)*magnetic
        - anomaly*momentum*np.sum(momentum*magnetic, axis=-1, keepdims=True)/(gamma*(gamma+1))
        - (anomaly+1/(gamma+1))*np.cross(beta, electric/c))


_OFFSETS = [np.zeros(6)]
for i in range(6):
    unit = np.eye(6)[i]
    _OFFSETS.extend((unit, -unit))
for i, j in combinations_with_replacement(range(6), 2):
    if i != j:
        u, v = np.eye(6)[[i, j]]
        _OFFSETS.extend((u+v, u-v, -u+v, -u-v))
_OFFSETS = np.asarray(_OFFSETS)



def expansion(point, config):
    """Return coefficients of Omega(r,pi) in the entrance quadratures."""
    momentum = point.pi_0/(m_e*c)
    source = point._source
    length = source.length_scale if np.isfinite(source.length_scale) else 1.
    scale = np.repeat([length, point.gamma], 3)
    fd_step = config.fd_step
    if config.order == 0:
        return (omega(momentum, point.field.E, point.field.B, config.anomaly),
                np.zeros((3, 6)), np.zeros((3, 6, 6)))
    offsets = _OFFSETS if config.order == 2 else _OFFSETS[:13]
    # Only 19 unique positions in the 73-point phase-space stencil.
    xyz, inverse = np.unique(offsets[:, :3], axis=0, return_inverse=True)
    fields = [source.sample(point.r_0+fd_step*length*x, point.t) for x in xyz]
    E = np.array([f.E for f in fields])[inverse.ravel()]
    B = np.array([f.B for f in fields])[inverse.ravel()]
    samples = omega(momentum+fd_step*point.gamma*offsets[:, 3:], E, B, config.anomaly)
    centre = samples[0]
    plus, minus = samples[1:13:2], samples[2:13:2]
    first = (plus-minus).T/(2*fd_step)
    second = np.zeros((3, 6, 6))
    if config.order == 2:
        idx = np.arange(6)
        second[:, idx, idx] = (plus+minus-2*centre).T/fd_step**2
        k = 13
        for i, j in combinations_with_replacement(range(6), 2):
            if i != j:
                pp, pm, mp, mm = samples[k:k+4]
                second[:, i, j] = second[:, j, i] = (pp-pm-mp+mm)/(4*fd_step**2)
                k += 4

    rows, shift = point._kinetic
    scale[3:] *= m_e*c
    U, d = rows/scale[:, None], shift/scale
    h = second @ d
    return (centre + (first+.5*h) @ d, (first+h) @ U, .5*(U.T @ second @ U))
