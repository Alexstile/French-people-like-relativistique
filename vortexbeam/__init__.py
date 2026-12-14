"""Квадратичный лабораторный перенос вихревых электронов."""

from ._synchrotron import schott_shape, schott_spectrum
from .fields import Dipole, Drift, FieldSample, FieldSum, PlacedField, Potential
from .fields import Quadrupole, RFCavity, Solenoid
from .packet import LaguerreGaussian, Observables
from .transport import Beamline, Diagnostics, Electron, Incidence, Point, Result, track
from .radiation import RecoilResult, synchrotron_recoils

__version__ = "0.9.0"

from .spin import Spin, SpinResult, add_spin
