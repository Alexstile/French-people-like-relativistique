"""A second line with RF and magnetic focusing. Set all phases in lab time."""
from dataclasses import asdict
from math import pi

from vortexbeam import (Beamline, Dipole, Drift, Electron, LaguerreGaussian,
                        Spin, Quadrupole, RFCavity, Solenoid)
from vortexbeam.output import save_history
from vortexbeam.units import MeV, deg, mm, um, e, c


def build_line():
    beam = Electron(60*MeV)
    packet = LaguerreGaussian(3, 3*um, .3*um)
    a = 5*mm
    f = 1.3e9
    omega = 2*pi*f
    # Synchronous travelling wave; center of RF phase at injection time t=0
    # extrapolated along the entrance drift.
    phase = -omega*(40*a)/beam.v
    rf = RFCavity(E_acc=10e6, length=.08, a=a, omega=omega, k=omega/c, phase=phase)
    design = Electron(60.8*MeV)  # nominal kinetic energy after acceleration
    rho = .6
    sections = [Drift(40*a), rf, Drift(.04), Solenoid(.05, .06, a),
                Drift(.04), Quadrupole(.6, .05, a), Drift(.10),
                Dipole(design.p_0/(e*rho), rho, 20*deg, a), Drift(40*a)]
    return beam, packet, Beamline(sections)


if __name__ == "__main__":
    beam, packet, line = build_line()
    options = dict(samples=81, radiation="simple")
    result = line.propagate(beam, packet, spin=Spin((0., 0., 0.)), **options)
    params = dict(electron=asdict(beam), packet=asdict(packet), options=options,
                  elements=[dict(type=type(x).__name__, **asdict(x)) for x in line.elements],
                  origin=line.origin, axes=line.axes, vertical=line.vertical, units="SI")
    rows = save_history(result, "output_rf", params)
    print("Final reference kinetic energy [MeV]:", rows[-1]["K_ref_MeV"])
    print("W_lab:", rows[-1]["W_lab"], "Radiated [eV]:", rows[-1]["radiated_eV"])
