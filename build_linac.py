"""Edit build_line() to change the injector and the beamline. All internal units are SI."""
import argparse
from dataclasses import asdict
from pathlib import Path

from vortexbeam import (Beamline, Dipole, Drift, Electron, LaguerreGaussian,
                        Quadrupole, RFCavity, Solenoid, Spin)
from vortexbeam.units import MeV, deg, mm, um, e
from vortexbeam.output import save_history


def build_line():
    electron = Electron(K=200*MeV)  # kinetic energy of the reference electron
    packet = LaguerreGaussian(ell=3, radial_n=0, R_perp=3*um, R_parallel=.3*um)
    polarization = (0., 1., 0.)  # fixed lab xyz, +y along injection
    theta = 35*deg
    rho = .325/theta
    a = 10*mm
    elements = [
        Drift(40*a, name="D1"),
        Dipole(B_0=electron.p_0/(e*rho), rho=rho, theta=theta, a=a, name="B1"),
        Drift(40*a, name="D2"),
    ]
    return electron, packet, polarization, Beamline(elements)


def run(args):
    electron, packet, polarization, line = build_line()
    if args.polarization is not None:
        polarization = tuple(args.polarization)
    spin = None if args.no_spin else Spin(
        polarization_xyz=polarization, order=args.spin_order,
        radius=args.radius, step_fraction=args.spin_step,
        entrance_wigner=not args.no_wigner)
    options = dict(samples=args.samples, radiation=args.radiation, seed=args.seed,
                   histories=args.histories, rtol=args.rtol, boost_order=args.boost_order,
                   waist_distance=args.waist_m)
    result = line.propagate(electron, packet, spin=spin, **options)
    params = dict(electron=asdict(electron), packet=asdict(packet), options=options,
                  elements=[dict(type=type(x).__name__, **asdict(x)) for x in line.elements],
                  origin=line.origin, axes=line.axes, vertical=line.vertical, units="SI")
    rows = save_history(result, args.out, params)
    print(f"{args.out} | {args.radiation} | W_lab = {rows[-1]['W_lab']:.10g} | "
          f"N_gamma = {result.expected_photons:.6g} | E_rad = {result.expected_radiated_energy/e:.8g} eV")
    if spin is not None:
        print("Final <S>/hbar (lab xyz) =", [float(rows[-1]['spin_hbar_'+k]) for k in 'xyz'])
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--samples", type=int, default=121, help="output times on the entire line")
    p.add_argument("--radiation", choices=["none", "simple", "full", "recoils"], default="full")
    p.add_argument("--histories", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-spin", action="store_true")
    p.add_argument("--no-wigner", action="store_true", help="omit entrance spin boost")
    p.add_argument("--polarization", type=float, nargs=3, metavar=("PX", "PY", "PZ"))
    p.add_argument("--spin-order", type=int, choices=[0, 1, 2], default=2)
    p.add_argument("--spin-step", type=float, default=.75, help="fraction of shortest field time")
    p.add_argument("--radius", type=int, help="basis radius in occupation space")
    p.add_argument("--rtol", type=float, default=3e-10)
    p.add_argument("--boost-order", type=int, default=10)
    p.add_argument("--waist-m", type=float, default=0.)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
