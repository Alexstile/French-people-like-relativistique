"""Numerical histories for spinful and scalar tracks. All NPZ arrays are pickle-free."""
from dataclasses import asdict
import csv
import json
from pathlib import Path
import warnings

import numpy as np

from .quantum import PAULI
from .spin import SpinResult
from .radiation import RecoilResult
from .units import c, e, m_e, hbar, MeV, um
from ._synchrotron import _local_spectrum


def _xyz(row, name, vector):
    row.update({name+"_"+k: x for k, x in zip("xyz", vector)})


def _json_value(x):
    if isinstance(x, (np.generic, np.ndarray)):
        return x.tolist()
    raise TypeError(type(x).__name__)


def save_history(result, out, parameters=None, threshold=.05):
    """Export the common time grid, moments, density factors and channel data."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    spin = isinstance(result, SpinResult)
    orbital = result.orbital if spin else result
    recoil = isinstance(orbital, RecoilResult)
    orbit = orbital.coherent if recoil else orbital
    points = orbit.points
    rows, arrays = [], {}
    for i, p in enumerate(points):
        lab = result.observables_at(i)
        rest = result.observables_at(i, rest=True)
        R = p.axes
        rot = np.kron(np.eye(2), R)
        mean_r, mean_pi = p.r_0 + R @ lab.mean_r, p.pi_0 + R @ lab.mean_pi
        L = R @ lab.mean_hbar
        cov = rot @ lab.Sigma @ rot.T
        velocity, D = p._kinematics[1:]
        pi_delta = mean_pi-p.pi_0
        K_mean = p.K+velocity @ pi_delta+.5*np.sum(D*(cov[3:, 3:]+np.outer(pi_delta, pi_delta)))
        d = p.diagnostics
        eps_p = np.sqrt(max(0., np.trace(cov[3:, 3:])+pi_delta @ pi_delta))/(p.gamma*m_e*c)
        tangent = mean_pi/np.linalg.norm(mean_pi) if np.linalg.norm(mean_pi) else R[:, 1]
        r_long2 = tangent @ cov[:3, :3] @ tangent
        p_long2 = tangent @ cov[3:, 3:] @ tangent
        local = _local_spectrum(p.pi_0, p.gamma, velocity, p._force) if orbital.radiation != "none" else None
        fraction = hbar*local.omega_c/(p.gamma*m_e*c*c) if local is not None else 0.
        row = dict(time_s=p.t, time_ps=p.t*1e12, path_m=p.s, K_ref_MeV=p.K/MeV,
                   kinetic_MeV=K_mean/MeV, W_lab=lab.W, W_rest_linear=rest.W,
                   L_long_hbar=L @ tangent, N_gamma_expected=p.photons_expected,
                   radiated_eV=p.energy_radiated_J/e, critical_fraction=fraction,
                   rms_r_long_um=np.sqrt(max(0., r_long2))/um,
                   rms_r_trans_um=np.sqrt(max(0., np.trace(cov[:3, :3])-r_long2))/um,
                   rms_p_long_mc=np.sqrt(max(0., p_long2))/(m_e*c),
                   rms_p_trans_mc=np.sqrt(max(0., np.trace(cov[3:, 3:])-p_long2))/(m_e*c),
                   eps_p=eps_p, eps_x=d.epsilon_x, eps_curvature=d.epsilon_rho,
                   eps_omega=d.epsilon_omega, aperture_ratio=d.aperture_ratio,
                   rest_slice_ratio=d.rest_slice_ratio,
                   lab_ok=int(max(eps_p, d.epsilon_x, d.epsilon_rho, d.epsilon_omega)<threshold
                              and d.aperture_ratio < 1))
        row['rest_ok'] = int(row['lab_ok'] and d.rest_linear_ok())
        for key, vec in (("mean_r_m", mean_r), ("mean_p_mc", mean_pi/(m_e*c)), ("L_hbar", L),
                         ("E_V_m", p.field.E), ("B_T", p.field.B)):
            _xyz(row, key, vec)
        if spin:
            rho = result.rho_spin[i]
            S = .5*np.einsum("aij,ji->a", PAULI, rho).real
            _xyz(row, "spin_hbar", S)
            row.update(spin_long_hbar=S @ tangent, spin_purity=np.trace(rho@rho).real,
                       trace_rho=np.trace(rho).real, edge_population=result.edge_population[i])
        rows.append(row)
        values = dict(time_s=p.t, path_m=p.s, reference_position_m=p.r_0,
                      reference_momentum_SI=p.pi_0, axes=R, canonical_map=p.S,
                      kinetic_rows=p._kinetic[0], kinetic_offset=p._kinetic[1],
                      mean_r_m=mean_r, mean_pi_SI=mean_pi, covariance_kinetic_SI=cov,
                      L_hbar=L, cov_L_hbar2=R @ (lab.V/hbar**2) @ R.T,
                      rest_cov_local_SI=rest.Sigma, rest_L_local_hbar=rest.mean_hbar,
                      rest_V_local_hbar2=rest.V/hbar**2, electric_V_m=p.field.E, magnetic_T=p.field.B,
                      W_lab=lab.W, W_rest_linear=rest.W, rest_ok=row['rest_ok'])
        for key, value in (("Y", p.Y), ("commutator_defect", p._commutator_defect),
                           ("mean_recoil", p._mean_recoil)):
            if value is not None:
                values[key] = value
        for key, value in values.items():
            arrays.setdefault(key, []).append(value)
    if spin:
        arrays.update(rho_spin=result.rho_spin, factors=result.factors, basis_occupations=result.occupations)
    if recoil:
        for key in ("photon_history", "photon_time", "photon_energy", "photon_direction",
                    "photon_count", "radiated_energy"):
            arrays[key] = getattr(orbital, key)
        arrays['entrance_displacement'] = orbital._entrance_displacement
    maximum = {k:float(max(row[k] for row in rows)) for k in
               ("eps_p", "eps_x", "eps_curvature", "eps_omega", "aperture_ratio",
                "rest_slice_ratio", "critical_fraction")}
    maximum["orbital_eps_p_internal"] = float(orbit.max_epsilon_p)
    notices = []
    if not all(row['lab_ok'] for row in rows) or orbit.max_epsilon_p >= threshold:
        notices.append("Проверьте квадратичное приближение в ЛСО, апертуру и шаг по времени.")
    n_bad = sum(not r['rest_ok'] for r in rows)
    if n_bad:
        notices.append(f"Сопутствующий линейный срез ненадёжен в {n_bad}/{len(rows)} точках. См. rest_ok.")
    if maximum['critical_fraction'] > .01:
        notices.append("Проверьте условие мягкой отдачи фотонов.")
    if spin and max(result.edge_population) > 1e-8:
        notices.append("Увеличьте Spin.radius и проверьте сходимость.")
    if orbit.cp_min_eigenvalue is not None and orbit.cp_min_eigenvalue < -1e-9:
        notices.append("Отрицательное собственное число CP-матрицы. Проверьте сходимость канала.")
    for msg in notices:
        warnings.warn(msg, stacklevel=2)
    report = dict(parameters=parameters, spin=asdict(result.config) if spin else None,
                  radiation=orbital.radiation, samples=len(rows), diagnostics=maximum,
                  warning_threshold=threshold, warnings=notices, rest_unreliable=n_bad,
                  input_projection_loss=orbit.input_projection_loss,
                  cp_min_eigenvalue=orbit.cp_min_eigenvalue, symplectic_error=orbit.symplectic_error,
                  expected_photons=orbital.expected_photons,
                  expected_energy_eV=orbital.expected_radiated_energy/e)
    if recoil:
        report.update(sample_mean_photons=orbital.photon_count.mean(),
                      sample_mean_energy_eV=orbital.radiated_energy.mean()/e)
    with (out/"observables.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/"density_history.npz", **arrays)
    (out/"run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                          default=_json_value, allow_nan=False), encoding="utf-8")
    return rows
