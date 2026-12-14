"""Reproduce the four control runs on exactly the same line."""
import argparse
import csv
from pathlib import Path
from build_linac import parser, run


def compare(out):
    summary = []
    for mode in ("none", "full"):
        for spin in (False, True):
            directory = out/(mode+("_spin" if spin else "_scalar"))
            args = ["--out", str(directory), "--radiation", mode]
            run(parser().parse_args(args if spin else args+["--no-spin"]))
            with (directory/"observables.csv").open(encoding="utf-8") as f:
                last = list(csv.DictReader(f))[-1]
            summary.append(dict(radiation=mode, spin=spin, **{k:last.get(k, "") for k in
                ("time_ps", "K_ref_MeV", "W_lab", "spin_hbar_x", "spin_hbar_y", "spin_hbar_z",
                 "spin_long_hbar", "N_gamma_expected", "radiated_eV", "lab_ok", "rest_ok")}))
    with (out/"summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("comparison"))
    compare(p.parse_args().out)
