"""Plot a saved history without running the solver."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(path, out):
    d = np.genfromtxt(path, delimiter=",", names=True)
    t = d["time_ps"]*.001
    fig, grid = plt.subplots(2, 2, figsize=(11,6.7), sharex=True, layout="constrained")
    blue, teal, purple, gold, ink = "#1e5c9d", "#007f75", "#7445a1", "#bd510d", "#172d44"
    a, b, q, r = grid.ravel()
    fig.suptitle("Эволюция электронного пакета", color=ink, fontsize=17, weight="bold")
    a.plot(t, d["W_lab"], color=blue, lw=2.2)
    a.set_title(r"Относительная ширина ОУМ  $W_{\mathrm{lab}}$")
    if "spin_hbar_x" in d.dtype.names:
        b.set_title(r"Средний спин в единицах $\hbar$")
        for key, label, color in zip(("x","y","z","long"), ("x","y","z","вдоль ⟨p⟩"),
                                       (blue, teal, gold, purple)):
            b.plot(t, d["spin_long_hbar" if key=="long" else "spin_hbar_"+key], label=label, color=color, lw=2,
                   ls="--" if key=="long" else "-")
        b.legend(frameon=False, loc="lower left", ncol=2, fontsize=9)
    else:
        b.set_title(r"Компоненты среднего ОУМ в единицах $\hbar$")
        for k, color in zip("xyz", (blue, teal, gold)):
            b.plot(t, d["L_hbar_"+k], color=color, lw=2., label=k)
        b.legend(frameon=False)
    q.set_title("Средняя энергия излучения, эВ")
    q.plot(t, d["radiated_eV"], color=gold, lw=2.2)
    r.set_title(r"Сопутствующий срез  $W_{*}$  (линейная оценка)")
    ok = d["rest_ok"].astype(bool)
    r.plot(t, np.where(ok, d["W_rest_linear"], np.nan), color=teal, lw=2.2)
    if not ok.all():
        edges = np.r_[t[0], (t[1:]+t[:-1])/2, t[-1]]
        bounds = np.flatnonzero(np.diff(np.r_[False, ~ok, False]))
        for i,j in bounds.reshape(-1,2):
            r.axvspan(edges[i], edges[j], color="#e5e9ef", zorder=-2)
        r.text(.97,.90,"Серым отмечены участки, где\nлинейная оценка ненадёжна",
               transform=r.transAxes, ha="right", va="top", fontsize=9, color=ink,
               bbox=dict(boxstyle="round,pad=.35", fc="white", ec="none", alpha=.85))
    for ax in grid.ravel():
        ax.set_xlim(t.min(), t.max())
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#a2adb9")
        ax.tick_params(colors=ink)
        ax.title.set_color(ink)
        ax.grid(True, color="#cbd3df", lw=.65, alpha=.56)
    for ax in (q,r):
        ax.set_xlabel("Лабораторное время, нс")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, nargs="?", default=Path("output/observables.csv"))
    p.add_argument("--out", type=Path)
    opt = p.parse_args()
    plot(opt.csv, opt.out or opt.csv.parent/"evolution.png")
