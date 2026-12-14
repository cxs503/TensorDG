#!/usr/bin/env python3
"""Report figures for DG-EULER-CURVED-VORTEX (mission 32257).

Reads ``results.json`` (top level) and ``runs/m32257/fields_p2_16x16.npz``
(produced by ``make_fields.py``) and writes two PNGs into ``runs/m32257/``:

* ``convergence.png`` -- relative L2 error vs elements per direction,
  warped vs straight mesh, p=1,2, with h^2 / h^3 reference slopes;
* ``field_comparison.png`` -- numerical density field at t=0.5 (16x16 warped,
  p=2) plus a numerical-vs-exact density profile through the vortex centre.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "m32257"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def convergence_figure(results: dict) -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    for family, marker in (("warped", "o"), ("straight", "s")):
        for degree, colour in ((1, "tab:blue"), (2, "tab:red")):
            pts = results["t05"][str(degree)][family]["runs"]
            cells = np.array(sorted(int(c) for c in pts), float)
            err = np.array([pts[str(int(c))]["error"]["worst"] for c in cells])
            ax.loglog(cells, err, marker + "-", color=colour,
                      label=f"{family} P{degree}")
    counts = np.array([8.0, 16.0])
    for degree, colour in ((1, "tab:blue"), (2, "tab:red")):
        e0 = results["t05"][str(degree)]["warped"]["runs"]["8"]["error"]["worst"]
        ax.loglog(counts, e0 * (counts / counts[0]) ** (-(degree + 1)),
                  ":", color=colour, lw=1.0)
    ax.text(8.2, results["t05"]["1"]["warped"]["runs"]["8"]["error"]["worst"] * 1.15,
            "h$^2$", color="tab:blue", fontsize=8)
    ax.text(8.2, results["t05"]["2"]["warped"]["runs"]["8"]["error"]["worst"] * 1.15,
            "h$^3$", color="tab:red", fontsize=8)
    ax.set_xlabel("elements per direction")
    ax.set_ylabel("worst-field relative $L^2$ error (t=0.5)")
    ax.set_title("Curvilinear DG Euler, isentropic vortex, warped vs straight")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    path = OUT / "convergence.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def field_figure() -> Path:
    data = np.load(OUT / "fields_p2_16x16.npz")
    xg, yg = data["xg"], data["yg"]
    rho, rho_e = data["rho"], data["rho_exact"]

    fig = plt.figure(figsize=(10.5, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.25), wspace=0.28)

    ax = fig.add_subplot(gs[0])
    from matplotlib.tri import Triangulation
    tri = Triangulation(xg.ravel(), yg.ravel())
    cs = ax.tricontourf(tri, rho.ravel(), levels=18, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="density $\\rho$ (numerical, t=0.5)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("16x16 warped mesh, P2, t=0.5")
    ax.set_aspect("equal")

    ax = fig.add_subplot(gs[1])
    # profile along the horizontal line through the vortex centre (y = 0.5)
    yc = 0.5
    cols = np.unique(np.round(xg, 12))
    xs, rn, re = [], [], []
    for xc in cols:
        m = np.abs(xg - xc) < 1e-9
        i = np.argmin(np.abs(yg[m] - yc))
        idx = np.where(m)[0][i]
        xs.append(xc)
        rn.append(rho.ravel()[idx])
        re.append(rho_e.ravel()[idx])
    xs = np.array(xs)
    order = np.argsort(xs)
    ax.plot(xs[order], np.array(rn)[order], "o-", ms=2.5, lw=1.2,
            color="tab:blue", label="numerical $\\rho$ (P2, 16x16 warped)")
    ax.plot(xs[order], np.array(re)[order], "k--", lw=1.2,
            label="exact $\\rho$ (Gaussian isentropic vortex)")
    ax.set_xlabel("x  (line y = 0.5 through the vortex centre)")
    ax.set_ylabel("density $\\rho$")
    ax.set_title("Density profile at t=0.5")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    path = OUT / "field_comparison.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> int:
    results = json.loads((HERE / "results.json").read_text())
    p1 = convergence_figure(results)
    p2 = field_figure()
    print(f"wrote {p1}")
    print(f"wrote {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
