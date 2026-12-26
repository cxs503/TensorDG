#!/usr/bin/env python3
"""Generate report figures for DG-SMOOTH-BUMP-ROT-100-P2 from the saved fields.

Reads field_initial.npz / field_final.npz / field_error.npz (nodal values,
shape (nx, ny, nq, nq)) plus results.json, and writes:
  fig1_initial_final.png   initial vs final field (one revolution)
  fig2_error.png           error field (final - initial) + disk mask
  fig3_crosssection.png    radial cross-section through the bump centre

Run from repo root:  python3 benchmarks/DG-SMOOTH-BUMP-ROT-100-P2/gen_figures.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent


def load_grid(nx: int, ny: int, nq: int):
    """Rebuild the tensor-product nodal coordinate grid (2D arrays)."""
    hx, hy = 1.0 / nx, 1.0 / ny
    # Gauss-Legendre nodes of order nq (same as basis_1d default for the run)
    import numpy.polynomial.legendre as leg
    xi, _ = leg.leggauss(nq)
    xc = (np.arange(nx) + 0.5) * hx
    yc = (np.arange(ny) + 0.5) * hy
    xq = xc[:, None] + 0.5 * hx * xi[None, :]          # (nx, nq)
    yq = yc[:, None] + 0.5 * hy * xi[None, :]          # (ny, nq)
    # 2D plotting grid: rows = y (ny*nq), cols = x (nx*nq)
    X = np.empty((ny * nq, nx * nq))
    Y = np.empty((ny * nq, nx * nq))
    for j in range(ny):
        for i in range(nx):
            X[j * nq:(j + 1) * nq, i * nq:(i + 1) * nq] = xq[i][None, :]
            Y[j * nq:(j + 1) * nq, i * nq:(i + 1) * nq] = yq[j][None, :]
    return X, Y


def to_2d(u: np.ndarray) -> np.ndarray:
    """(nx, ny, nq, nq) -> (ny*nq, nx*nq) plotting array."""
    nx, ny, nq, _ = u.shape
    return u.transpose(1, 3, 0, 2).reshape(ny * nq, nx * nq)


def main():
    res = json.loads((HERE / "results.json").read_text())
    p = res["params"]
    nx = ny = int(p["ncells"])
    nq = 2 * int(p["degree"]) + 3  # basis_1d default nq for the run

    u0 = np.load(HERE / "field_initial.npz")["u"]
    u1 = np.load(HERE / "field_final.npz")["u"]
    ue = np.load(HERE / "field_error.npz")["u"]
    nq = u0.shape[2]
    X, Y = load_grid(nx, ny, nq)
    U0, U1, UE = to_2d(u0), to_2d(u1), to_2d(ue)

    bc = p["bump_center"]
    dr = p["disk_radius"]
    dc = p["disk_center"]

    # ---- Fig 1: initial vs final -----------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, U, title in ((axes[0], U0, "Initial  $u(x,y,0)$"),
                         (axes[1], U1, "Final  $u(x,y,T{=}1)$"),
                         (axes[2], U1 - U0, "$u(T{=}1)-u(0)$  (error)")):
        im = ax.pcolormesh(X, Y, U, shading="auto", cmap="viridis")
        ax.add_patch(Circle(dc, dr, fill=False, color="red", lw=1.2,
                            ls="--", label="disk $r{=}0.28$"))
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[2].set_title(f"$u(T{{=}}1)-u(0)$   max$|\\cdot|$ = {np.abs(UE).max():.2e}")
    fig.suptitle("DG-SMOOTH-BUMP-ROT-100-P2  (P2, 100x100, CFL 0.5, one revolution)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(HERE / "fig1_initial_final.png", dpi=110)
    plt.close(fig)

    # ---- Fig 2: error field with disk mask -------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    im = axes[0].pcolormesh(X, Y, np.abs(UE), shading="auto", cmap="magma")
    axes[0].add_patch(Circle(dc, dr, fill=False, color="cyan", lw=1.4, ls="--"))
    axes[0].set_title("Absolute error $|u(T{=}1)-u(0)|$")
    axes[0].set_aspect("equal"); axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    # radial profile of the error about the disk centre
    rr = np.sqrt((X - dc[0]) ** 2 + (Y - dc[1]) ** 2)
    bins = np.linspace(0, 0.5, 101)
    bidx = np.digitize(rr.ravel(), bins)          # 0..101
    valid = (bidx >= 1) & (bidx <= 100)
    bidx_v = bidx[valid] - 1                       # 0..99
    vals = np.abs(UE).ravel()[valid]
    sums = np.bincount(bidx_v, weights=vals, minlength=100)
    counts = np.bincount(bidx_v, minlength=100)
    e_prof = sums / np.maximum(counts, 1)
    rc = 0.5 * (bins[:-1] + bins[1:])
    axes[1].plot(rc, e_prof, lw=1.6, color="crimson")
    axes[1].axvline(dr, color="cyan", ls="--", lw=1.2, label="disk edge $r{=}0.28$")
    axes[1].set_xlabel("radius from centre (0.5, 0.5)")
    axes[1].set_ylabel("mean $|u(T{=}1)-u(0)|$")
    axes[1].set_title("Radial error profile")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(HERE / "fig2_error.png", dpi=110)
    plt.close(fig)

    # ---- Fig 3: radial cross-section through the bump centre ------------
    # line y = bc[1], x in [0,1]; compare initial, final, and exact bump
    fig, ax = plt.subplots(figsize=(8, 4.6))
    # exact initial bump along the line
    xs = np.linspace(0, 1, 2001)
    R = p["bump_radius"]
    rline = np.sqrt((xs - bc[0]) ** 2 + 0.0)
    uexact = np.where(rline <= R, (1 - (rline / R) ** 2) ** 2, 0.0)
    ax.plot(xs, uexact, "k-", lw=1.6, label="exact smooth bump")
    # sample the DG field along the line (nearest nodal row)
    # find the nodal row closest to y = bc[1]
    row = int(np.argmin(np.abs(Y[:, 0] - bc[1])))
    ax.plot(X[row, :], U0[row, :], "b.", ms=2, alpha=0.7, label="DG initial (nodal)")
    ax.plot(X[row, :], U1[row, :], "r.", ms=2, alpha=0.7, label="DG final (nodal)")
    ax.set_xlabel("x  (along $y=0.35$)")
    ax.set_ylabel("u")
    ax.set_title("Cross-section through bump centre")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "fig3_crosssection.png", dpi=110)
    plt.close(fig)

    print("figures written:",
          [f.name for f in HERE.glob("fig*.png")])


if __name__ == "__main__":
    main()
