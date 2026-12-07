#!/usr/bin/env python3
"""Report figures for DG-COSBELL-ROT-100-P3 audit (m30708).

Reads runs/fields.npz from the fresh rerun and produces:
  fig1_field.png      final field vs exact field (contour) + L1 error map
  fig2_profile.png    cross-section through the bell centre: u1 vs uex vs u0
  fig3_mass_peak.png  mass drift + peak retention summary bars

All numbers are read from the artifact (zero hand-copy).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)


def main() -> None:
    npz = np.load(RUNS / "fields.npz")
    xq, yq = npz["xq"], npz["yq"]
    u0, u1, uex = npz["u0"], npz["u1"], npz["uex"]
    R = float(npz["disk_radius"])
    cx, cy = (float(v) for v in npz["center"])
    res = json.loads((RUNS / "results.json").read_text())
    m = res["metrics"]

    nx, nq = xq.shape
    ny = yq.shape[0]
    # cell-centre grid for contouring (average over quadrature nodes)
    xc = xq.mean(axis=1)
    yc = yq.mean(axis=1)
    U0 = u0.mean(axis=(2, 3))
    U1 = u1.mean(axis=(2, 3))
    UEX = uex.mean(axis=(2, 3))
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    X = X.T
    Y = Y.T

    # ---- fig 1: fields + error map -------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for a, U, ttl in ((ax[0], U1, "numerical u(T=1)"),
                      (ax[1], UEX, "exact u(0)"),
                      (ax[2], U1 - UEX, "error u(T=1) - u(0)")):
        im = a.pcolormesh(X, Y, U, shading="auto", cmap="viridis")
        a.add_patch(plt.Circle((cx, cy), R, fill=False, color="red", lw=1.2, ls="--"))
        a.set_title(ttl)
        a.set_aspect("equal")
        a.set_xlabel("x")
        a.set_ylabel("y")
        fig.colorbar(im, ax=a, fraction=0.046)
    ax[2].set_title(f"error (disk rel L1 = {m['relative_l1_disk']:.3e})")
    fig.suptitle("DG-COSBELL-ROT-100-P3: cosine bell after one rigid-body revolution "
                 "(100x100, P3, CFL 0.5; red dashed = gate disk r=0.45)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_field.png", dpi=85, bbox_inches="tight")
    plt.close(fig)

    # ---- fig 2: cross-section through bell centre ----------------------
    # bell centre at t=1 is back at (0.5, 0.75); take a horizontal slice y=0.75
    j = int(round(0.75 * ny))
    row0 = u0[:, j, :, :].mean(axis=(1, 2))
    row1 = u1[:, j, :, :].mean(axis=(1, 2))
    rowex = uex[:, j, :, :].mean(axis=(1, 2))
    xs = xq.mean(axis=1)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(xs, row0, ":", color="0.45", lw=1.6, label="u(0) initial")
    ax.plot(xs, rowex, "-", color="tab:blue", lw=1.8, label="exact u(T=1)=u(0)")
    ax.plot(xs, row1, "--", color="tab:red", lw=1.8, label="numerical u(T=1)")
    ax.set_title(f"cross-section at y=0.75 (through bell centre); "
                 f"peak retention = {m['peak_retention']:.6f}")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_profile.png", dpi=85, bbox_inches="tight")
    plt.close(fig)

    # ---- fig 3: gate summary -------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.0))
    gates = [("disk rel L1\n(gate < 5e-2)", m["relative_l1_disk"], 0.05),
             ("mass drift rel\n(gate < 1e-12)", m["mass_drift_rel"], 1e-12)]
    for a, (ttl, val, thr) in zip(ax, gates):
        a.bar([0], [val], width=0.5, color="tab:green" if val < thr else "tab:red")
        a.axhline(thr, color="red", ls="--", lw=1.4, label=f"gate {thr:g}")
        a.set_yscale("log")
        a.set_title(ttl)
        a.set_xticks([0])
        a.set_xticklabels(["value"])
        a.annotate(f"{val:.3e}", (0, val), textcoords="offset points", xytext=(0, 8),
                   ha="center")
        a.legend()
    ax[1].annotate(f"peak retention = {m['peak_retention']:.6f} (gate > 0.95)",
                   (0.5, 0.5), xycoords="axes fraction", ha="center",
                   bbox=dict(boxstyle="round", fc="lightyellow"))
    fig.suptitle("DG-COSBELL-ROT-100-P3 rerun (m30708 audit) vs pre-registered gates")
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_mass_peak.png", dpi=85, bbox_inches="tight")
    plt.close(fig)
    print("figures ->", FIGS)


if __name__ == "__main__":
    main()
