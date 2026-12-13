#!/usr/bin/env python3
"""Generate report figures for DG-ZALESAK-SLOTTED-CYL (m31939).

Figures (written to this directory / figures/):
  fig1_fields.png       initial / final / exact nodal fields + |error| field
  fig2_convergence.png  disk-relative L1 error vs ncells (P2 ladder: 10, 25,
                        100), with the pre-registered 5% gate line and the
                        design-order reference slope (L1: p+1 = 3)

All numbers are read programmatically from the run artifacts (zero hand-copy).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load_ladder() -> dict:
    """Collect ncells -> relative_l1_disk from the stored ladder artifacts."""
    pts: dict[int, float] = {}
    for name, n in (("ladder_10x10.json", 10), ("ladder_25x25.json", 25)):
        p = HERE / "runs" / name
        if p.exists():
            d = json.loads(p.read_text())
            pts[n] = d["metrics"]["relative_l1_disk"]
    p = HERE / "runs" / "results.json"
    if p.exists():
        d = json.loads(p.read_text())
        pts[d["ncells"]] = d["metrics"]["relative_l1_disk"]
    return pts


def fig1() -> None:
    f = np.load(HERE / "runs" / "fields.npz")
    xq, yq = f["xq"], f["yq"]
    u0, u1, uex = f["u0"], f["u1"], f["uex"]

    def to2d(a):
        return a.transpose(0, 2, 1, 3).reshape(a.shape[0] * a.shape[2],
                                                a.shape[1] * a.shape[3])

    X = to2d(np.broadcast_to(xq[:, None, :, None], u0.shape))
    Y = to2d(np.broadcast_to(yq[None, :, None, :], u0.shape))
    u0, u1, uex = to2d(u0), to2d(u1), to2d(uex)
    err = np.abs(u1 - uex)

    fig, ax = plt.subplots(2, 2, figsize=(8.5, 7.8))
    panels = [
        (u0, "initial slotted cylinder  u(x, 0)"),
        (u1, "final numerical  u(x, T=1)"),
        (uex, "exact  u(x, T=1) = u(x, 0)"),
        (err, "|u_num - u_exact| at T=1"),
    ]
    vmax = max(float(u1.max()), float(uex.max()))
    for a, (data, title) in zip(ax.ravel(), panels):
        a.pcolormesh(X, Y, data, shading="auto",
                     cmap="viridis" if title != panels[3][1] else "magma",
                     vmin=0.0, vmax=vmax if title != panels[3][1] else None)
        a.set_title(title, fontsize=11)
        a.set_aspect("equal")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.add_patch(plt.Circle((0.5, 0.5), float(f["disk_radius"]),
                               fill=False, color="w", ls="--", lw=1.2))
        a.set_xlabel("x")
        a.set_ylabel("y")
    fig.suptitle("DG-ZALESAK-SLOTTED-CYL: Zalesak slotted cylinder after one full "
                 "revolution (100x100, P2, CFL 0.5; dashed circle = gate disk r=0.45)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "fig1_fields.png", dpi=95)
    plt.close(fig)


def fig2() -> None:
    pts = load_ladder()
    ns = sorted(pts)
    errs = [pts[n] for n in ns]
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    ax.loglog(ns, errs, "o-", color="tab:blue", lw=1.5,
              label="disk-relative L1 error (P2, CFL 0.5)")
    # design-order reference slope: L1 error ~ h^(p+1) = h^3
    if len(ns) >= 2:
        n0, e0 = ns[0], pts[ns[0]]
        ax.loglog([n0, ns[-1]], [e0, e0 * (n0 / ns[-1]) ** 3], "k--",
                  lw=1.0, label="design slope L1 ~ h$^{p+1}$ = h$^3$")
    ax.axhline(0.05, color="tab:red", ls=":", lw=1.5,
               label="pre-registered gate: 5%")
    ax.set_xlabel("cells per side (ncells)")
    ax.set_ylabel("disk-relative L1 error after one revolution")
    ax.set_title("DG-ZALESAK-SLOTTED-CYL convergence ladder (P2)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_convergence.png", dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    print("figures ->", FIG)
