#!/usr/bin/env python3
"""Generate report figures for DG-COSBELL-ROT-100-P3 (m30643).

Figures (written to this directory / figures/):
  fig1_fields.png       initial / final / exact nodal fields + |error| field
  fig2_convergence.png  disk-relative L1 error vs ncells, P1/P2/P3 ladders,
                        with the pre-registered 5% gate line and design-order
                        reference slopes (L1: p+1)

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
REPO = HERE.parents[1]
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load_ladder() -> dict:
    """Collect (ncells, degree) -> relative_l1_disk from stored + new artifacts."""
    pts: dict[tuple[int, int], float] = {}
    stored = REPO / "validation/solid_body_rotation_2d/results.json"
    if stored.exists():
        for r in json.loads(stored.read_text())["runs"]:
            pts[(r["ncells"], r["degree"])] = r["metrics"]["relative_l1_disk"]
    # new declared run (default outdir of run.py)
    p = HERE / "runs" / "results.json"
    if p.exists():
        d = json.loads(p.read_text())
        pts[(d["ncells"], d["degree"])] = d["metrics"]["relative_l1_disk"]
    # P3 ladder points (16:3, 25:3) from local runs -- read from any
    # results.json found in this directory tree (runs/ or ladder subdirs)
    for rj in sorted(HERE.glob("**/results.json")):
        try:
            d = json.loads(rj.read_text())
            pts[(d["ncells"], d["degree"])] = d["metrics"]["relative_l1_disk"]
        except Exception:
            pass
    return pts


def fig1() -> None:
    f = np.load(HERE / "runs" / "fields.npz")
    xq, yq = f["xq"], f["yq"]
    u0, u1, uex = f["u0"], f["u1"], f["uex"]
    # (nx, ny, nqx, nqy) -> 2D grid (nx*nqx, ny*nqy)
    def to2d(a):
        return a.transpose(0, 2, 1, 3).reshape(a.shape[0] * a.shape[2],
                                                a.shape[1] * a.shape[3])
    X = to2d(np.broadcast_to(xq[:, None, :, None], u0.shape))
    Y = to2d(np.broadcast_to(yq[None, :, None, :], u0.shape))
    u0, u1, uex = to2d(u0), to2d(u1), to2d(uex)
    err = np.abs(u1 - uex)

    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    panels = [
        (u0, "initial bell  u(x, 0)"),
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
    fig.suptitle("DG-COSBELL-ROT-100-P3: cosine bell after one full revolution "
                 "(100x100, P3, CFL 0.5; dashed circle = gate disk r=0.45)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "fig1_fields.png", dpi=140)
    plt.close(fig)
    print("wrote", FIG / "fig1_fields.png")


def fig2() -> None:
    pts = load_ladder()
    p1 = sorted((n, e) for (n, d), e in pts.items() if d == 1)
    p2 = sorted((n, e) for (n, d), e in pts.items() if d == 2)
    p3 = sorted((n, e) for (n, d), e in pts.items() if d == 3)

    fig, a = plt.subplots(figsize=(7.2, 5.2))
    for data, lab, col in ((p1, "P1 (L1 design order 2)", "tab:blue"),
                           (p2, "P2 (L1 design order 3)", "tab:red"),
                           (p3, "P3 (L1 design order 4)", "tab:green")):
        if not data:
            continue
        ns = [n for n, _ in data]
        es = [e for _, e in data]
        a.loglog(ns, es, "o-", color=col, label=lab, ms=6)
    # design-order reference slope through the finest P3 point
    if p3:
        n0, e0 = p3[-1]
        a.loglog([n0 / 4, n0], [e0 * 4 ** 4, e0], ":", color="tab:green",
                 label="slope 4 (P3 design)")
    a.axhline(0.05, color="k", ls="--", lw=1.2, label="pre-registered gate: 5%")
    a.set_xlabel("ncells per side")
    a.set_ylabel("disk-relative L1 error (r = 0.45)")
    a.set_title("Convergence: cosine bell, one full revolution, CFL 0.5\n"
                "(P1: n=16,25,32; P2: n=16,25,50,100; P3: n=16,25,100)")
    a.grid(True, which="both", alpha=0.3)
    a.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_convergence.png", dpi=140)
    plt.close(fig)
    print("wrote", FIG / "fig2_convergence.png")


if __name__ == "__main__":
    fig1()
    fig2()
