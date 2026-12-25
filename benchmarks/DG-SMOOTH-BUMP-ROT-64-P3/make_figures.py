#!/usr/bin/env python3
"""DG-SMOOTH-BUMP-ROT-64-P3 -- report figures (matplotlib, PNG).

Reads runs/fields.npz (64x64 P3 declared run) and the ladder results.json
files; writes fig_fields.png and fig_convergence.png into this directory.
All numbers are read from the JSON/NPZ artifacts (zero hand-copying).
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


def _to_2d(u: np.ndarray, xq: np.ndarray, yq: np.ndarray):
    """Tensor-product nodal field (nx, ny, nqx, nqy) -> 2D arrays for pcolormesh.

    The nodal field is a tensor-product polynomial, so its value at
    (xq[i,k], yq[j,l]) is well-defined; flatten the two 1D node sets.
    """
    xs = xq.ravel()
    ys = yq.ravel()
    X, Y = np.meshgrid(xs, ys)
    C = u.reshape(len(xs), len(ys)).T   # C[n, m] = u[i, j, k, l]
    return X, Y, C


def fig_fields() -> Path:
    d = np.load(RUNS / "fields.npz")
    xq, yq = d["xq"], d["yq"]
    u0, u1, uex = d["u0"], d["u1"], d["uex"]
    disk_r = float(d["disk_radius"])
    cx, cy = float(d["center"][0]), float(d["center"][1])

    X, Y, C0 = _to_2d(u0, xq, yq)
    _, _, C1 = _to_2d(u1, xq, yq)
    _, _, Cex = _to_2d(uex, xq, yq)
    Cerr = np.abs(C1 - Cex)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    panels = [
        (axes[0, 0], C0, "initial  $u(0)$ (projected)"),
        (axes[0, 1], C1, "final  $u(T{=}1)$ (numerical)"),
        (axes[1, 0], Cex, "exact  $u(T{=}1){=}u(0)$"),
        (axes[1, 1], Cerr, "|error| at $T{=}1$"),
    ]
    vmax = max(float(C0.max()), float(C1.max()), 1e-3)
    for ax, data, title in panels:
        im = ax.pcolormesh(X, Y, data, shading="auto",
                           cmap="viridis", vmin=0.0, vmax=vmax)
        th = np.linspace(0, 2 * np.pi, 256)
        ax.plot(cx + disk_r * np.cos(th), cy + disk_r * np.sin(th),
                "r--", lw=1.0, label="gate disk r=0.28")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("DG-SMOOTH-BUMP-ROT-64-P3: 64x64 P3, one revolution "
                 "(omega=2*pi, T=1, CFL 0.5)", y=0.995)
    fig.tight_layout()
    out = HERE / "fig_fields.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def fig_convergence() -> Path:
    pts = []
    for tag, path in (("P3", "ladder16"), ("P3", "ladder32"), ("P3", "."),
                      ("P2", "p2_64")):
        p = RUNS / path / "results.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        pts.append((tag, rec["ncells"], rec["metrics"]["relative_l1_disk"],
                    rec["metrics"]["peak_retention"]))
    p3 = sorted((n, e) for tag, n, e, _ in pts if tag == "P3")
    p2 = [(n, e) for tag, n, e, _ in pts if tag == "P2"]
    eoc = None
    if len(p3) >= 2:
        (n1, e1), (n2, e2) = p3[0], p3[-1]
        eoc = float(np.log(e1 / e2) / np.log(n2 / n1))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    if p3:
        a1.loglog([n for n, _ in p3], [e for _, e in p3], "o-",
                  label="P3 (this case)")
    if p2:
        a1.loglog([n for n, _ in p2], [e for _, e in p2], "s--",
                  label="P2 (degree sensitivity)")
    a1.axhline(0.03, color="r", ls=":", lw=1.2, label="3% gate")
    a1.set_xlabel("ncells per side")
    a1.set_ylabel("disk-relative L1 error")
    a1.set_title(f"convergence (EOC P3 16->64 = {eoc:.2f})" if eoc else
                 "convergence")
    a1.legend(fontsize=9)
    a1.grid(True, which="both", alpha=0.3)

    pr = [(n, r) for tag, n, _, r in pts]
    a2.semilogx([n for n, _ in pr], [r for _, r in pr], "o-")
    a2.axhline(0.97, color="r", ls=":", lw=1.2,
               label="3% gate (retention > 0.97)")
    a2.set_xlabel("ncells per side")
    a2.set_ylabel("peak retention (nodal max / 1.0)")
    a2.set_title("peak preservation")
    a2.legend(fontsize=9)
    a2.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = HERE / "fig_convergence.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print("wrote", fig_fields())
    print("wrote", fig_convergence())
