#!/usr/bin/env python3
"""DG-ADVECT-2D-SQUARE -- report figure generator.

Reads the run artifacts (runs_*/results.json, runs_100/fields.npz) and
produces the two report figures:

  fig_fields.png       initial / final / exact nodal fields + error field
  fig_convergence.png  disk-relative L2 error vs mesh size (25/50/100)
                       with the 5% gate line

All numbers are read from the JSON artifacts (zero hand-copy).

Usage:
  python3 benchmarks/DG-ADVECT-2D-SQUARE/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent


def _to_2d(xq: np.ndarray, yq: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten the (nx, ny, nq, nq) tensor-product field to a 2D grid.

    Returns (X2, Y2, C2) with C2[j*l, i*k] = f[i, j, k, l] (rows = y, cols = x).
    """
    nx, ny, nq, _ = f.shape
    X = np.broadcast_to(xq[:, None, :, None], (nx, ny, nq, nq))
    Y = np.broadcast_to(yq[None, :, None, :], (nx, ny, nq, nq))
    C = f.transpose(1, 0, 3, 2)
    return (X.transpose(1, 0, 3, 2).reshape(ny * nq, nx * nq),
            Y.transpose(1, 0, 3, 2).reshape(ny * nq, nx * nq),
            C.reshape(ny * nq, nx * nq))


def fig_fields(out: Path) -> None:
    z = np.load(HERE / "runs_100" / "fields.npz")
    xq, yq = z["xq"], z["yq"]
    panels = [
        (z["u0"], "initial $u_0$ (square, side 0.3)"),
        (z["u1"], "numerical $u(T{=}1)$ after one revolution"),
        (z["uex"], "exact $u(T{=}1) = u_0$ (self-anchored)"),
        (z["u1"] - z["uex"], "error $u(T{=}1) - u_0$"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (data, title) in zip(axes.ravel(), panels):
        X2, Y2, C2 = _to_2d(xq, yq, data)
        cmap = "viridis" if title.startswith(("initial", "numerical", "exact")) else "RdBu_r"
        im = ax.pcolormesh(X2, Y2, C2, shading="auto", cmap=cmap)
        if title.startswith("error"):
            im.set_clim(-0.6, 0.6)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("DG-ADVECT-2D-SQUARE: 100x100 P2, CFL 0.5, one full revolution",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print("wrote", out)


def fig_convergence(out: Path) -> None:
    pts = []
    for n in (25, 50, 100):
        p = HERE / f"runs_{n}" / "results.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        pts.append((n, d["metrics"]["relative_l2_disk"],
                    d["metrics"]["relative_l1_disk"]))
    if len(pts) < 2:
        print("need at least two ladder points; have", len(pts))
        return
    ns = [p[0] for p in pts]
    e2 = [p[1] for p in pts]
    e1 = [p[2] for p in pts]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(ns, e2, "o-", label="disk-relative L2 error")
    ax.loglog(ns, e1, "s--", label="disk-relative L1 error")
    ax.axhline(0.05, color="red", lw=1.2, label="gate: 5% (spec rel_tol)")
    if len(pts) >= 2:
        o = np.log(pts[-1][1] / pts[0][1]) / np.log(pts[0][0] / pts[-1][0])
        ax.set_title(f"observed L2 order (n={ns[0]}..{ns[-1]}): {o:.2f}",
                     fontsize=11)
    ax.set_xlabel("ncells per side")
    ax.set_ylabel("relative error (disk r=0.45)")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print("wrote", out)


def main() -> int:
    fig_fields(HERE / "fig_fields.png")
    fig_convergence(HERE / "fig_convergence.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
