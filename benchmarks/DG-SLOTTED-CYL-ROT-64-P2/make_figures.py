"""Figure generator for DG-SLOTTED-CYL-ROT-64-P2.

Reads the nodal fields saved by run.py (fields_n<ncells>.pt) and the
per-resolution results (results_n<ncells>.json) and writes:
  * fig_fields.png      -- initial / final / error fields (ncells=64)
  * fig_convergence.png -- relative L1 (disk) vs ncells, log-log, tol line

Usage:
  python3 benchmarks/DG-SLOTTED-CYL-ROT-64-P2/make_figures.py
"""
import os, json, glob
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def load_fields(ncells):
    """Return 2D arrays (rows=y, cols=x) on the tensor-product nodal grid."""
    d = torch.load(os.path.join(HERE, f"fields_n{ncells}.pt"))
    x = d["x"].numpy()          # (nx, nq)
    y = d["y"].numpy()          # (ny, nq)
    nx, nqx = x.shape
    ny, nqy = y.shape
    # row index = j*nqy + qy, col index = i*nqx + qx
    X2d = np.broadcast_to(x[None, None, :, :], (ny, nqy, nx, nqx)).reshape(ny * nqy, nx * nqx)
    Y2d = np.broadcast_to(y[:, :, None, None], (ny, nqy, nx, nqx)).reshape(ny * nqy, nx * nqx)
    def to2d(u):
        u = u.numpy()           # (nx, ny, nqx, nqy)
        return u.transpose(1, 0, 3, 2).reshape(ny * nqy, nx * nqx)
    return X2d, Y2d, to2d(d["u0"]), to2d(d["u1"]), to2d(d["uerr"])


def fig_fields(ncells=64):
    X, Y, u0, u1, uerr = load_fields(ncells)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    panels = [
        ("initial field  $u(x,y,0)$", u0, 1.0),
        ("after one revolution  $u(x,y,T{=}1)$", u1, 1.0),
        ("error  $u(T)-u(0)$", uerr, None),
    ]
    for ax, (title, data, vmax) in zip(axes, panels):
        if vmax is None:
            m = float(np.abs(data).max())
            im = ax.pcolormesh(X, Y, data, shading="auto", cmap="RdBu_r",
                               vmin=-m, vmax=m)
        else:
            im = ax.pcolormesh(X, Y, data, shading="auto", cmap="viridis",
                               vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.tick_params(labelsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Zalesak slotted cylinder, rigid rotation, {ncells}x{ncells}, P2, CFL 0.5",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(HERE, "fig_fields.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def fig_convergence():
    pts = []
    for p in sorted(glob.glob(os.path.join(HERE, "results_n*.json"))):
        with open(p) as f:
            r = json.load(f)
        pts.append((int(r["ncells"]), float(r["relative_l1_disk"])))
    pts.sort()
    ns = [p[0] for p in pts]
    es = [p[1] for p in pts]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.loglog(ns, es, "o-", color="tab:blue", lw=1.5, ms=6,
              label="disk-relative L1 error")
    ax.axhline(0.1, color="tab:red", ls="--", lw=1.2, label="tolerance 0.1")
    for i in range(1, len(ns)):
        order = np.log(es[i - 1] / es[i]) / np.log(ns[i] / ns[i - 1])
        ax.annotate(f"order {order:.2f}",
                    xy=((ns[i - 1] * ns[i]) ** 0.5, (es[i - 1] * es[i]) ** 0.5),
                    xytext=(8, 6), textcoords="offset points", fontsize=8)
    ax.set_xlabel("ncells (per side)")
    ax.set_ylabel("relative L1 error (disk r=0.45)")
    ax.set_title("Convergence, one revolution, P2, CFL 0.5")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(HERE, "fig_convergence.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(fig_fields())
    print(fig_convergence())
