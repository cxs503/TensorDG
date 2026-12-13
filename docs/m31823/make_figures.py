#!/usr/bin/env python3
"""Generate report figures for DG-LID-CAVITY-RE100 (m31823).

Reads the cluster-produced JSONs (results_*.json, field_*.json) and writes
PNGs:
  fig1_field.png      - velocity field (u, v) at the final time
  fig2_profiles.png   - centreline u(x=0.5,y) and v(x,y=0.5) vs Ghia 1982
  fig3_convergence.png- steady-state check: t=20 vs t=40 profiles (if present)

All numbers are read from the JSONs (zero hand-copy).
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


def fig1_field(field_name="field.json", out="fig1_field.png"):
    f = load(field_name)
    x = np.array(f["x"])
    y = np.array(f["y"])
    U = np.array(f["u"])  # U[a, b] = u(x[a], y[b])
    V = np.array(f["v"])
    X, Y = np.meshgrid(x, y, indexing="ij")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, F, name in ((axes[0], U, "u"), (axes[1], V, "v")):
        cs = ax.contourf(X, Y, F, levels=24, cmap="RdBu_r")
        ax.contour(X, Y, F, levels=[0.0], colors="k", linewidths=0.8)
        ax.set_title(f"{name} at t=20 (16x16 P2, Re=100)")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_aspect("equal")
        fig.colorbar(cs, ax=ax, label=name)
    W = np.sqrt(U**2 + V**2)
    cs = axes[2].contourf(X, Y, W, levels=24, cmap="viridis")
    axes[2].set_title("speed |w|")
    axes[2].set_xlabel("x"); axes[2].set_ylabel("y")
    axes[2].set_aspect("equal")
    fig.colorbar(cs, ax=axes[2], label="|w|")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, out), dpi=140)
    plt.close(fig)
    print("wrote", out)


def fig2_profiles(res_name="results.json", out="fig2_profiles.png"):
    r = load(res_name)
    gu, gv = r["ghia_u"], r["ghia_v"]
    un, vn = r["u_profile_num"], r["v_profile_num"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(gu["u"], gu["y"], "o-", color="tab:blue", ms=4,
                 label="Ghia 1982 (ref)")
    axes[0].plot(un, gu["y"], "s--", color="tab:red", ms=4,
                 label=f"TensorDG AC (this work)")
    axes[0].set_xlabel("u / U_lid"); axes[0].set_ylabel("y")
    axes[0].set_title(f"u(x=0.5, y)   rel.L2 = {r['rel_l2_u']*100:.2f}%")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(gv["v"], gv["x"], "o-", color="tab:blue", ms=4,
                 label="Ghia 1982 (ref)")
    axes[1].plot(vn, gv["x"], "s--", color="tab:red", ms=4,
                 label=f"TensorDG AC (this work)")
    axes[1].set_xlabel("v / U_lid"); axes[1].set_ylabel("x")
    axes[1].set_title(f"v(x, y=0.5)   rel.L2 = {r['rel_l2_v']*100:.2f}%")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, out), dpi=140)
    plt.close(fig)
    print("wrote", out)


def fig3_convergence(out="fig3_convergence.png"):
    r20 = load("results.json")
    r40 = load("results_t40.json")
    gu, gv = r20["ghia_u"], r20["ghia_v"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(r20["u_profile_num"], gu["y"], "o-", color="tab:green",
                 ms=4, label="t=20")
    axes[0].plot(r40["u_profile_num"], gu["y"], "s--", color="tab:orange",
                 ms=4, label="t=40")
    axes[0].plot(gu["u"], gu["y"], "k:", lw=1.2, label="Ghia 1982")
    axes[0].set_xlabel("u / U_lid"); axes[0].set_ylabel("y")
    axes[0].set_title("u(x=0.5,y): steady-state check")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(r20["v_profile_num"], gv["x"], "o-", color="tab:green",
                 ms=4, label="t=20")
    axes[1].plot(r40["v_profile_num"], gv["x"], "s--", color="tab:orange",
                 ms=4, label="t=40")
    axes[1].plot(gv["v"], gv["x"], "k:", lw=1.2, label="Ghia 1982")
    axes[1].set_xlabel("v / U_lid"); axes[1].set_ylabel("x")
    axes[1].set_title("v(x,y=0.5): steady-state check")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, out), dpi=140)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "field"):
        fig1_field()
    if which in ("all", "profiles"):
        fig2_profiles()
    if which in ("all", "convergence"):
        fig3_convergence()
