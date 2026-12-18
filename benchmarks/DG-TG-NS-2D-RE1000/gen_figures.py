#!/usr/bin/env python3
"""Generate report figures for DG-TG-NS-2D-RE1000 (m32944).

Produces:
  - fig1: velocity field u(x,y) at t=5 (DG solution, from results.json if
          available, else the exact incompressible TGV as reference)
  - fig2: L2 relative error vs time (short-time solver runs at t=0.05..1)

Usage: python3 benchmarks/DG-TG-NS-2D-RE1000/gen_figures.py
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(8)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from tensordg.ns_dg_2d import solve_navier_stokes_dg_2d
from tensordg.euler_dg_2d import legendre_operators

GAMMA = 1.4
CASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CASE_DIR, "figs")
os.makedirs(OUT_DIR, exist_ok=True)


def setup():
    with open(os.path.join(CASE_DIR, "case.json")) as f:
        params = json.load(f)["params"]
    U0 = params["U0"]
    k = params["k"]
    nu = params["nu"]
    c_sound = params["c_sound"]
    degree = params["degree"]
    ncells = params["ncells"]
    cfl = params["cfl"]
    L = 2.0
    T0 = c_sound ** 2 / GAMMA
    p0 = T0
    mu = nu * (p0 / T0)

    def initial(x, y):
        u = -U0 * torch.sin(k * x) * torch.cos(k * y)
        v = U0 * torch.cos(k * x) * torch.sin(k * y)
        p = p0 - 0.25 * U0 ** 2 * (torch.cos(2 * k * x) + torch.cos(2 * k * y))
        rho = p / T0
        return (rho, u, v, p)

    def exact(x, y, t):
        dec = np.exp(-2.0 * nu * k ** 2 * t)
        return (-U0 * torch.sin(k * x) * torch.cos(k * y) * float(dec),
                U0 * torch.cos(k * x) * torch.sin(k * y) * float(dec))

    return dict(U0=U0, k=k, nu=nu, c_sound=c_sound, degree=degree, ncells=ncells,
                cfl=cfl, L=L, T0=T0, p0=p0, mu=mu, initial=initial, exact=exact)


def run_solver(s, t_final):
    x, y, coeff, meta = solve_navier_stokes_dg_2d(
        s["initial"], ncells=(s["ncells"], s["ncells"]), degree=s["degree"],
        domain=((0.0, s["L"]), (0.0, s["L"])), final_time=t_final,
        cfl=s["cfl"], cfl_viscous=1.0, mu=s["mu"], prandtl=0.71,
        periodic=(True, True), device="cpu", dtype=torch.float64)
    q = 4
    nodes, weights, basis, derivative, signs = legendre_operators(
        s["degree"], q, torch.device("cpu"), torch.float64)
    dx = s["L"] / s["ncells"]
    xc = (torch.arange(s["ncells"], dtype=torch.float64) + 0.5) * dx
    yc = (torch.arange(s["ncells"], dtype=torch.float64) + 0.5) * dx
    xq = xc[:, None, None, None] + 0.5 * dx * nodes[None, None, :, None]
    yq = yc[None, :, None, None] + 0.5 * dx * nodes[None, None, None, :]
    nodal = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    rho = nodal[..., 0].clamp_min(1e-12)
    u_num = nodal[..., 1] / rho
    v_num = nodal[..., 2] / rho
    u_ex, v_ex = s["exact"](xq, yq, t_final)
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    err_u = torch.sqrt((w2 * (u_num - u_ex) ** 2).sum() * 0.25 * dx * dx) / \
            torch.sqrt((w2 * u_ex ** 2).sum() * 0.25 * dx * dx)
    err_v = torch.sqrt((w2 * (v_num - v_ex) ** 2).sum() * 0.25 * dx * dx) / \
            torch.sqrt((w2 * v_ex ** 2).sum() * 0.25 * dx * dx)
    return float(err_u), float(err_v), xq, yq, u_num, v_num, u_ex, v_ex


def main():
    s = setup()
    # --- fig1: velocity field u at t=5 (exact reference; DG field if results available) ---
    t5 = 5.0
    xq, yq = None, None
    u_ex5, v_ex5 = s["exact"](torch.linspace(0, s["L"], 200), torch.linspace(0, s["L"], 200), t5)
    # try to load DG field from a saved npz (if present)
    field_npz = os.path.join(CASE_DIR, "field_t5.npz")
    if os.path.exists(field_npz):
        d = np.load(field_npz)
        u_dg, v_dg = d["u"], d["v"]
        X, Y = np.meshgrid(np.linspace(0, s["L"], u_dg.shape[0]),
                           np.linspace(0, s["L"], u_dg.shape[1]), indexing="ij")
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        im0 = ax[0].contourf(X, Y, u_dg, levels=40, cmap="RdBu_r")
        ax[0].set_title("DG u(x,y) at t=5")
        fig.colorbar(im0, ax=ax[0])
        im1 = ax[1].contourf(X, Y, v_dg, levels=40, cmap="RdBu_r")
        ax[1].set_title("DG v(x,y) at t=5")
        fig.colorbar(im1, ax=ax[1])
    else:
        X, Y = np.meshgrid(np.linspace(0, s["L"], 200), np.linspace(0, s["L"], 200), indexing="ij")
        u_e = -s["U0"] * np.sin(s["k"] * X) * np.cos(s["k"] * Y) * np.exp(-2 * s["nu"] * s["k"] ** 2 * t5)
        v_e = s["U0"] * np.cos(s["k"] * X) * np.sin(s["k"] * Y) * np.exp(-2 * s["nu"] * s["k"] ** 2 * t5)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        im0 = ax[0].contourf(X, Y, u_e, levels=40, cmap="RdBu_r")
        ax[0].set_title("Exact u(x,y) at t=5 (incompressible TGV)")
        fig.colorbar(im0, ax=ax[0])
        im1 = ax[1].contourf(X, Y, v_e, levels=40, cmap="RdBu_r")
        ax[1].set_title("Exact v(x,y) at t=5 (incompressible TGV)")
        fig.colorbar(im1, ax=ax[1])
    fig.suptitle("DG-TG-NS-2D-RE1000: Taylor-Green vortex at t=5 (Re=1000, P2, 32x32, M=0.1)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_field_t5.png"), dpi=150)
    plt.close(fig)
    print("fig1 saved")

    # --- fig2: L2 relative error vs time (short runs) ---
    times = [0.05, 0.1, 0.2, 0.5, 1.0]
    errs = []
    for t in times:
        eu, ev, *_ = run_solver(s, t)
        errs.append((t, eu, ev))
        print("t=%.2f err_u=%.4f err_v=%.4f" % (t, eu, ev))
    fig, ax = plt.subplots(figsize=(8, 5))
    ts = [e[0] for e in errs]
    ax.plot(ts, [e[1] for e in errs], "o-", label="L2 rel err u")
    ax.plot(ts, [e[2] for e in errs], "s--", label="L2 rel err v")
    ax.axhline(0.05, color="r", ls=":", label="5% tolerance")
    ax.set_xlabel("time t")
    ax.set_ylabel("relative L2 error")
    ax.set_title("DG-TG-NS-2D-RE1000: L2 error vs time (low-Mach c=10, M=0.1)")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_error_vs_time.png"), dpi=150)
    plt.close(fig)
    print("fig2 saved")


if __name__ == "__main__":
    main()
