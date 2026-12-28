#!/usr/bin/env python3
"""Generate report figures for DG-HEAT-1D-SIN-EOC from results.json (+ profiles.json).

Run from repo root:
    PYTHONPATH=. python3 benchmarks/DG-HEAT-1D-SIN-EOC/make_figures.py
Outputs: fig1_solution.png, fig2_eoc.png in this directory.
"""
from __future__ import annotations

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    res = json.load(open(os.path.join(HERE, "results.json")))
    T = res["params"]["T"]
    u_max_ref = res["ref"]["u_max"]

    # ---------------- fig 1: solution profile at T ----------------
    prof = {k: v["profile"] for k, v in res["runs"].items() if "profile" in v}
    x = np.linspace(0.0, 1.0, 2001)
    u_exact = np.sin(np.pi * x) * np.exp(-np.pi**2 * T)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=100)
    ax.plot(x, np.sin(np.pi * x), "k:", lw=1.2, label="initial $u(x,0)=\\sin(\\pi x)$")
    ax.plot(x, u_exact, "k-", lw=1.6, label=f"exact $u(x,{T})$")
    if "P3_n128" in prof:
        p = prof["P3_n128"]
        ax.plot(p["x"], p["u"], "o", ms=2.2, mfc="none", color="tab:blue",
                label="DG P3, n=128 (RK3)")
    if "P1_n16" in prof:
        p = prof["P1_n16"]
        ax.plot(p["x"], p["u"], "s", ms=3.0, mfc="none", color="tab:red",
                label="DG P1, n=16 (RK3)")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.set_title(f"1D heat equation sine-mode decay at T={T}\n"
                 f"DG+SIPG, $u_{{max}}$ exact = {u_max_ref:.4f}")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1_solution.png"))
    plt.close(fig)

    # ---------------- fig 2: L2 error vs n with design-order slopes ----------------
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=100)
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    for P in sorted({r["P"] for r in res["runs"].values()}):
        ns = sorted({r["ncells"] for r in res["runs"].values() if r["P"] == P})
        errs = [res["runs"][f"P{P}_n{n}"]["abs_l2"] for n in ns]
        ax.loglog(ns, errs, "o-", color=colors[P], lw=1.6, ms=5,
                 label=f"DG P{P} (measured)")
        # design-order reference line through the finest point, slope P+1
        n0, e0 = ns[-1], errs[-1]
        nref = np.array([ns[0], ns[-1]], dtype=float)
        eref = e0 * (nref / n0) ** (-(P + 1))
        ax.loglog(nref, eref, "--", color=colors[P], lw=1.0, alpha=0.6,
                 label=f"design order {P + 1}")
    ax.set_xlabel("number of cells n")
    ax.set_ylabel("L2 error of u at T (absolute)")
    ax.set_title("Spatial convergence: DG+SIPG, RK3, T=0.1")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig2_eoc.png"))
    plt.close(fig)
    print("figures written to", HERE)


if __name__ == "__main__":
    main()
