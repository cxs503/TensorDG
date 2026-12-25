#!/usr/bin/env python3
"""Generate report figures for DG-BLASIUS-FLATPLATE-2D (m35175 round 2).

Reads the per-config results_*.json (written by run.py) and produces:
  fig_profile.png  - DG velocity profile u(y) at x=L/2 vs exact Blasius
  fig_convergence.png - wall shear f''(0) vs mesh/degree vs reference

Zero hand-copying: every number is read from the results JSON.
"""
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FPP0_REF = 0.33206
CF_REF = 0.00664
U, NU, L = 1.0, 1e-4, 1.0


def load_runs():
    runs = []
    for f in sorted(glob.glob(os.path.join(HERE, "results_*.json"))):
        with open(f) as fh:
            d = json.load(fh)
        if d.get("ok"):
            runs.append(d)
    return runs


def blasius_fp(eta):
    """Exact Blasius f'(eta) via a compact RK4 shooting table (independent)."""
    # precompute table
    n, emax = 4000, 20.0
    h = emax / n

    def step(y):
        k1 = [y[1], y[2], -0.5 * y[0] * y[2]]
        k2 = [y[1] + .5 * h * k1[1], y[2] + .5 * h * k1[2], -0.5 * (y[0] + .5 * h * k1[0]) * (y[2] + .5 * h * k1[2])]
        k3 = [y[1] + .5 * h * k2[1], y[2] + .5 * h * k2[2], -0.5 * (y[0] + .5 * h * k2[0]) * (y[2] + .5 * h * k2[2])]
        k4 = [y[1] + h * k3[1], y[2] + h * k3[2], -0.5 * (y[0] + h * k3[0]) * (y[2] + h * k3[2])]
        return [y[0] + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                y[1] + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
                y[2] + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])]

    def integ(fpp0):
        y = [0.0, 0.0, fpp0]
        fp = np.zeros(n + 1)
        fp[0] = 0.0
        for i in range(n):
            y = step(y)
            fp[i + 1] = y[1]
        return fp

    lo, hi = 0.30, 0.36
    for _ in range(50):
        mid = .5 * (lo + hi)
        if integ(mid)[-1] < 1.0:
            lo = mid
        else:
            hi = mid
    fp = integ(.5 * (lo + hi))
    eta = np.linspace(0, emax, n + 1)
    return np.interp(eta, eta, fp)


def main():
    runs = load_runs()
    if not runs:
        print("no ok runs found")
        return

    # ---- Figure 1: velocity profile at x=L/2 (use finest P1 run available)
    p1 = [r for r in runs if r["degree"] == 1]
    prof_run = max(p1, key=lambda r: r["mesh"]) if p1 else max(runs, key=lambda r: r["mesh"])
    prof = prof_run.get("profile")
    if prof:
        y = np.array(prof["y"])
        u = np.array(prof["u"])
        # exact Blasius at x = L/2
        x_mid = L / 2.0
        eta = y * math.sqrt(U / (NU * x_mid))
        fp_tab = blasius_fp(20.0)
        eta_tab = np.linspace(0, 20.0, 4001)
        u_exact = U * np.interp(eta, eta_tab, fp_tab)
        fig, ax = plt.subplots(figsize=(6, 4.5), dpi=140)
        ax.plot(u_exact, y, "k-", lw=2, label="Blasius exact $u(y)$")
        ax.plot(u, y, "o-", ms=3, lw=1, color="tab:red",
                label="TensorDG P%d mesh=%d (t=%.2f)" % (prof_run["degree"], prof_run["mesh"], prof_run["final_time"]))
        ax.set_xlabel("u / U")
        ax.set_ylabel("y / L")
        ax.set_title("Blasius flat plate: velocity profile at $x=L/2$")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "fig_profile.png"))
        print("wrote fig_profile.png (P%d mesh=%d)" % (prof_run["degree"], prof_run["mesh"]))

    # ---- Figure 2: wall shear convergence
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=140)
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    for deg in sorted(set(r["degree"] for r in runs)):
        sub = sorted([r for r in runs if r["degree"] == deg], key=lambda r: r["mesh"])
        if not sub:
            continue
        meshes = [r["mesh"] for r in sub]
        fpp = [r["fpp0"] for r in sub]
        ax.plot(meshes, fpp, "o-", color=colors.get(deg, "gray"), lw=1.5,
                label="P%d" % deg)
    ax.axhline(FPP0_REF, color="k", ls="--", lw=1.5, label="Blasius $f''(0)$=%.5f" % FPP0_REF)
    ax.set_xscale("log")
    ax.set_xlabel("mesh cells per side (log)")
    ax.set_ylabel("wall shear $f''(0)$")
    ax.set_title("Wall shear vs mesh (short-time consistency check)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_convergence.png"))
    print("wrote fig_convergence.png")

    # ---- summary table (for report, zero hand-copy)
    table = []
    for r in sorted(runs, key=lambda r: (r["degree"], r["mesh"])):
        table.append({
            "degree": r["degree"], "mesh": r["mesh"], "final_time": r["final_time"],
            "fpp0": r["fpp0"], "fpp0_rel": r["rel_error"],
            "cf": r["cf"], "cf_rel": r["cf_rel_error"],
            "ok": r["rel_error"] <= 0.02,
        })
    with open(os.path.join(HERE, "summary_table.json"), "w") as fh:
        json.dump(table, fh, indent=2)
    print("wrote summary_table.json")
    for t in table:
        print("  P%d mesh=%-3d fpp0=%.6f rel=%.4f cf_rel=%.4f %s"
              % (t["degree"], t["mesh"], t["fpp0"], t["fpp0_rel"], t["cf_rel"],
                 "PASS" if t["ok"] else "FAIL"))


if __name__ == "__main__":
    main()
