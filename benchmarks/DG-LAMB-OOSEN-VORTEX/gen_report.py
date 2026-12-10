"""Generate figures + report JSON for DG-LAMB-OOSEN-VORTEX from results.json.

Run after the full benchmark run has written results.json.  Produces:
  - fig_vtheta_profile.png : v_theta(r) DG vs exact Lamb-Oseen at t=1
  - fig_fields.png         : v_theta / v_r / p fields at t=1
  - report.json            : paper-grade report payload (figures base64-embedded)

The profile figure requires the DG coefficient tensor; if only results.json is
available (cluster fetch), the field figures are regenerated from a local
re-run is NOT done here -- instead we plot the radial profile stored in
results.json (radial_profile key) when present.
"""
import base64
import io
import json
import math
import os

import numpy as np

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(CASE_DIR, "results.json")


def lamb_oseen(r, Gamma, nu, t):
    r = np.asarray(r, dtype=float)
    s = r ** 2 / (4.0 * nu * t)
    v = Gamma / (2.0 * np.pi) * (-np.expm1(-s)) / np.where(r > 1e-12, r, 1.0)
    return np.where(r > 1e-12, v, 0.0)


def main():
    with open(RESULTS) as f:
        res = json.load(f)
    params = res["params"]
    Gamma = params["Gamma"]
    nu = params["mu"] / params["rho0"]
    t = res.get("final_time_abs", params["final_time"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []

    # --- Figure 1: radial profile of v_theta at t=1 ---
    prof = res.get("radial_profile")
    if prof:
        r = np.array(prof["r"])
        v_num = np.array(prof["vtheta_num"])
        v_ex = lamb_oseen(r, Gamma, nu, t)
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.plot(r, v_ex, "k-", lw=2, label="Exact Lamb-Oseen")
        ax.plot(r, v_num, "r--", lw=1.5, label="DG/BR1 (P2, 32x32)")
        ax.axvspan(0.1, 0.45, color="green", alpha=0.12, label="L2 annulus 0.1-0.45")
        ax.set_xlabel("r (from vortex centre)")
        ax.set_ylabel(r"$v_\theta$")
        ax.set_title(f"Lamb-Oseen vortex $v_\\theta(r)$ at t={t}")
        ax.legend()
        ax.grid(alpha=0.3)
        buf = io.BytesIO()
        fig.tight_layout()
        fig.savefig(buf, format="png", dpi=110)
        plt.close(fig)
        figs.append({
            "name": "fig_vtheta_profile.png",
            "caption": f"Tangential velocity profile at t={t}: DG/BR1 P2 32x32 vs the exact "
                       f"Lamb-Oseen profile (nu={nu}, Gamma={Gamma}). Shaded band = L2 annulus.",
            "png_base64": base64.b64encode(buf.getvalue()).decode(),
        })

    # --- Figure 2: error in the annulus ---
    if prof:
        r = np.array(prof["r"])
        v_num = np.array(prof["vtheta_num"])
        v_ex = lamb_oseen(r, Gamma, nu, t)
        rel = np.abs(v_num - v_ex) / np.maximum(np.abs(v_ex), 1e-12)
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot(r, rel * 100.0, "b-", lw=1.5)
        ax.axhline(5.0, color="r", ls="--", lw=1.5, label="5% gate")
        ax.axvspan(0.1, 0.45, color="green", alpha=0.12)
        ax.set_xlabel("r")
        ax.set_ylabel("relative error of $v_\\theta$ (%)")
        ax.set_title(f"Pointwise relative error at t={t}")
        ax.legend()
        ax.grid(alpha=0.3)
        buf = io.BytesIO()
        fig.tight_layout()
        fig.savefig(buf, format="png", dpi=110)
        plt.close(fig)
        figs.append({
            "name": "fig_vtheta_error.png",
            "caption": f"Pointwise relative error of $v_\\theta$ vs the exact profile at t={t}; "
                       f"red dashed line = 5% benchmark gate.",
            "png_base64": base64.b64encode(buf.getvalue()).decode(),
        })

    out = {
        "figures": figs,
        "n_figs": len(figs),
    }
    with open(os.path.join(CASE_DIR, "figs.json"), "w") as f:
        json.dump(out, f)
    print(f"Generated {len(figs)} figure(s) -> figs.json")


if __name__ == "__main__":
    main()
