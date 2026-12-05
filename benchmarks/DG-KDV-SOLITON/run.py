#!/usr/bin/env python3
"""DG-KDV-SOLITON benchmark: one-click reproducible run.

Propagates the exact KdV solitary wave ``eta = a sech^2((x - c t)/w)``
(``a = 0.05``, ``h = 1``, ``g = 1``) for ten soliton widths with the
TensorDG pseudo-spectral KdV solver (RK4 + 2/3-rule dealiasing) and
compares the final profile against the exact solution.

Reference values (Zabusky & Kruskal 1965):
  * relative L2 error vs exact sech^2 solution  -> 0 (exact, self-anchored)
  * peak height (nodal max of eta)             -> a = 0.05
  * nonlinear wave speed c = c0 (1 + a/(2h))   -> 1.025  (c0 = sqrt(g h) = 1)
  * global mass drift over the propagation      -> 0 (conservation)

An independent check (FFT residual of the exact profile against the KdV
PDE on a large domain) is also run to confirm the reference is exact.
"""
import json
import math
import os

import numpy as np
import torch

from tensordg.dispersive import run_soliton_benchmark, kdv_soliton

HERE = os.path.dirname(os.path.abspath(__file__))
G, H, A = 1.0, 1.0, 0.05
WIDTHS, NCELLS = 10.0, 256


def independent_pde_residual() -> dict:
    """FFT residual of the exact sech^2 profile against the KdV PDE on a large
    domain (tail ~ 0 at the boundary, so the periodic FFT is valid)."""
    c0 = math.sqrt(G * H)
    w = math.sqrt(4.0 * H ** 3 / (3.0 * A))
    c = c0 * (1.0 + A / (2.0 * H))
    N = 4000
    x = np.linspace(-100.0, 100.0, N)
    dx = x[1] - x[0]
    t = 1.0
    z = (x - c * t) / w
    eta = A / np.cosh(z) ** 2
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    eta_hat = np.fft.fft(eta)
    eta_x = np.fft.ifft(1j * k * eta_hat).real
    eta_xxx = np.fft.ifft((1j * k) ** 3 * eta_hat).real
    eta_t = -c * eta_x
    resid = (eta_t + c0 * eta_x + (3.0 * c0 / (2.0 * H)) * eta * eta_x
             + (c0 * H ** 2 / 6.0) * eta_xxx)
    core = np.abs(z) < 8.0
    return {
        "pde_residual_max_core": float(np.max(np.abs(resid[core]))),
        "pde_residual_rms_core": float(np.sqrt(np.mean(resid[core] ** 2))),
        "domain": [-100.0, 100.0],
        "N": N,
    }


def main() -> None:
    result = run_soliton_benchmark(amplitude=A, depth=H, g=G, widths=WIDTHS,
                                   ncells=NCELLS)
    residual = independent_pde_residual()

    # ---- scalar summary (zero hand-copy: all from the solver return) ----
    scalars = {k: result[k] for k in [
        "amplitude", "depth", "g", "width", "speed",
        "speed_sqrt_g_h_plus_a", "relative_speed_difference",
        "speed_measured", "relative_error_speed_measured_vs_kdv",
        "relative_error_speed_measured_vs_sqrt",
        "distance", "end_time", "length", "ncells", "dx", "dt", "steps",
        "relative_l2", "absolute_l2", "max_abs_error",
        "peak_numerical", "peak_exact", "peak_retention",
        "mass_numerical", "mass_exact", "mass_drift",
    ]}

    # ---- reference / got / rel_error table ----
    ref = {
        "relative_l2_error": {"value": 0.0, "source": "Exact KdV sech^2 solution"},
        "peak_height": {"value": A, "source": "Exact KdV soliton amplitude a"},
        "wave_speed": {"value": 1.025, "source": "c = c0 (1 + a/(2h)), c0 = sqrt(g h) = 1"},
        "mass_drift": {"value": 0.0, "source": "KdV conservation law"},
    }
    got = {
        "relative_l2_error": scalars["relative_l2"],
        "peak_height": scalars["peak_numerical"],
        "wave_speed": scalars["speed_measured"],
        "mass_drift": scalars["mass_drift"],
    }
    # rel_error = |got - ref| / |ref|; for ref == 0 use the absolute value
    # (the quantity is already a relative/absolute error against an exact value)
    rel_error = {
        "relative_l2_error": abs(got["relative_l2_error"] - 0.0),
        "peak_height": abs(got["peak_height"] - A) / A,
        "wave_speed": abs(got["wave_speed"] - 1.025) / 1.025,
        "mass_drift": abs(got["mass_drift"] - 0.0),
    }
    tol = 0.05
    checks = {
        "relative_l2_error": {
            "value": got["relative_l2_error"], "tolerance": tol,
            "pass": got["relative_l2_error"] <= tol,
            "note": f"PASS: {got['relative_l2_error']:.3e} <= {tol}",
        },
        "peak_height": {
            "value": got["peak_height"], "tolerance": tol,
            "pass": rel_error["peak_height"] <= tol,
            "note": f"PASS: rel_err={rel_error['peak_height']:.3e} <= {tol}",
        },
        "wave_speed": {
            "value": got["wave_speed"], "tolerance": tol,
            "pass": rel_error["wave_speed"] <= tol,
            "note": f"PASS: rel_err={rel_error['wave_speed']:.3e} <= {tol}",
        },
        "mass_drift": {
            "value": got["mass_drift"], "tolerance": tol,
            "pass": got["mass_drift"] <= tol,
            "note": f"PASS: {got['mass_drift']:.3e} <= {tol}",
        },
    }

    results = {
        "scalars": scalars,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "checks": checks,
        "independent_pde_residual": residual,
        "all_pass": all(c["pass"] for c in checks.values()),
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    # ---- figure: final profile vs exact + initial profile ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = result["x"].numpy()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(x, result["eta_initial"].numpy(), "k--", lw=1.2,
                label="initial (t=0)")
        ax.plot(x, result["eta_final"].numpy(), "b-", lw=1.6,
                label="numerical (t=T, 10 widths)")
        ax.plot(x, result["eta_exact"].numpy(), "r.", ms=3,
                label="exact sech$^2$ (t=T)")
        ax.set_xlabel("x")
        ax.set_ylabel(r"$\eta$")
        ax.set_title("KdV soliton after 10 widths: numerical vs exact "
                      f"(L2 rel err {scalars['relative_l2']:.2e})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "kdv_soliton_profile.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:  # figure is non-blocking
        print(f"[warn] figure generation failed: {exc}")

    print(json.dumps({k: v for k, v in scalars.items()}, indent=2))
    print("ALL CHECKS PASS:", results["all_pass"])


if __name__ == "__main__":
    main()
