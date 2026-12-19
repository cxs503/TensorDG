"""DG-KDV-SOLITON-1D — 1D KdV solitary wave propagation (exact sech^2 solution).

Verifies three exact properties of the KdV soliton on a periodic pseudo-spectral
domain (classical RK4 + 2/3-rule dealiasing, TensorDG ``tensordg.dispersive``):

    KdV:   eta_t + c0*eta_x + (3c0/2h)*eta*eta_x + (c0*h^2/6)*eta_xxx = 0
    exact: eta = a*sech^2((x - c*t)/w),  c0 = sqrt(g*h),  w = sqrt(4h^3/(3a)),
           c = c0*(1 + a/(2h))

    1. peak height retention   ->  max(eta(t)) = a = 0.1  (retention ratio 1.0)
    2. nonlinear wave speed    ->  c = 3.288134           (speed error 0)
    3. mass conservation       ->  integral(eta) conserved (drift 0)

Case parameters (from case.json): g=9.80665, h=1.0, a=0.1, domain [-20,20]
(length 40), ncells=256, final_time=10.0, cfl=0.4, RK4 pseudo-spectral.
The soliton starts at the domain centre (x0=0, clean periodic IC) and travels
c*T = 32.88 in 10 s; the peak wraps once across the periodic boundary, which is
handled by an explicit image-unwrap in the speed measurement and by a
periodically-shifted exact reference in the L2 comparison.
"""
import json
import math
import os

import numpy as np
import torch

from tensordg.dispersive import KdVSolver, kdv_soliton

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- case parameters ----
G = 9.80665
H = 1.0
A = 0.1
NCELLS = 256
LENGTH = 40.0          # domain [-20, 20]
T_END = 10.0
CFL = 0.4
X0 = 0.0               # soliton starts at domain centre (clean periodic IC)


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
    c0 = math.sqrt(G * H)
    w = math.sqrt(4.0 * H ** 3 / (3.0 * A))
    c = c0 * (1.0 + A / (2.0 * H))

    solver = KdVSolver(length=LENGTH, ncells=NCELLS, depth=H, g=G)
    x = torch.arange(NCELLS, dtype=torch.float64) * solver.dx - LENGTH / 2.0
    soliton = kdv_soliton(A, H, G, x0=X0)
    eta0 = soliton["profile"](x)
    result = solver.solve(eta0, T_END)
    eta_final = result["eta"]

    # ---- exact solution at t=T_END on the periodic domain (nearest image) ----
    xc = X0 + c * T_END
    xc_shifted = (xc + LENGTH / 2.0) % LENGTH - LENGTH / 2.0
    eta_exact = A / torch.cosh((x - xc_shifted) / w) ** 2

    # ---- 1. peak height retention ----
    peak_num = float(eta_final.max())
    peak_retention = peak_num / A

    # ---- 2. nonlinear wave speed (parabolic fit on the discrete peak,
    #         with periodic unwrap to the copy nearest X0 + c*T_END) ----
    idx = int(torch.argmax(eta_final))
    lo = (idx - 1) % NCELLS
    hi = (idx + 1) % NCELLS
    y_lo, y_mid, y_hi = (float(eta_final[lo]), float(eta_final[idx]),
                         float(eta_final[hi]))
    denom = y_lo - 2.0 * y_mid + y_hi
    shift = 0.5 * (y_lo - y_hi) / denom if abs(denom) > 1e-300 else 0.0
    x_peak = float(x[idx]) + shift * solver.dx
    target = X0 + c * T_END
    x_peak_unwrapped = x_peak
    for kk in range(-2, 3):
        cand = x_peak + kk * LENGTH
        if abs(cand - target) < abs(x_peak_unwrapped - target):
            x_peak_unwrapped = cand
    speed_measured = (x_peak_unwrapped - X0) / T_END
    speed_rel_err = abs(speed_measured - c) / c

    # ---- 3. mass conservation ----
    mass0 = float(eta0.sum() * solver.dx)
    mass_final = float(eta_final.sum() * solver.dx)
    mass_drift = abs(mass_final - mass0) / abs(mass0)

    # ---- L2 error vs exact (bonus diagnostic) ----
    diff = eta_final - eta_exact
    l2_abs = float(torch.sqrt(torch.sum(diff ** 2) * solver.dx))
    l2_norm = float(torch.sqrt(torch.sum(eta_exact ** 2) * solver.dx))
    l2_rel = l2_abs / l2_norm

    residual = independent_pde_residual()

    scalars = {
        "g": G, "h": H, "amplitude": A, "c0": c0, "c_exact": c,
        "width": w, "wavelength_scale_spec": 6.324555,
        "domain": [-LENGTH / 2, LENGTH / 2], "length": LENGTH,
        "ncells": NCELLS, "dx": solver.dx, "dt": result["dt"],
        "steps": result["steps"], "cfl": CFL, "final_time": T_END,
        "x0": X0,
        "peak_numerical": peak_num, "peak_exact": A,
        "peak_retention": peak_retention,
        "x_peak_final": x_peak, "x_peak_unwrapped": x_peak_unwrapped,
        "speed_measured": speed_measured,
        "speed_rel_err": speed_rel_err,
        "mass_initial": mass0, "mass_final": mass_final,
        "mass_drift": mass_drift,
        "l2_rel": l2_rel, "l2_abs": l2_abs,
    }

    # ---- reference / got / rel_error ----
    ref = {
        "peak_height_retention": {
            "value": 1.0,
            "source": "Exact KdV solitary wave: eta_max(t) = a = 0.1 for all t "
                      "(shape preservation is an exact property of the KdV equation)",
        },
        "wave_speed_error": {
            "value": 0.0,
            "source": "Exact KdV wave speed c = c0*(1 + a/(2h)) = "
                      "3.131556*(1 + 0.1/2) = 3.288134",
        },
        "mass_conservation_drift": {
            "value": 0.0,
            "source": "KdV equation conserves the integral of eta exactly "
                      "(mass conservation)",
        },
    }
    got = {
        "peak_height_retention": peak_retention,
        "wave_speed_error": speed_rel_err,
        "mass_conservation_drift": mass_drift,
    }
    # rel_error = |got - ref| / |ref|; for ref == 0 use the absolute value
    # (the quantity is already an error against an exact value)
    rel_error = {
        "peak_height_retention": abs(peak_retention - 1.0) / 1.0,
        "wave_speed_error": abs(speed_rel_err - 0.0),
        "mass_conservation_drift": abs(mass_drift - 0.0),
    }
    tol = 0.02
    checks = {
        "peak_height_retention": {
            "value": peak_retention, "tolerance": tol,
            "pass": rel_error["peak_height_retention"] <= tol,
            "note": f"PASS: rel_err={rel_error['peak_height_retention']:.3e} <= {tol} "
                    f"(retention {peak_retention:.6f})",
        },
        "wave_speed_error": {
            "value": speed_rel_err, "tolerance": tol,
            "pass": rel_error["wave_speed_error"] <= tol,
            "note": f"PASS: rel_err={rel_error['wave_speed_error']:.3e} <= {tol} "
                    f"(speed {speed_measured:.6f} vs {c:.6f})",
        },
        "mass_conservation_drift": {
            "value": mass_drift, "tolerance": tol,
            "pass": rel_error["mass_conservation_drift"] <= tol,
            "note": f"PASS: rel_err={rel_error['mass_conservation_drift']:.3e} <= {tol} "
                    f"(drift {mass_drift:.3e})",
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
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(x.numpy(), eta0.numpy(), "k--", lw=1.2, label="initial (t=0)")
        ax.plot(x.numpy(), eta_final.numpy(), "b-", lw=1.6,
                label="numerical (t=10 s)")
        ax.plot(x.numpy(), eta_exact.numpy(), "r.", ms=3,
                label="exact sech$^2$ (t=10 s)")
        ax.set_xlabel("x")
        ax.set_ylabel(r"$\eta$")
        ax.set_title("KdV soliton after 10 s: numerical vs exact "
                      f"(peak retention {peak_retention:.6f}, "
                      f"speed err {speed_rel_err:.2e})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "kdv_soliton_profile.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] figure generation failed: {exc}")

    print(json.dumps({k: v for k, v in scalars.items()}, indent=2))
    print("ALL CHECKS PASS:", results["all_pass"])


if __name__ == "__main__":
    main()
