#!/usr/bin/env python3
"""Independent R1 audit for BENCH-DG-KDV-SOLITON (m30362).

Deliberately does NOT reuse the solver's own error bookkeeping:
  * re-runs the TensorDG pseudo-spectral KdV solver (the code under test)
    with the exact configuration of the previous mission (g=1, h=1, a=0.05,
    widths=10, ncells=256, RK4 + 2/3 dealiasing);
  * recomputes every reported quantity (relative L2, peak, measured speed,
    mass drift) with independent code (numpy, trapezoidal + Riemann sums);
  * verifies the reference values symbolically (sympy): the sech^2 profile
    satisfies the KdV PDE iff c = c0(1+a/(2h)) and w = sqrt(4h^3/(3a));
  * verifies the exact mass integral 2*a*w numerically;
  * recomputes the FFT PDE residual of the exact profile independently.

Writes audit_independent.json next to this file.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G, H, A = 1.0, 1.0, 0.05
WIDTHS, NCELLS = 10.0, 256
TOL = 0.05

out = {}

# --------------------------------------------------------------------------- #
# 1. reference values: symbolic verification of the sech^2 ansatz
# --------------------------------------------------------------------------- #
try:
    import sympy as sp

    xi, a_s, c_s, c0_s, h_s, w_s = sp.symbols(
        "xi a c c0 h w", positive=True)
    eta = a_s / sp.cosh(xi) ** 2
    # PDE in the travelling frame (multiply by w):
    #   (c0 - c) dxi + (3 c0 / 2h) eta dxi + (c0 h^2 / 6 w^2) d3xi = 0
    d1 = sp.diff(eta, xi)
    d3 = sp.diff(eta, xi, 3)
    resid = (c0_s - c_s) * d1 + (3 * c0_s / (2 * h_s)) * eta * d1 \
        + (c0_s * h_s ** 2 / (6 * w_s ** 2)) * d3
    resid = sp.simplify(sp.expand(resid))
    # collect coefficients in tanh(xi); must vanish identically
    t = sp.tanh(xi)
    # genuine check: substitute the CLAIMED c and w into the residual and
    # require it to vanish identically in xi
    resid_sub = sp.simplify(resid.subs({c_s: c0_s * (1 + a_s / (2 * h_s)),
                                         w_s: sp.sqrt(4 * h_s ** 3 / (3 * a_s))}))
    identically_zero = bool(sp.simplify(resid_sub) == 0)
    # and the claimed values at the benchmark parameters
    c_ref = float((c0_s * (1 + a_s / (2 * h_s))).subs({c0_s: G, a_s: A, h_s: H}))
    w_ref = float(sp.sqrt(4 * h_s ** 3 / (3 * a_s)).subs({a_s: A, h_s: H}))
    symbolic_ok = (
        identically_zero
        and abs(c_ref - 1.025) < 1e-12
        and abs(w_ref - math.sqrt(4 * H ** 3 / (3 * A))) < 1e-12
    )
    out["ref_symbolic"] = {
        "method": "sympy: sech^2 ansatz with claimed c=c0(1+a/2h), "
                  "w=sqrt(4h^3/3a) substituted into KdV PDE residual; "
                  "residual must vanish identically in xi",
        "c_ref": c_ref,
        "w_ref": w_ref,
        "peak_ref": A,
        "mass_ref": 2 * A * w_ref,
        "symbolic_ok": identically_zero,
    }
except Exception as exc:  # pragma: no cover
    c_ref, w_ref = 1.025, math.sqrt(4 * H ** 3 / (3 * A))
    out["ref_symbolic"] = {
        "method": "sympy unavailable, analytic hand derivation",
        "c_ref": c_ref, "w_ref": w_ref, "peak_ref": A,
        "mass_ref": 2 * A * w_ref,
        "symbolic_ok": False, "error": str(exc),
    }

# --------------------------------------------------------------------------- #
# 2. independent FFT PDE residual of the exact profile (my own code)
# --------------------------------------------------------------------------- #
L, N = 200.0, 8000
x = np.linspace(-L / 2, L / 2, N, endpoint=False)
dx = x[1] - x[0]
t = 1.0
z = (x - c_ref * t) / w_ref
eta = A / np.cosh(z) ** 2
k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
eh = np.fft.fft(eta)
ex = np.fft.ifft(1j * k * eh).real
exxx = np.fft.ifft((1j * k) ** 3 * eh).real
resid = (-c_ref * ex + math.sqrt(G * H) * ex
         + (3 * math.sqrt(G * H) / (2 * H)) * eta * ex
         + (math.sqrt(G * H) * H ** 2 / 6) * exxx)
core = np.abs(z) < 8.0
out["pde_residual"] = {
    "max_core": float(np.max(np.abs(resid[core]))),
    "rms_core": float(np.sqrt(np.mean(resid[core] ** 2))),
    "domain": [-L / 2, L / 2], "N": N,
}

# --------------------------------------------------------------------------- #
# 3. re-run the solver under test, recompute every quantity independently
# --------------------------------------------------------------------------- #
import torch  # noqa: E402

from tensordg.dispersive import KdVSolver, kdv_soliton  # noqa: E402

sol = kdv_soliton(A, H, G)
width = sol["width"]
distance = WIDTHS * width
t_end = distance / sol["speed"]
length = max(2.5 * distance, 12.0 * width)
solver = KdVSolver(length=length, ncells=NCELLS, depth=H, g=G,
                   dtype=torch.float64)
xg = torch.arange(NCELLS, dtype=torch.float64) * solver.dx
x0 = 0.5 * (length - distance)
eta0 = kdv_soliton(A, H, G, x0=x0)["profile"](xg)
res = solver.solve(eta0, t_end)
eta_num = res["eta"].numpy()
eta_ex = kdv_soliton(A, H, G, x0=x0)["profile"](xg, t_end).numpy()
xg = xg.numpy()

# relative L2: trapezoidal (independent of the solver's Riemann sum)
diff = eta_num - eta_ex
l2_abs_trap = float(np.sqrt(np.trapezoid(diff ** 2, xg)))
l2_ref_trap = float(np.sqrt(np.trapezoid(eta_ex ** 2, xg)))
rel_l2_trap = l2_abs_trap / l2_ref_trap
rel_l2_riemann = float(np.sqrt(np.sum(diff ** 2) * solver.dx)
                       / np.sqrt(np.sum(eta_ex ** 2) * solver.dx))

# peak
peak_num = float(eta_num.max())
peak_ex = float(eta_ex.max())

# measured speed: parabolic peak fit (my own implementation)
i = int(np.argmax(eta_num))
y0, y1, y2 = eta_num[i - 1], eta_num[i], eta_num[i + 1]
shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
x_peak = xg[i] + shift * solver.dx
speed_meas = (x_peak - x0) / t_end

# mass drift (trapezoidal)
m_num = float(np.trapezoid(eta_num, xg))
m_ex = float(np.trapezoid(eta_ex, xg))
mass_drift = abs(m_num - m_ex) / abs(m_ex)

got = {
    "relative_l2_error": rel_l2_trap,
    "peak_height": peak_num,
    "wave_speed": speed_meas,
    "mass_drift": mass_drift,
}
ref = {
    "relative_l2_error": 0.0,
    "peak_height": A,
    "wave_speed": c_ref,
    "mass_drift": 0.0,
}
rel_error = {
    "relative_l2_error": abs(got["relative_l2_error"]),
    "peak_height": abs(got["peak_height"] - A) / A,
    "wave_speed": abs(got["wave_speed"] - c_ref) / c_ref,
    "mass_drift": abs(got["mass_drift"]),
}
checks = {
    q: {"got": got[q], "ref": ref[q], "rel_error": rel_error[q],
        "tolerance": TOL,
        "pass": bool(rel_error[q] <= TOL)}
    for q in got
}
out["rerun_got"] = got
out["rel_error"] = rel_error
out["checks"] = checks
out["cross_checks"] = {
    "rel_l2_trapz_vs_riemann": rel_l2_riemann,
    "mass_trapz": m_num,
    "mass_exact_analytic_2aw": 2 * A * w_ref,
    "mass_exact_trapz": m_ex,
    "peak_exact": peak_ex,
    "steps": res["steps"], "dt": res["dt"],
    "length": length, "dx": solver.dx,
}
out["all_pass"] = all(c["pass"] for c in checks.values())
out["ref_symbolic_ok"] = out["ref_symbolic"]["symbolic_ok"]

with open(os.path.join(HERE, "audit_independent.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
