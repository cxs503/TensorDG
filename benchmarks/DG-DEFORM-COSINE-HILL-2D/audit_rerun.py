#!/usr/bin/env python3
"""Independent re-verification for mission m32237 (audit of m32225).

Does NOT reuse run.py. Calls the solver directly and recomputes:
  - max |u(T) - u(0)|
  - relative L2 error of u(T) vs u(0)  (weighted quadrature, independent code)
  - global mass drift (relative)
  - analytic check: int_0^T cos(pi t / T) dt == 0  (reversibility)
Writes audit_rerun.json (machine-readable, zero hand-copy).
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
import tensordg.advection_diffusion as m  # noqa: E402


def main() -> None:
    # --- independent analytic check of the reversibility claim -------------
    # int_0^T cos(pi t / T) dt = T/pi * [sin(pi t/T)]_0^T = 0 exactly.
    # Verify numerically with a fine trapezoid rule (independent of the solver).
    T = 1.0
    tt = np.linspace(0.0, T, 200001)
    integral = float(np.trapezoid(np.cos(np.pi * tt / T), tt))

    # --- run the solver directly (same config as case.json / suggested cmd)
    state, metrics = m.run_deformational_flow(
        ncells=48, degree=2, period=1.0, cfl=0.5, return_state=True
    )
    meta = state["metadata"]
    ops = meta["ops"]

    # --- recompute errors from raw state, independently of _finish_metrics -
    field = m.cosine_bell(center=(0.5, 0.75), radius=0.15)
    xc = (torch.arange(meta["nx"], dtype=torch.float64) + 0.5) * meta["hx"]
    yc = (torch.arange(meta["ny"], dtype=torch.float64) + 0.5) * meta["hy"]
    xq, yq = m._quad_points(xc, yc, meta["hx"], meta["hy"], ops)

    uT = m.cell_quadrature(state["coeff"], ops)
    u0 = field(xq, yq)
    u0 = torch.broadcast_to(u0, uT.shape)

    diff = (uT - u0).abs()
    max_abs = float(diff.max().item())

    w2 = ops.weights[None, None, :, None] * ops.weights[None, None, None, :]
    scale = 0.25 * meta["hx"] * meta["hy"]
    l2_err = float(torch.sqrt(scale * torch.sum(w2 * diff ** 2)).item())
    l2_ref = float(torch.sqrt(scale * torch.sum(w2 * u0 ** 2)).item())
    rel_l2 = l2_err / l2_ref

    mass_T = float(scale * torch.sum(w2 * uT).item())  # quadrature mass of u(T)
    # exact initial mass via quadrature of u0:
    mass_0 = float(scale * torch.sum(w2 * u0).item())
    mass_drift = abs(mass_T - mass_0) / abs(mass_0)

    out = {
        "mission_id": 32237,
        "config": {"ncells": 48, "degree": 2, "period": 1.0, "cfl": 0.5,
                   "bell_center": [0.5, 0.75], "bell_radius": 0.15,
                   "boundary": "extrapolate"},
        "analytic_reversibility_integral": integral,
        "got": {
            "u(T)-u(0) max abs diff": max_abs,
            "relative L2 error u(T) vs u(0)": rel_l2,
            "global mass drift (relative)": mass_drift,
        },
        "solver_metrics_crosscheck": {
            "relative_l2": metrics.get("relative_l2"),
            "max_abs_error": metrics.get("max_abs_error"),
            "mass_drift": metrics.get("mass_drift"),
        },
        "solver_steps": meta["steps"],
        "solver_dt": meta["dt"],
    }
    with open("benchmarks/DG-DEFORM-COSINE-HILL-2D/audit_rerun.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
