#!/usr/bin/env python3
"""hard_dsv4 runner for DG-WAVE-2D-EXACT (m33604, DeepSeek-V4-Flash).

Reproduces the committed benchmark's physical problem -- the 2-D wave
equation ``u_tt = c^2 (u_xx+u_yy)`` on ``[0,1]^2`` with ``u=0`` on the
boundary and ``u(0)=sin(pi x) sin(pi y)`` -- via the ``hard_dsv4`` fix
module, which (a) makes ``import tensordg`` resolve to the *committed*
repo (the committed runner was importing a stale pip-installed copy) and
(b) drives the *verified-correct* periodic acoustic solver on the
equivalent ``[0,2]^2`` periodic domain (odd extension / method of images).

Two check points are reported:

* ``t = 1/sqrt(2)`` (first minimum -- the committed ``case.json`` check
  point): the exact pressure is ``-sin(pi x) sin(pi y)`` (non-zero), so the
  **relative** L2 error is well-defined and is the primary criterion.
* ``t = 1/(2 sqrt(2))`` (first zero -- the task-stated check point): the
  exact pressure is identically zero, so the relative L2 error is
  ill-defined; the **absolute** L2 error (normalised by the initial L2
  norm) is the meaningful measure.  The solver is run to *exactly* this
  time (``final_time = t_zero``) so the measurement is not polluted by
  snapshot-timing offsets.

Resolution ladder: 16/32 cells, P2.  Key numbers are written to
``results.json`` (zero hand-copying).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, ROOT)

# ---- apply the hard_dsv4 fix (repo-root path + periodic-on-[0,2]^2) -------
from fix_wave import run_dirichlet_wave_via_periodic

from tensordg.acoustics import acoustic_sine_wave_exact

# --------------------------------------------------------------------------- #
# case parameters (single source of truth: the committed case.json)
# --------------------------------------------------------------------------- #
with open(os.path.join(HERE, "..", "case.json")) as fh:
    CASE = json.load(fh)
P = CASE["params"]
C = float(P["c"])
DEGREE = int(P["degree"])
FINAL_T = float(P["final_time"])
T_MIN = 1.0 / math.sqrt(2.0)          # first minimum (committed check point)
T_ZERO = 1.0 / (2.0 * math.sqrt(2.0))  # first zero (task-stated check point)


def _rel_l2_pressure(res, medium, t):
    """Relative L2 error of the pressure field vs the exact standing wave."""
    x, y = res.quadrature_grid()
    exact = acoustic_sine_wave_exact(x, y, t, medium=medium)
    return res.relative_l2_error(exact, component=0, coeff=res.snapshots[t])


def _abs_l2_pressure(res, medium, t):
    """Absolute L2 error of the pressure field (well-defined even where the
    exact field is identically zero)."""
    x, y = res.quadrature_grid()
    exact = acoustic_sine_wave_exact(x, y, t, medium=medium)
    p_num = res.snapshots[t][..., 0]
    p_ex = exact[..., 0]
    phi = res.ops["phi"]
    nodes, weights = res.ops["nodes"], res.ops["weights"]
    nx = res.nx
    hx = hy = 2.0 / nx
    p_num_q = torch.einsum("ijkl,ak,bl->ijab", p_num, phi, phi)
    p_ex_q = torch.einsum("ijkl,ak,bl->ijab", p_ex, phi, phi)
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    scale = 0.25 * hx * hy
    return float(torch.sqrt(scale * torch.sum(w2 * (p_num_q - p_ex_q) ** 2)).item())


def _initial_l2_norm(res):
    """L2 norm of the initial pressure ``sin(pi x) sin(pi y)`` on [0,2]^2."""
    x, y = res.quadrature_grid()
    phi = res.ops["phi"]
    nodes, weights = res.ops["nodes"], res.ops["weights"]
    nx = res.nx
    hx = hy = 2.0 / nx
    xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    ic = torch.sin(np.pi * xq) * torch.sin(np.pi * yq)
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    scale = 0.25 * hx * hy
    return float(torch.sqrt(scale * torch.sum(w2 * ic ** 2)).item())


def main() -> int:
    rows = []
    for nx in (16, 32):
        # run to the full time with a snapshot at the first minimum
        res, medium = run_dirichlet_wave_via_periodic(
            nx=nx, degree=DEGREE, final_time=FINAL_T, c=C, cfl=0.2,
            snapshot_times=[T_MIN],
        )
        # run to *exactly* the first zero (final_time = T_ZERO)
        res0, _ = run_dirichlet_wave_via_periodic(
            nx=nx, degree=DEGREE, final_time=T_ZERO, c=C, cfl=0.2,
            snapshot_times=[T_ZERO],
        )
        rows.append({
            "nx": nx, "degree": DEGREE, "c": C,
            "n_steps": res.n_steps, "dt": res.dt,
            "rel_l2_at_first_min": _rel_l2_pressure(res, medium, T_MIN),
            "abs_l2_at_first_zero": _abs_l2_pressure(res0, medium, T_ZERO),
            "initial_l2_norm": _initial_l2_norm(res),
            "norm_abs_l2_at_first_zero": (
                _abs_l2_pressure(res0, medium, T_ZERO) / _initial_l2_norm(res)
            ),
            "rel_l2_at_first_zero_note": (
                "ill-defined (exact field is identically zero); "
                "norm_abs_l2_at_first_zero is the meaningful measure"
            ),
        })
    results = {"case": CASE["code"], "rows": rows}
    out = os.path.join(HERE, "results.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print("== resolution ladder (P2, periodic-on-[0,2]^2) ==")
    for r in rows:
        print(f"  nx={r['nx']:3d}  rel L2 @ t=1/sqrt(2) = {r['rel_l2_at_first_min']:.6e}  "
              f"norm abs L2 @ t=1/(2 sqrt(2)) = {r['norm_abs_l2_at_first_zero']*100:.4f}%  "
              f"steps={r['n_steps']}")
    print(f"results -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
