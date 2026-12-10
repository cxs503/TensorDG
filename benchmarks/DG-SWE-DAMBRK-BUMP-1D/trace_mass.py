#!/usr/bin/env python3
"""Mass bookkeeping trace: DG-conserved mass vs time, plus boundary fluxes.

Runs the same case at a sequence of final times and reports
  * M0   = sum_i c0^h_i * dx  (the DG conserved quantity) at each stop time
  * dM   = M(t) - M(0)
  * the exact initial-condition mass (L2 cell averages of the step)
so that the IC representation error and the boundary-flux leakage separate.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from tensordg.swe_1d import solve_swe_1d, reconstruct_fields, _operators

DIAPHRAGM = 0.45
LEFT_DEPTH = 1.0
RIGHT_DEPTH = 0.1
BUMP_CENTER = 0.75
BUMP_HEIGHT = 0.3
BUMP_WIDTH = 0.1


def bump_bed(x):
    half_w = BUMP_WIDTH / 2.0
    dx = x - BUMP_CENTER
    return torch.where(torch.abs(dx) < half_w,
                       BUMP_HEIGHT * (1.0 - (dx / half_w) ** 2),
                       torch.zeros_like(dx))


def initial_h(x):
    return torch.where(x < DIAPHRAGM,
                       torch.full_like(x, LEFT_DEPTH),
                       torch.full_like(x, RIGHT_DEPTH))


def initial_u(x):
    return torch.zeros_like(x)


def mass_and_flux(coeff, x, dx, degree):
    h_avg = coeff[:, 0, 0].clamp_min(0.0)
    m = float(torch.sum(h_avg).item() * dx)
    _nodes, _weights, phi, _dphi, phi_left, phi_right = _operators(degree, torch.device("cpu"), torch.float64)
    lt = torch.einsum("cmv,m->cv", coeff, phi_left)
    rt = torch.einsum("cmv,m->cv", coeff, phi_right)

    def massflux(tr):
        h = tr[:, 0].clamp_min(0.0)
        u = torch.where(h > 1e-6, tr[:, 1] / h.clamp_min(1e-6), torch.zeros_like(h))
        return float((h * u)[0]), float((h * u)[-1])

    fl, fr = massflux(lt), massflux(rt)
    return m, fl[0], fr[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncells", type=int, default=50)
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--cfl", type=float, default=0.12)
    ap.add_argument("--limiter", default="tvb")
    ap.add_argument("--flux-kind", default="hll")
    ap.add_argument("--times", type=float, nargs="+",
                    default=[0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1])
    ap.add_argument("--ic-projection", default="nodal")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)

    ncells, degree = a.ncells, a.degree
    domain = (0.0, 1.0)
    dx = (domain[1] - domain[0]) / ncells
    edges = np.arange(ncells + 1) * dx
    lo = np.clip(np.minimum(edges[:-1], edges[1:]), 0, DIAPHRAGM)
    hi = np.clip(np.maximum(edges[:-1], edges[1:]), 0, DIAPHRAGM)
    frac = (hi - lo) / dx
    m_exact_ic = float(np.sum(LEFT_DEPTH * frac + RIGHT_DEPTH * (1 - frac)) * dx)

    rows = []
    for t in a.times:
        x, coeff, zb_faces, meta = solve_swe_1d(
            initial_h, initial_u, bump_bed,
            ncells=ncells, degree=degree, final_time=t,
            domain=domain, cfl=a.cfl, flux_kind=a.flux_kind,
            limiter=a.limiter, well_balanced=True, ic_projection=a.ic_projection,
        )
        m, fl, fr = mass_and_flux(coeff, x, dx, degree)
        rows.append({"t": t, "M_dg": m, "F_left": fl, "F_right": fr,
                     "steps": meta.get("steps"), "dt": meta.get("dt")})
        print(f"t={t:6.3f}  M_dg={m:.12f}  dM={m - rows[0]['M_dg']:+.3e}  "
              f"F_left={fl:+.3e} F_right={fr:+.3e}  steps={meta.get('steps')}")

    out = {"ncells": ncells, "degree": degree, "limiter": a.limiter, "ic_projection": a.ic_projection,
           "m_exact_ic": m_exact_ic, "m_ref": 0.505, "rows": rows}
    print(json.dumps({"m_exact_ic": m_exact_ic,
                      "M0_dg": rows[0]["M_dg"],
                      "M0_minus_exact": rows[0]["M_dg"] - m_exact_ic}, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
