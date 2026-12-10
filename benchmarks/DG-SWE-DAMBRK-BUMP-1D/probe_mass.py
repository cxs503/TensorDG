#!/usr/bin/env python3
"""Diagnostic probe: where does the SWE dam-break-over-bump mass go?

Separates four candidate contributions to the mass discrepancy:

  1. reference mass  m_ref = int h0 dx                      (analytic, 0.505)
  2. *discrete* initial mass  sum_i (int_cell h_h) dx       (what the scheme starts with)
  3. discrete final mass      sum_i (int_cell h) dx          (scheme's own bookkeeping)
  4. post-processed mass      np.trapezoid(h_centers, x)     (what run.py reports)

and reports the boundary fluxes (mass flux through x=lower / x=upper).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from tensordg.swe_1d import solve_swe_1d, reconstruct_fields  # noqa: E402

G = 9.81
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


def bump_slope(x):
    half_w = BUMP_WIDTH / 2.0
    dx = x - BUMP_CENTER
    return torch.where(torch.abs(dx) < half_w,
                       -2.0 * BUMP_HEIGHT * dx / (half_w ** 2),
                       torch.zeros_like(dx))


def initial_h(x):
    return torch.where(x < DIAPHRAGM,
                       torch.full_like(x, LEFT_DEPTH),
                       torch.full_like(x, RIGHT_DEPTH))


def initial_u(x):
    return torch.zeros_like(x)


def probe(ncells, degree, final_time, cfl, flux_kind, limiter, well_balanced):
    domain = (0.0, 1.0)
    dx = (domain[1] - domain[0]) / ncells

    # --- reference and exact discrete initial mass (analytic per-cell integral)
    m_ref = LEFT_DEPTH * DIAPHRAGM + RIGHT_DEPTH * (1.0 - DIAPHRAGM)
    # exact cell averages of the step function (cell-centred cells)
    edges = np.arange(ncells + 1) * dx
    lo = np.clip(np.minimum(edges[:-1], edges[1:]), 0, DIAPHRAGM)
    hi = np.clip(np.maximum(edges[:-1], edges[1:]), 0, DIAPHRAGM)
    frac = (hi - lo) / dx
    h_avg_exact = LEFT_DEPTH * frac + RIGHT_DEPTH * (1.0 - frac)
    m_exact_ic = float(np.sum(h_avg_exact) * dx)

    x, coeff, zb_faces, meta = solve_swe_1d(
        initial_h, initial_u, bump_bed,
        ncells=ncells, degree=degree, final_time=final_time,
        domain=domain, cfl=cfl, flux_kind=flux_kind,
        limiter=limiter, well_balanced=well_balanced,
        zb_slope=bump_slope if not well_balanced else None,
    )
    h_avg, u_avg, eta = reconstruct_fields(coeff, zb_faces)
    m_dg = float(torch.sum(h_avg).item() * dx)
    m_trap = float(np.trapezoid(h_avg.cpu().numpy(), x.cpu().numpy()))
    # boundary mass flux (transmissive closure -> h*u at the domain end)
    from tensordg.swe_1d import _operators
    nodes, weights, phi, dphi, phi_left, phi_right = _operators(degree, torch.device("cpu"), torch.float64)
    left_trace = torch.einsum("cmv,m->cv", coeff, phi_left)
    right_trace = torch.einsum("cmv,m->cv", coeff, phi_right)
    flux_l = left_trace[:, 0] * torch.where(left_trace[:, 0] > 1e-6,
                                            left_trace[:, 1] / left_trace[:, 0].clamp_min(1e-6),
                                            torch.zeros_like(left_trace[:, 0]))
    flux_r = right_trace[:, 0] * torch.where(right_trace[:, 0] > 1e-6,
                                             right_trace[:, 1] / right_trace[:, 0].clamp_min(1e-6),
                                             torch.zeros_like(right_trace[:, 0]))
    out = {
        "ncells": ncells, "degree": degree, "well_balanced": well_balanced,
        "limiter": limiter, "flux_kind": flux_kind,
        "dx": dx,
        "m_ref_analytic": m_ref,
        "m_exact_initial_condition": m_exact_ic,
        "m_dg_final_sum_havg_dx": m_dg,
        "m_trapezoid_postprocess": m_trap,
        "err_dg_vs_ref_rel": abs(m_dg - m_ref) / m_ref,
        "err_dg_vs_exact_ic_rel": abs(m_dg - m_exact_ic) / m_exact_ic,
        "err_trap_vs_ref_rel": abs(m_trap - m_ref) / m_ref,
        "trapezoid_minus_dg": m_trap - m_dg,
        "boundary_mass_flux_left": float(flux_l[0]),
        "boundary_mass_flux_right": float(flux_r[-1]),
        "net_boundary_outflow": float(flux_r[-1] - flux_l[0]),
        "steps": meta.get("steps"), "dt": meta.get("dt"),
        "h_first": float(h_avg[0]), "h_last": float(h_avg[-1]),
        "h_min": float(h_avg.min()), "h_max": float(h_avg.max()),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncells", type=int, default=50)
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--final-time", type=float, default=0.1)
    ap.add_argument("--cfl", type=float, default=0.12)
    ap.add_argument("--flux-kind", default="hll")
    ap.add_argument("--limiter", default="tvb")
    ap.add_argument("--well-balanced", dest="wb", action="store_true", default=True)
    ap.add_argument("--no-well-balanced", dest="wb", action="store_false")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    r = probe(a.ncells, a.degree, a.final_time, a.cfl, a.flux_kind, a.limiter, a.wb)
    print(json.dumps(r, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()
