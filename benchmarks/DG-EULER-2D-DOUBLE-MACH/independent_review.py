#!/usr/bin/env python3
"""INDEPENDENT re-verification for benchmark DG-EULER-2D-DOUBLE-MACH (R3 audit, m34912).

This script deliberately does NOT import benchmarks.dmr_three_shock.  It
re-implements, from scratch:

  1. the pseudo-steady three-shock (von Neumann) theory for the
     Woodward--Colella / CKS1998 double Mach reflection (M_s=10, 60 deg,
     gamma=1.4), solving the 2x2 (chi, phi_r) system with an independent
     damped Newton;
  2. two *independent* triple-point detectors on the committed 256x64 density
     field:
        A. local-maximum-of-x on the row-traced front locus (same *idea* as the
           in-repo round-3 detector, but a separate implementation);
        B. two-segment line intersection: fit a line to the lower (Mach-stem)
           locus segment and a line to the upper (reflected-shock) segment and
           take their crossing -- a genuinely different estimator.

It then recomputes the judged quantity (triple-point position error, in cells)
against the spec tolerance and writes the raw numbers to
``independent_review.json`` (zero-hand-copy source for audit.json).

Usage (from repo root):
    PYTHONPATH=. python3 benchmarks/DG-EULER-2D-DOUBLE-MACH/independent_review.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NPZ = (ROOT / "validation" / "dmr" / "triple_point" / "p1_256x64_t020"
       / "density_p1_256x64_t0.200.npz")

GAMMA = 1.4
RHO1, P1 = 1.4, 1.0
A1 = math.sqrt(GAMMA * P1 / RHO1)          # = 1.0
M_S = 10.0
W = M_S * A1                               # incident shock speed = 10
OMEGA = math.radians(60.0)                 # incident front / wall angle
X_HINGE = 1.0 / 6.0
T_FINAL = 0.2
NX, NY = 256, 64
REL_TOL = 0.05
FRONT_LEVEL = 0.5 * (RHO1 + 8.0)           # = 4.7, midpoint of the 1.4->8.0 jump


# ------------------------------------------------------------------ steady shock
def steady_shock(rho, u, v, p, nx, ny):
    """Downstream state of a steady shock, normal (nx,ny) pointing downstream.

    Standard normal-shock jump on the normal component + tangential velocity
    preserved.  Written independently of the in-repo module.
    """
    n = math.hypot(nx, ny)
    nx, ny = nx / n, ny / n
    tx, ty = -ny, nx
    vn1 = u * nx + v * ny
    vt = u * tx + v * ty
    a1 = math.sqrt(GAMMA * p / rho)
    mn1 = vn1 / a1
    if mn1 <= 1.0:
        raise ValueError(f"normal Mach {mn1:.4g} <= 1: no shock")
    r = (GAMMA + 1.0) * mn1 * mn1 / ((GAMMA - 1.0) * mn1 * mn1 + 2.0)
    rho2 = rho * r
    vn2 = vn1 / r
    p2 = p * (1.0 + 2.0 * GAMMA / (GAMMA + 1.0) * (mn1 * mn1 - 1.0))
    u2 = vn2 * nx + vt * tx
    v2 = vn2 * ny + vt * ty
    return rho2, u2, v2, p2


def rh_residual(up, dn, nx, ny):
    """Conserved-flux jump residual (mass/normal-mom/tang-mom/energy),
    normalised by upstream mass flux.  Independent check of the shock states."""
    tx, ty = -ny, nx

    def flux(s):
        rho, u, v, p = s
        vn = u * nx + v * ny
        vt = u * tx + v * ty
        e = p / (GAMMA - 1.0) / rho + 0.5 * (vn * vn + vt * vt)
        return (rho * vn, p + rho * vn * vn, rho * vn * vt,
                rho * vn * (e + p / rho))

    fu, fd = flux(up), flux(dn)
    scale = abs(fu[0]) or 1.0
    return max(abs(fd[i] - fu[i]) / scale for i in range(4))


# ------------------------------------------------------------- three-shock theory
def frame_states(chi, phi):
    """Triple-point-frame states for given (chi, phi_r).  Returns
    (up, post_inc, post_stem, post_refl, q) or None if a wave does not exist."""
    denom = math.sin(OMEGA - chi)
    if denom <= 1e-9:
        return None
    q = W / denom
    up = (RHO1, -q * math.cos(chi), -q * math.sin(chi), P1)
    try:
        post_inc = steady_shock(*up, -math.sin(OMEGA), math.cos(OMEGA))
        post_stem = steady_shock(*up, -1.0, 0.0)
        post_refl = steady_shock(*post_inc, math.cos(phi), math.sin(phi))
    except ValueError:
        return None
    return up, post_inc, post_stem, post_refl, q


def residuals(chi, phi):
    st = frame_states(chi, phi)
    if st is None:
        return (1e3, 1e3)
    _, post_inc, post_stem, post_refl, _ = st
    r_p = (post_refl[3] - post_stem[3]) / post_stem[3]
    # parallelism: cross product of the two post-wave velocities
    cr = post_refl[1] * post_stem[2] - post_refl[2] * post_stem[1]
    scale = max(math.hypot(*post_refl[1:3]) * math.hypot(*post_stem[1:3]), 1e-12)
    return (r_p, cr / scale)


def solve_three_shock():
    """Independent damped Newton on (chi, phi).  Returns (chi, phi, q, states)."""
    best = None
    for chi0 in np.linspace(0.05 * OMEGA, 0.9 * OMEGA, 12):
        for phi0 in np.linspace(0.3, 2.0 * math.pi, 12, endpoint=False):
            p = np.array([chi0, phi0])
            for _ in range(100):
                f = np.array(residuals(*p))
                if not np.all(np.isfinite(f)):
                    break
                if np.max(np.abs(f)) < 1e-13:
                    break
                jac = np.zeros((2, 2))
                h = 1e-7
                for k in range(2):
                    dp = np.zeros(2); dp[k] = h
                    jac[:, k] = (np.array(residuals(*(p + dp)))
                                 - np.array(residuals(*(p - dp)))) / (2 * h)
                try:
                    step = np.linalg.solve(jac, -f)
                except np.linalg.LinAlgError:
                    break
                alpha = 1.0
                for _ in range(40):
                    if np.max(np.abs(residuals(*(p + alpha * step)))) < np.max(np.abs(f)):
                        break
                    alpha *= 0.5
                else:
                    break
                p = p + alpha * step
            if (0.0 < p[0] < OMEGA) and np.max(np.abs(residuals(*p))) < 1e-10:
                if best is None or p[0] < best[0]:
                    best = p
    if best is None:
        raise RuntimeError("independent three-shock solve failed")
    chi, phi = float(best[0]), float(best[1])
    up, post_inc, post_stem, post_refl, q = frame_states(chi, phi)
    return chi, phi, q, up, post_inc, post_stem, post_refl


# ------------------------------------------------------------- independent detectors
def trace_locus(rho, xc, yc, level):
    """Rightmost crossing of ``level`` in each row (undisturbed gas on +x side)."""
    ny = rho.shape[1] if rho.shape[0] == xc.size else rho.shape[0]
    dx = float(np.mean(np.diff(xc)))
    locus = {}
    for j in range(ny):
        if yc[j] > 0.97:
            continue
        prof = rho[:, j]
        idx = None
        for i in range(prof.size - 1, 0, -1):
            if prof[i] < level <= prof[i - 1]:
                idx = i
                break
        if idx is None:
            continue
        w = (prof[idx - 1] - level) / (prof[idx - 1] - prof[idx])
        locus[float(yc[j])] = float(xc[idx - 1] + w * dx)
    ys = np.array(sorted(locus))
    xs = np.array([locus[y] for y in ys])
    return ys, xs


def detector_local_max(ys, xs):
    """Local maximum of x on the locus (first + -> - sign change of dx/dy)."""
    ds = np.diff(xs) / np.diff(ys)
    sign = np.sign(ds)
    for k in range(len(sign) - 1):
        if sign[k] > 0 and sign[k + 1] < 0:
            return float(xs[k + 1]), float(ys[k + 1])
    return None


def detector_two_segment(ys, xs, y_split_guess):
    """Fit a line to the lower segment (y < split) and a line to the upper
    segment (y > split); return their intersection.  Independent estimator."""
    lo = ys < y_split_guess
    hi = ys > y_split_guess
    if lo.sum() < 4 or hi.sum() < 4:
        return None
    a1, b1 = np.polyfit(ys[lo], xs[lo], 1)   # x = a1*y + b1
    a2, b2 = np.polyfit(ys[hi], xs[hi], 1)   # x = a2*y + b2
    if abs(a1 - a2) < 1e-12:
        return None
    y_int = (b2 - b1) / (a1 - a2)
    x_int = a1 * y_int + b1
    return float(x_int), float(y_int)


def main() -> None:
    out = {}

    # ---------------- 1. independent theory ----------------
    chi, phi, q, up, post_inc, post_stem, post_refl = solve_three_shock()
    chi_deg = math.degrees(chi)
    x_th = X_HINGE + q * math.cos(chi) * T_FINAL
    y_th = q * math.sin(chi) * T_FINAL
    # independent rho2 via the normal-shock density ratio (Mn = 10)
    mn = M_S
    rho2_analytic = RHO1 * (GAMMA + 1.0) * mn * mn / ((GAMMA - 1.0) * mn * mn + 2.0)
    # RH flux residuals across all three waves (independent check)
    rh_inc = rh_residual(up, post_inc, -math.sin(OMEGA), math.cos(OMEGA))
    rh_stem = rh_residual(up, post_stem, -1.0, 0.0)
    rh_refl = rh_residual(post_inc, post_refl, math.cos(phi), math.sin(phi))
    out["theory_independent"] = {
        "chi_deg": chi_deg,
        "phi_r_deg": math.degrees(phi),
        "q": q,
        "x_T": x_th,
        "y_T": y_th,
        "rho2_post_incident": post_inc[0],
        "rho2_analytic_normal_shock": rho2_analytic,
        "rh_worst": max(rh_inc, rh_stem, rh_refl),
    }

    # ---------------- 2. independent measurement ----------------
    z = np.load(NPZ)
    rho = z["density"]
    xc = np.asarray(z["x"], dtype=float).ravel()
    yc = np.asarray(z["y"], dtype=float).ravel()

    ys, xs = trace_locus(rho, xc, yc, FRONT_LEVEL)
    detA = detector_local_max(ys, xs)
    # two-segment detector: split near the local-max y (or a neutral guess)
    y_split = detA[1] if detA else 0.34
    detB = detector_two_segment(ys, xs, y_split)
    # level sensitivity of detector A
    sens = {}
    for lv in (3.0, 4.7, 6.0):
        ys_l, xs_l = trace_locus(rho, xc, yc, lv)
        d = detector_local_max(ys_l, xs_l)
        sens[f"level_{lv}"] = d
    out["measurement_independent"] = {
        "detector_A_local_max": detA,
        "detector_B_two_segment": detB,
        "detector_A_level_sensitivity": sens,
        "n_locus_rows": int(ys.size),
    }

    # ---------------- 3. judged quantity ----------------
    cell = math.hypot(4.0 / NX, 1.0 / NY)
    traj_len = q * T_FINAL
    tol_cells = REL_TOL * traj_len / cell
    judged = {}
    for name, det in (("A_local_max", detA), ("B_two_segment", detB)):
        if det is None:
            judged[name] = {"resolved": False}
            continue
        dx, dy = det[0] - x_th, det[1] - y_th
        dist = math.hypot(dx, dy)
        judged[name] = {
            "resolved": True,
            "x": det[0], "y": det[1],
            "dist_x_units": dist,
            "dist_cells": dist / cell,
            "tol_cells": tol_cells,
            "pass": dist / cell <= tol_cells,
        }
    out["judged"] = {
        "cell": cell,
        "trajectory_length_x_units": traj_len,
        "tolerance_cells": tol_cells,
        "per_detector": judged,
    }

    # ---------------- 4. compare vs committed (run.py) numbers ----------------
    committed = {"x": 2.765859969153595, "y": 0.3046875}
    out["committed_vs_independent"] = {
        "committed": committed,
        "independent_A": detA,
        "dx": (detA[0] - committed["x"]) if detA else None,
        "dy": (detA[1] - committed["y"]) if detA else None,
    }

    (HERE / "independent_review.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
