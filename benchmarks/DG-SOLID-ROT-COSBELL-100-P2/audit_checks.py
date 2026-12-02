#!/usr/bin/env python3
"""Independent re-check for DG-SOLID-ROT-COSBELL-100-P2 (audit mission m29603).

This file deliberately does NOT import the metric helpers of
``benchmarks/DG-SOLID-ROT-COSBELL-100-P2/run.py`` nor of
``benchmarks/solid_body_rotation_case_pool.py``.  It re-derives, with its own
numpy code:

  A. the *reference* (self-anchored u(T=1)=u(0)) and the geometry that makes
     the disk norm faithful (bell trajectory annulus, analytic L1 coverage);
  B. the three gated quantities (disk-relative L1, peak retention, global mass
     drift) from a numerical field artifact, with an independently written
     analytic profile and an independently written Gauss-Legendre error
     integration.

Only the *numerical field* (u1 at the solver's Gauss nodes) is taken from the
run artifact; every error number is recomputed here.

Usage
-----
    python3 benchmarks/DG-SOLID-ROT-COSBELL-100-P2/audit_checks.py \
        --fields <fields.npz> [--out <audit_checks.json>]

Without ``--fields`` only part A runs (cheap, no solver needed).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# ---- case constants (from the *specification*, not from run.py) -----------
OMEGA = 2.0 * math.pi
CENTER = (0.5, 0.5)
BELL_CENTER = (0.5, 0.75)
BELL_RADIUS = 0.15
DISK_RADIUS = 0.45
FINAL_TIME = 1.0


# ---------------------------------------------------------------------------
# A. reference + geometry checks (analytic / numerical, solver-independent)
# ---------------------------------------------------------------------------
def bell_np(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """LeVeque cosine bell, written from the formula (NOT imported)."""
    r = np.sqrt((x - BELL_CENTER[0]) ** 2 + (y - BELL_CENTER[1]) ** 2)
    return np.where(r < BELL_RADIUS, 0.5 * (1.0 + np.cos(math.pi * r / BELL_RADIUS)), 0.0)


def rotate_back(x: np.ndarray, y: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Backward rotation of the flow map: x(t) = R(omega t) x0  =>  u(x,t)=u0(R(-omega t) x)."""
    th = -OMEGA * t
    dx, dy = x - CENTER[0], y - CENTER[1]
    return (CENTER[0] + dx * np.cos(th) - dy * np.sin(th),
            CENTER[1] + dx * np.sin(th) + dy * np.cos(th))


def reference_checks(n: int = 2001) -> dict:
    out: dict = {}
    # A1 -- self-anchoring: u_exact(.,T=1) == u0(.) on the whole torus.
    g = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(g, g, indexing="ij")
    xb, yb = rotate_back(X, Y, FINAL_TIME)
    d = np.abs(bell_np(xb, yb) - bell_np(X, Y))
    out["self_anchor_max_abs_diff_T1"] = float(d.max())
    out["self_anchor_grid"] = f"{n}x{n} on (0,1)^2"
    out["self_anchor_note"] = ("exact solution at T=1 equals u0 to round-off: the "
                                "reference u(T)=u(0) is proved numerically, not asserted")
    # A1b -- the same check at a generic time must NOT hold (guards against a
    # vacuous identity, e.g. a constant profile).
    xh, yh = rotate_back(X, Y, 0.37)
    out["self_anchor_max_abs_diff_T037"] = float(np.abs(bell_np(xh, yh) - bell_np(X, Y)).max())

    # A2 -- geometry of the bell trajectory: union over t of the rotated bell.
    #     Support is a disk of radius R about the bell centre; the bell centre
    #     orbits the rotation centre at distance d=|BELL_CENTER-CENTER|.
    d = float(np.hypot(BELL_CENTER[0] - CENTER[0], BELL_CENTER[1] - CENTER[1]))
    out["bell_center_orbit_radius"] = d
    out["trajectory_radius_min"] = d - BELL_RADIUS
    out["trajectory_radius_max"] = d + BELL_RADIUS
    out["trajectory_inside_disk"] = bool(d + BELL_RADIUS <= DISK_RADIUS)
    # the orbit annulus must stay inside the unit square (no seam crossing)
    out["trajectory_inside_square"] = bool(d + BELL_RADIUS <= 0.5)
    out["disk_vs_square_margin"] = 0.5 - DISK_RADIUS

    # A3 -- analytic L1 mass coverage of the disk (independent quadrature).
    #      Integrate |u0| over the square and over the disk on a fine grid.
    m = 4001
    gg = (np.arange(m) + 0.5) / m
    XX, YY = np.meshgrid(gg, gg, indexing="ij")
    U = bell_np(XX, YY)
    inside = ((XX - CENTER[0]) ** 2 + (YY - CENTER[1]) ** 2) <= DISK_RADIUS ** 2
    tot = float(U.sum())
    out["analytic_l1_mass_total"] = tot
    out["analytic_l1_mass_in_disk"] = float(U[inside].sum())
    out["analytic_coverage"] = float(U[inside].sum() / tot)
    out["analytic_peak"] = float(U.max())
    out["analytic_peak_value_formula"] = "0.5*(1+cos(0)) = 1.0"
    return out


# ---------------------------------------------------------------------------
# B. independent recomputation of the gated quantities from a field artifact
# ---------------------------------------------------------------------------
def metrics_from_fields(path: Path) -> dict:
    z = np.load(path)
    xq, yq = z["xq"], z["yq"]           # (nx, nq), (ny, nq) Gauss coordinates
    u1 = z["u1"]                        # (nx, ny, nq, nq) numerical field
    nx, nq = xq.shape
    ny = yq.shape[0]
    hx, hy = 1.0 / nx, 1.0 / ny
    nodes, weights = np.polynomial.legendre.leggauss(nq)   # own quadrature rule

    # independent analytic reference at the same points (T=1 -> u0)
    XX = xq[:, None, :, None] * np.ones((1, ny, 1, 1))
    YY = np.ones((nx, 1, 1, 1)) * yq[None, :, None, :]
    xb, yb = rotate_back(XX, YY, FINAL_TIME)
    ref = bell_np(xb, yb)

    W = (weights[None, :] * weights[:, None])[None, None, :, :]   # (1,1,nq,nq)
    jac = 0.25 * hx * hy
    mask = (((XX - CENTER[0]) ** 2 + (YY - CENTER[1]) ** 2) <= DISK_RADIUS ** 2).astype(float)

    def rel(abs_q: np.ndarray, ref_q: np.ndarray) -> float:
        a = jac * float(np.sum(W * abs_q))
        r = jac * float(np.sum(W * ref_q))
        return a / r if r else float("nan")

    diff = np.abs(u1 - ref)
    out = {
        "shape_u1": list(u1.shape),
        "nq": int(nq),
        "relative_l1_disk_independent": rel(diff * mask, np.abs(ref) * mask),
        "relative_l1_global_independent": rel(diff, np.abs(ref)),
        "absolute_l1_disk_independent": jac * float(np.sum(W * diff * mask)),
        "reference_l1_disk_independent": jac * float(np.sum(W * np.abs(ref) * mask)),
        "reference_l1_global_independent": jac * float(np.sum(W * np.abs(ref))),
        "peak_nodal_independent": float(u1.max()),
        "peak_retention_independent": float(u1.max()) / 1.0,
        "mass_numerical_independent": jac * float(np.sum(W * u1)),
        "mass_analytic_independent": jac * float(np.sum(W * ref)),
    }
    out["mass_drift_abs_independent"] = out["mass_numerical_independent"] - out["mass_analytic_independent"]
    out["mass_drift_rel_independent"] = (out["mass_drift_abs_independent"] / out["mass_analytic_independent"]
                                         if out["mass_analytic_independent"] else float("nan"))
    out["coverage_independent"] = (out["reference_l1_disk_independent"]
                                    / out["reference_l1_global_independent"])
    # cross-check against the stored analytic field (rotated_profile of the case)
    if "uex" in z:
        uex = z["uex"]
        out["max_abs_diff_my_ref_vs_stored_uex"] = float(np.abs(ref - uex).max())
    if "u0" in z:
        u0 = z["u0"]
        out["max_abs_diff_u0_vs_my_ref_T1"] = float(np.abs(u0 - ref).max())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fields", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    doc = {"mission_id": 29603, "case": "DG-SOLID-ROT-COSBELL-100-P2",
           "reference_checks": reference_checks()}
    if args.fields:
        doc["independent_metrics"] = metrics_from_fields(Path(args.fields))
        doc["fields_artifact"] = str(args.fields)
    txt = json.dumps(doc, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())