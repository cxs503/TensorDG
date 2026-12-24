#!/usr/bin/env python3
"""Robustness probe for the triple-point measurement (R3 audit, m34912).

Investigates two concerns:
  1. level sensitivity of the local-max detector (the committed run uses
     FRONT_LEVEL=4.7);
  2. whether the round-2 (old) detector was genuinely buggy -- i.e. whether the
     FAIL->PASS flip in m34894 was a legitimate bug fix, not a fudge.

Writes robustness_probe.json.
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
RHO1, RHO2 = 1.4, 8.0
FRONT_LEVEL = 0.5 * (RHO1 + RHO2)
X_HINGE = 1.0 / 6.0
CHI = math.radians(7.734945255733087)
Q = 12.6446163
T = 0.2
NX, NY = 256, 64
CELL = math.hypot(4.0 / NX, 1.0 / NY)
TOL_CELLS = 0.05 * Q * T / CELL
X_TH = X_HINGE + Q * math.cos(CHI) * T
Y_TH = Q * math.sin(CHI) * T


def trace(rho, xc, yc, level):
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


def local_max(ys, xs):
    ds = np.diff(xs) / np.diff(ys)
    s = np.sign(ds)
    for k in range(len(s) - 1):
        if s[k] > 0 and s[k + 1] < 0:
            return float(xs[k + 1]), float(ys[k + 1])
    return None


def old_detector(rho, xc, yc, level=FRONT_LEVEL, top_fraction=0.4,
                 kink_cells=1.5, y_max=0.97):
    """Round-2 detector: fit top `top_fraction` of locus as a straight line,
    find the highest row where departure exceeds kink_cells."""
    ny = rho.shape[1] if rho.shape[0] == xc.size else rho.shape[0]
    dx = float(np.mean(np.diff(xc)))
    locus = {}
    for j in range(ny):
        if yc[j] > y_max:
            continue
        prof = rho[:, j]
        above = np.where(prof >= level)[0]
        if above.size == 0:
            continue
        idx = None
        for i in range(prof.size - 1, 0, -1):
            if prof[i] < level <= prof[i - 1]:
                idx = i
                break
        if idx is None:
            continue
        w = (prof[idx - 1] - level) / (prof[idx - 1] - prof[idx])
        locus[float(yc[j])] = float(xc[idx - 1] + w * dx)
    if len(locus) < 6:
        return None
    ys = np.array(sorted(locus))
    xs = np.array([locus[y] for y in ys])
    n_top = max(4, int(round(top_fraction * ys.size)))
    slope, intercept = np.polyfit(ys[-n_top:], xs[-n_top:], 1)
    resid = xs - (intercept + slope * ys)
    tol = kink_cells * dx
    depart = np.abs(resid) > tol
    if not depart.any():
        return None
    # highest row where departure exceeds tol
    j_dep = np.where(depart)[0]
    j_k = int(j_dep.max())
    return float(xs[j_k]), float(ys[j_k])


def main():
    z = np.load(NPZ)
    rho = z["density"]
    xc = np.asarray(z["x"], dtype=float).ravel()
    yc = np.asarray(z["y"], dtype=float).ravel()

    out = {"theory": {"x_T": X_TH, "y_T": Y_TH, "tol_cells": TOL_CELLS}}

    # 1. level sensitivity of the local-max detector
    sens = {}
    for lv in (2.0, 3.0, 4.0, 4.7, 5.5, 6.0, 7.0):
        ys, xs = trace(rho, xc, yc, lv)
        d = local_max(ys, xs)
        if d is None:
            sens[f"level_{lv}"] = {"resolved": False}
            continue
        dist = math.hypot(d[0] - X_TH, d[1] - Y_TH)
        sens[f"level_{lv}"] = {"x": d[0], "y": d[1],
                               "dist_cells": dist / CELL,
                               "pass": dist / CELL <= TOL_CELLS}
    out["level_sensitivity_local_max"] = sens

    # 2. old (round-2) detector on the committed field
    old = old_detector(rho, xc, yc)
    if old is not None:
        dist = math.hypot(old[0] - X_TH, old[1] - Y_TH)
        out["old_round2_detector"] = {"x": old[0], "y": old[1],
                                      "dist_cells": dist / CELL,
                                      "pass": dist / CELL <= TOL_CELLS}
    else:
        out["old_round2_detector"] = {"resolved": False}

    # 3. new (round-3) detector for reference
    ys, xs = trace(rho, xc, yc, FRONT_LEVEL)
    new = local_max(ys, xs)
    dist = math.hypot(new[0] - X_TH, new[1] - Y_TH)
    out["new_round3_detector"] = {"x": new[0], "y": new[1],
                                  "dist_cells": dist / CELL,
                                  "pass": dist / CELL <= TOL_CELLS}

    (HERE / "robustness_probe.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
