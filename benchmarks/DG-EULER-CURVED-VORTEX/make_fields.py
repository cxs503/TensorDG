#!/usr/bin/env python3
"""Capture the t=0.5 field data (16x16 warped, p=2) for the report figures.

Saves ``runs/m32257/fields_p2_16x16.npz`` with the quadrature-point
coordinates and the numerical / exact primitive fields.  Single case, runs in
well under two minutes on one core.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from tensordg.euler_curved import CurvilinearEuler, warped_box_mesh  # noqa: E402
from benchmarks.euler_curved_verification import (  # noqa: E402
    AMPLITUDE, BOX, GEOMETRY_DEGREE, exact_primitive,
)

T_FINAL = 0.5


def main() -> int:
    outdir = HERE / "runs" / "m32257"
    outdir.mkdir(parents=True, exist_ok=True)
    mesh = warped_box_mesh(16, 16, GEOMETRY_DEGREE, length=BOX, amplitude=AMPLITUDE)
    solver = CurvilinearEuler(mesh, degree=2, cfl=0.2)
    state = solver.project(exact_primitive(0.0))
    state, dt, steps = solver.evolve(state, T_FINAL)
    rho, u, v, p = solver.primitive(state)
    rho_e, u_e, v_e, p_e = exact_primitive(T_FINAL)(solver.xg, solver.yg)
    np.savez_compressed(
        outdir / "fields_p2_16x16.npz",
        xg=solver.xg, yg=solver.yg,
        rho=rho, u=u, v=v, p=p,
        rho_exact=rho_e, u_exact=u_e, v_exact=v_e, p_exact=p_e,
        dt=np.array(dt), steps=np.array(steps),
    )
    print(f"saved {outdir / 'fields_p2_16x16.npz'} (steps={steps}, dt={dt:.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
