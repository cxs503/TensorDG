#!/usr/bin/env python3
"""Independent re-verification for BENCH-DG-EULER-1D-TORO-TEST4 (audit m33435).

1) Independent star-state solve: Brent root-finding (scipy) on the standard
   p* equation -- a DIFFERENT algorithm than the Newton iteration in
   benchmarks/riemann_exact.py.
2) Independent Rankine-Hugoniot / isentropic star densities.
3) Independent shock speed + position.
4) Recompute 'got' metrics from RAW solver output (not trusting run.py's
   metric code): star plateau means, mass, shock position.
"""
import json
import torch
import sys

import numpy as np
from scipy.optimize import brentq

BASE = "/root/tp-agent/work/m33435"
sys.path.insert(0, BASE)

GAMMA = 1.4
LEFT = (1.0, 0.0, 0.01)
RIGHT = (1.0, 0.0, 100.0)
T = 0.02
X0 = 0.5
NCELLS = 200
WINDOW = (0.36, 0.44)
BETA = (GAMMA - 1.0) / (GAMMA + 1.0)


def f_shock(p, state):
    """Left shock flux (Toro 2009 eq. 4.116), magnitude of velocity jump."""
    rho, u, p0 = state
    return (p - p0) * np.sqrt(2.0 / ((GAMMA + 1.0) * rho * (p + BETA * p0)))


def f_rare(p, state):
    """Right rarefaction flux (Toro 2009 eq. 4.117 branch)."""
    rho, u, p0 = state
    a0 = np.sqrt(GAMMA * p0 / rho)
    return 2.0 * a0 / (GAMMA - 1.0) * ((p / p0) ** ((GAMMA - 1.0) / (2.0 * GAMMA)) - 1.0)


def F(p):
    # u* equation: F_L(p) + F_R(p) + u_R - u_L = 0
    return f_shock(p, LEFT) + f_rare(p, RIGHT) + RIGHT[1] - LEFT[1]


def main():
    p_star = brentq(F, 1e-8, 1e4, xtol=1e-14, rtol=8.9e-16)
    u_star = 0.5 * (LEFT[1] + RIGHT[1]) + 0.5 * (f_rare(p_star, RIGHT) - f_shock(p_star, LEFT))

    rho_star_L = LEFT[0] * (p_star / LEFT[2] + BETA) / (1.0 + BETA * p_star / LEFT[2])
    rho_star_R = RIGHT[0] * (p_star / RIGHT[2]) ** (1.0 / GAMMA)
    s_shock = (rho_star_L * u_star - LEFT[0] * LEFT[1]) / (rho_star_L - LEFT[0])
    x_shock = X0 + s_shock * T

    refs = {
        "p_star": p_star,
        "u_star": u_star,
        "rho_star_L": rho_star_L,
        "rho_star_R": rho_star_R,
        "shock_speed": s_shock,
        "shock_x": x_shock,
    }
    print("=== INDEPENDENT REFS (Brent) ===")
    for k, v in refs.items():
        print(f"  {k:12s} = {v:.15f}")

    case_refs = {
        "p_star": 46.09504424886798,
        "u_star": -6.196328249787035,
        "rho_star_L": 5.992416863515227,
        "rho_star_R": 0.5751127897824124,
        "shock_x": 0.35125,
    }
    print("\n=== REF vs CASE.JSON (rel diff) ===")
    for k, v in case_refs.items():
        mine = refs[k]
        print(f"  {k:12s} case={v:.15f} mine={mine:.15f} rel_diff={abs(mine-v)/abs(v):.3e}")

    print("\n=== TORO 2009 TABLE 4.1 PRINTED (p*=46.0950, u*=-6.196328) ===")
    print(f"  p*  rel diff vs printed: {abs(p_star-46.0950)/46.0950:.3e}")
    print(f"  u*  rel diff vs printed: {abs(u_star-(-6.196328))/6.196328:.3e}")

    # ---------------------------------------------------------------- got
    from tensordg.euler_dg_1d import solve_euler_dg_1d

    x, coeff, meta = solve_euler_dg_1d(
        left_state=LEFT, right_state=RIGHT,
        ncells=NCELLS, degree=1, final_time=T,
        diaphragm=X0, domain=(0.0, 1.0),
        cfl=0.2, device="cpu", dtype=torch.float64,
        limiter="tvb", tvb_constant=1.0, limiter_stage="every",
    )
    cons = coeff[:, 0, :].detach().cpu().numpy()
    x_np = x.detach().cpu().numpy()
    rho = cons[:, 0]
    u = cons[:, 1] / rho
    p = (GAMMA - 1.0) * (cons[:, 2] - 0.5 * cons[:, 1] ** 2 / rho)

    mask = (x_np >= WINDOW[0]) & (x_np <= WINDOW[1])
    p_star_num = float(p[mask].mean())
    u_star_num = float(u[mask].mean())
    rho_plateau_num = float(rho[mask].mean())

    dx = 1.0 / NCELLS
    total_mass = float(rho.sum() * dx)
    mass_drift = abs(total_mass - 1.0)

    grad = np.abs(np.diff(rho))
    shock_x_num = float(x_np[int(np.argmax(grad))])

    print("\n=== INDEPENDENT GOT (raw solver output) ===")
    got = {
        "p_star_plateau_mean": p_star_num,
        "u_star_plateau_mean": u_star_num,
        "rho_plateau_mean": rho_plateau_num,
        "shock_x_num": shock_x_num,
        "total_mass": total_mass,
        "mass_drift": mass_drift,
        "rho_min": float(rho.min()),
        "p_min": float(p.min()),
        "steps": meta["steps"],
    }
    for k, v in got.items():
        print(f"  {k:22s} = {v!r}")

    print("\n=== REL ERRORS (independent) ===")
    rel = {
        "p_star_plateau": abs(p_star_num - refs["p_star"]) / refs["p_star"],
        "u_star_plateau": abs(u_star_num - refs["u_star"]) / abs(refs["u_star"]),
        "shock_position": abs(shock_x_num - refs["shock_x"]) / refs["shock_x"],
        "mass_drift": mass_drift,
    }
    for k, v in rel.items():
        print(f"  {k:16s} = {v:.10e}")

    print("\n=== VERDICT ===")
    print(f"  p_star_plateau rel_err = {rel['p_star_plateau']:.6e}  tol=0.02  -> {'PASS' if rel['p_star_plateau'] <= 0.02 else 'FAIL'}")

    out = {"refs": refs, "got": got, "rel": rel}
    with open(BASE + "/benchmarks/DG-EULER-1D-TORO-TEST4/audit_independent.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved audit_independent.json")


if __name__ == "__main__":
    main()
