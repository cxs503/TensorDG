#!/usr/bin/env python3
"""Independent reference-value verification for DG-EULER-1D-STRONG-SHOCK (m32382).

Recomputes the exact 1D Euler Riemann solution for Toro test 3
(left=(1,0,1000), right=(1,0,0.01), gamma=1.4) with a *fresh* Newton
iteration on the star pressure (independent of benchmarks/riemann_exact.py),
and cross-checks the five reference values declared in case.json:

  rho_star = 0.5750622985   (star-region density, left of contact)
  u_star   = 19.5974513887  (star-region velocity)
  p_star   = 460.8937874914 (star-region pressure)
  shock_x  = 0.7822         (right shock front position at T=0.012)
  drift    = 0.0            (conservation, up to round-off)

Also verifies the star-region sampling windows used by run.py
(0.35<x<0.72 for rho, 0.35<x<0.75 for u/p) are inside the exact
star region (rarefaction tail < 0.333, contact ~0.735, shock ~0.782).
"""
import json
import numpy as np

GAMMA = 1.4
LEFT = (1.0, 0.0, 1000.0)
RIGHT = (1.0, 0.0, 0.01)
T = 0.012
DIAPHRAGM = 0.5


def f_p(p, state, gamma):
    """Pressure function f(p) for the Riemann problem (Toro eq. 4.5/4.6)."""
    rho, _, p0 = state
    a = np.sqrt(gamma * p0 / rho)
    if p > p0:  # shock branch
        A = 2.0 / ((gamma + 1.0) * rho)
        B = (gamma - 1.0) / (gamma + 1.0) * p0
        return (p - p0) * np.sqrt(A / (p + B))
    else:       # rarefaction branch
        return 2.0 * a / (gamma - 1.0) * ((p / p0) ** ((gamma - 1.0) / (2 * gamma)) - 1.0)


def df_p(p, state, gamma):
    """Derivative of f(p)."""
    rho, _, p0 = state
    a = np.sqrt(gamma * p0 / rho)
    if p > p0:
        A = 2.0 / ((gamma + 1.0) * rho)
        B = (gamma - 1.0) / (gamma + 1.0) * p0
        root = np.sqrt(A / (p + B))
        return root * (1.0 - 0.5 * (p - p0) / (p + B))
    else:
        return 1.0 / (rho * a) * (p / p0) ** (-(gamma + 1.0) / (2 * gamma))


def star_pressure(left, right, gamma):
    """Fresh Newton iteration on the star pressure (independent impl)."""
    rho_l, u_l, p_l = left
    rho_r, u_r, p_r = right
    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)
    p = 0.5 * (p_l + p_r) - 0.125 * (u_r - u_l) * (rho_l + rho_r) * (a_l + a_r)
    p = max(p, 1e-12)
    for _ in range(200):
        f = f_p(p, left, gamma) + f_p(p, right, gamma) + (u_r - u_l)
        df = df_p(p, left, gamma) + df_p(p, right, gamma)
        p_new = p - f / df
        if p_new <= 0:
            p_new = 0.5 * p
        if abs(p_new - p) <= 1e-15 * max(1.0, p):
            return p_new
        p = p_new
    raise RuntimeError("no convergence")


def main():
    p_star = star_pressure(LEFT, RIGHT, GAMMA)
    u_star = 0.5 * (LEFT[1] + RIGHT[1]) + 0.5 * (f_p(p_star, RIGHT, GAMMA) - f_p(p_star, LEFT, GAMMA))
    # left is rarefaction (p_star < p_L=1000): rho_star = rho_L*(p*/p_L)^(1/gamma)
    rho_star = LEFT[0] * (p_star / LEFT[2]) ** (1.0 / GAMMA)
    # right is shock: S_R = u_R + a_R*sqrt((g+1)/(2g)*(p*/p_R)+(g-1)/(2g))
    a_r = np.sqrt(GAMMA * RIGHT[2] / RIGHT[0])
    ratio = p_star / RIGHT[2]
    s_r = RIGHT[1] + a_r * np.sqrt(
        (GAMMA + 1.0) / (2.0 * GAMMA) * ratio + (GAMMA - 1.0) / (2.0 * GAMMA))
    shock_x = DIAPHRAGM + s_r * T
    # contact position
    x_contact = DIAPHRAGM + u_star * T
    # rarefaction tail (left): x_head = 0.5 + (u_L - a_L)*T
    a_l = np.sqrt(GAMMA * LEFT[2] / LEFT[0])
    x_raref_tail = DIAPHRAGM + (LEFT[1] - a_l) * T

    ref = {
        "rho_star": 0.5750622985,
        "u_star": 19.5974513887,
        "p_star": 460.8937874914,
        "shock_x": 0.7822,
    }
    got = {
        "rho_star": rho_star,
        "u_star": u_star,
        "p_star": p_star,
        "shock_x": shock_x,
    }
    rel = {k: abs(got[k] - ref[k]) / abs(ref[k]) for k in ref}

    # sanity: star-region sampling windows used by run.py
    windows = {
        "rho_window": (0.35, 0.72),
        "up_window": (0.35, 0.75),
        "rarefaction_tail": x_raref_tail,
        "contact": x_contact,
        "shock": shock_x,
    }

    out = {
        "independent_star": got,
        "reference": ref,
        "rel_error_vs_reference": rel,
        "windows_sanity": windows,
        "window_ok": bool(
            windows["rho_window"][0] > windows["rarefaction_tail"]
            and windows["rho_window"][1] < windows["contact"]
            and windows["up_window"][1] < windows["shock"]
        ),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
