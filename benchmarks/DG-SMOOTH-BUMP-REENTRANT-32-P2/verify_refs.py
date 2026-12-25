#!/usr/bin/env python3
"""Step-0 reference verification for DG-SMOOTH-BUMP-REENTRANT-32-P2.

Independently re-derives the two declared reference values WITHOUT using the
DG solver, so the gate is not self-referential:

  (1) Global mass of the C1 compact smooth bump
        u(x,y) = (1 - (r/R)^2)^2 for r <= R, else 0,  R = 0.15
      Closed form:  M = pi*R^2/3  (2*pi*R^2 * int_0^1 (1-s^2)^2 s ds = 2*pi*R^2/6).
      Cross-check: 2000x2000 midpoint quadrature of the declared profile.

  (2) Self-anchored exact solution u(T) = u(0).
      The reentrant vortex velocity is a(x,t) = c(t)*a0(x) with
      c(t) = cos(pi t/T).  Reparametrising the particle ODE by
      s(t) = int_0^t c(tau) dtau = (T/pi) sin(pi t/T) gives dx/ds = a0(x),
      an autonomous system; s(0) = s(T) = 0, so the exact flow map over
      [0, T] is the identity (LeVeque 2002 Ch.19; Nair, Thomas & Loft 2005).
      Cross-check: integrate 10000 particles with RK4 at dt = 1e-3 (1000
      steps) and measure max |x(T) - x(0)|.

Writes refs_check.json next to this file.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = 0.15
T = 1.0
AMP = 1.0 / math.pi  # spec amplitude 0.3183098861837907 == 1/pi


def smooth_bump_np(x, y):
    r2 = (x - 0.5) ** 2 + (y - 0.35) ** 2
    r = np.sqrt(r2)
    return np.where(r <= R, (1.0 - (r / R) ** 2) ** 2, 0.0)


def velocity_np(x, y, t):
    g = math.cos(math.pi * t / T)
    ax = -AMP * math.pi * np.sin(math.pi * x) ** 2 * np.sin(2.0 * math.pi * y) * g
    ay = AMP * math.pi * np.sin(2.0 * math.pi * x) * np.sin(math.pi * y) ** 2 * g
    return ax, ay


def main() -> int:
    t0 = time.time()

    # --- (1) mass ---------------------------------------------------------
    mass_closed = math.pi * R ** 2 / 3.0
    n = 2000
    xs = (np.arange(n) + 0.5) / n
    ys = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    mass_quad = float(np.sum(smooth_bump_np(X, Y)) / (n * n))
    mass_rel = abs(mass_quad - mass_closed) / mass_closed

    # --- (2) identity flow map by particle tracking ------------------------
    npart = 10000
    rng = np.random.default_rng(20261225)
    x = rng.uniform(0.0, 1.0, npart)
    y = rng.uniform(0.0, 1.0, npart)
    x0, y0 = x.copy(), y.copy()
    dt = 1e-3
    nsteps = int(round(T / dt))

    def rk4_step(x, y, t):
        def f(xx, yy, tt):
            return velocity_np(xx, yy, tt)
        k1x, k1y = f(x, y, t)
        k2x, k2y = f(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, t + 0.5 * dt)
        k3x, k3y = f(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, t + 0.5 * dt)
        k4x, k4y = f(x + dt * k3x, y + dt * k3y, t + dt)
        return (x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x),
                y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y))

    for i in range(nsteps):
        x, y = rk4_step(x, y, i * dt)
    disp = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)
    max_disp = float(disp.max())
    # RK4 local error ~ (dt^5/120) * f^(4) ~ 1e-15 per step at dt=1e-3,
    # accumulated over 1000 steps -> expect < 1e-12.  A 1e-9 bound is generous.
    identity_ok = max_disp < 1e-9

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mass": {
            "closed_form_pi_R2_over_3": mass_closed,
            "spec_value": 0.02356194490192345,
            "midpoint_quadrature_2000x2000": mass_quad,
            "rel_diff_quad_vs_closed": mass_rel,
            "spec_matches_closed_form": abs(mass_closed - 0.02356194490192345) < 1e-15,
        },
        "identity_flow_map": {
            "particles": npart,
            "dt": dt,
            "steps": nsteps,
            "max_displacement_at_T": max_disp,
            "bound": 1e-9,
            "identity_confirmed": bool(identity_ok),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "refs_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    ok = (out["mass"]["spec_matches_closed_form"] and mass_rel < 1e-8 and identity_ok)
    print("REFS OK" if ok else "REFS PROBLEM")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
