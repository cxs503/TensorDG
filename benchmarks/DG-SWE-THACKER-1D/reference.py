"""Independent reference implementation + certification for DG-SWE-THACKER-1D.

Why this file exists
--------------------
Round 1 (m31360) ran the case against ``tensordg.swe_exact.thacker_planar_basin``
and reported PASS, but it never certified *the reference itself*: it neither
re-derived the closed form nor checked that the closed form solves the PDE.
Round 2 (m31374) closes that gap:

* the closed form below is re-implemented from scratch (no import of
  ``tensordg.swe_exact``) and cross-checked against the repo copy to machine
  precision;
* the closed form is certified by evaluating the *analytic* residuals of the
  two shallow-water equations, i.e. no finite differences are involved, so the
  certificate is exact up to floating point;
* the formula quoted in the original design spec
  (``eta = h0(1-x^2/R^2) cos(omega t)``, ``u = -omega x sin(omega t)``) is
  certified *falsely* -- its residuals are O(1), so it is **not** a solution of
  the nonlinear SWE and must not be used as a reference;
* the design spec's initial condition ("still water", ``h(x,0) = h0(1-x^2/R^2)``
  on a parabolic bed) is certified to be an *equilibrium* of the SWE, so the
  oscillation the spec asks for cannot start from it.

Physics of the certified solution (Thacker 1981, planar-surface sloshing)
-------------------------------------------------------------------------
Bed (elevation, positive up)::

    z_b(x) = -h0 (1 - (x/R)^2)          z_b(+-R) = 0   (rim at the still level)

Free surface and velocity::

    eta(x,t) = eta_c(t) + s(t) x
    u(x,t)   = u(t)                      (spatially uniform)
    h(x,t)   = eta(x,t) - z_b(x)

with the three scalar functions

    omega    = sqrt(2 g h0) / R
    s(t)     = (A/R) cos(omega t)                        surface slope
    u(t)     = -(A omega R / (2 h0)) sin(omega t)        uniform velocity
    eta_c(t) = h0 + (A^2/(4 h0)) sin^2(omega t)          surface offset

The three scalar identities that make this an exact solution of the nonlinear
SWE are

    (I1)  s_t     = 2 h0 u / R^2
    (I2)  eta_c,t = -u s
    (I3)  u_t     = -g s

Substituting into the SWE written in surface variables
(``eta_t + (h u)_x = 0``, ``u_t + u u_x + g eta_x = 0``) they make both
residuals identically zero, which this module verifies numerically over a
(x, t) grid.

References
----------
* Thacker, W. C. (1981). Some exact solutions of the nonlinear shallow-water
  equations. *J. Fluid Mech.* 107, 499-508.
* Toro, E. F. (2009). *Riemann Solvers and Numerical Methods for Fluid
  Dynamics*, 3rd ed., Springer (Sec. 13.5.2).
* Repo cross-check: ``tensordg.swe_exact.thacker_planar_basin`` (certified by
  m6377, see ``docs/thacker_validation_gap_corrected.md``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import numpy as np

__all__ = [
    "ThackerParams",
    "exact_solution",
    "exact_cell_averages",
    "exact_boundary_flux",
    "certify_reference",
    "certify_spec_literal_formula",
    "certify_still_water_equilibrium",
]


@dataclass(frozen=True)
class ThackerParams:
    """Case parameters (all SI unless stated otherwise)."""

    R: float = 1.0        # basin half width [m]
    g: float = 9.81       # gravity [m/s^2]
    h0: float = 1.0       # reference depth at the basin centre [m]
    amplitude: float = 0.5  # initial surface tilt A [m]
    final_time: float = 0.5

    @property
    def omega(self) -> float:
        """Angular frequency ``sqrt(2 g h0)/R`` of the planar-basin mode."""
        return math.sqrt(2.0 * self.g * self.h0) / self.R

    @property
    def period(self) -> float:
        """Oscillation period ``2 pi / omega``."""
        return 2.0 * math.pi / self.omega

    def as_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d["omega"] = self.omega
        d["period"] = self.period
        return d


# ---------------------------------------------------------------------------
# Closed form
# ---------------------------------------------------------------------------

def _scalars(t: float, p: ThackerParams) -> Tuple[float, float, float, float]:
    """Return ``(s, s_t, u, u_t, eta_c, eta_c_t)`` at time ``t``."""
    w = p.omega
    A, R, h0 = p.amplitude, p.R, p.h0
    sn, cs = math.sin(w * t), math.cos(w * t)
    s = (A / R) * cs
    s_t = -(A * w / R) * sn
    u = -(A * w * R / (2.0 * h0)) * sn
    u_t = -(A * w * w * R / (2.0 * h0)) * cs
    eta_c = h0 + (A * A / (4.0 * h0)) * sn * sn
    eta_c_t = (A * A * w / (2.0 * h0)) * sn * cs
    return s, s_t, u, u_t, eta_c, eta_c_t


def bed(x: np.ndarray, p: ThackerParams) -> np.ndarray:
    """Parabolic bed elevation ``z_b(x) = -h0 (1 - (x/R)^2)``."""
    x = np.asarray(x, dtype=float)
    return -p.h0 * (1.0 - (x / p.R) ** 2)


def bed_slope(x: np.ndarray, p: ThackerParams) -> np.ndarray:
    """Analytic bed slope ``dz_b/dx = 2 h0 x / R^2``."""
    x = np.asarray(x, dtype=float)
    return 2.0 * p.h0 * x / p.R ** 2


def exact_solution(x: np.ndarray, t: float, p: ThackerParams):
    """Exact ``(h, u, eta)`` of the planar-surface sloshing solution."""
    x = np.asarray(x, dtype=float)
    s, _, u, _, eta_c, _ = _scalars(t, p)
    eta = eta_c + s * x
    h = eta - bed(x, p)
    return h, np.full_like(x, u), eta


def exact_boundary_flux(t: float, p: ThackerParams, side: str) -> Tuple[float, float]:
    """Exact physical flux ``(hu, hu^2 + g h^2/2)`` at ``x = -R`` or ``x = +R``."""
    s, _, u, _, eta_c, _ = _scalars(t, p)
    h = eta_c + (s * p.R if side == "right" else -s * p.R)
    return h * u, h * u * u + 0.5 * p.g * h * h


# ---------------------------------------------------------------------------
# Exact cell averages (the DG unknowns are cell averages, so this is the
# quantity a rigorous L2 error must be measured against)
# ---------------------------------------------------------------------------

def _poly_avg_x(m: np.ndarray, d: np.ndarray, k: int) -> np.ndarray:
    """Cell average of ``x^k`` over ``[m-d, m+d]``."""
    if k == 0:
        return np.ones_like(m)
    if k == 1:
        return m
    if k == 2:
        return m * m + d * d / 3.0
    if k == 3:
        return m ** 3 + m * d * d
    if k == 4:
        return m ** 4 + 2.0 * m * m * d * d + d ** 4 / 5.0
    raise ValueError("k <= 4 supported")


def exact_cell_averages(faces: np.ndarray, t: float, p: ThackerParams) -> Dict[str, np.ndarray]:
    """Exact cell averages of the Thacker solution over the given cell faces.

    Returns a dict with ``h``, ``hu``, ``u``, ``eta``, ``bed`` (cell averages)
    and the exact cell integrals ``int_h2``, ``int_hb``, ``int_b2`` that the
    energy integrals need.  All of them are exact: ``h``, ``eta`` and ``z_b``
    are polynomials of degree <= 2 in ``x``, so the averages are analytic.
    """
    faces = np.asarray(faces, dtype=float)
    m = 0.5 * (faces[:-1] + faces[1:])
    d = 0.5 * (faces[1:] - faces[:-1])
    s, _, u, _, eta_c, _ = _scalars(t, p)

    a = eta_c + p.h0            # h(x) = a + b x + c x^2
    b = s
    c = -p.h0 / p.R ** 2
    e = -p.h0                   # z_b(x) = e + f x^2
    f = p.h0 / p.R ** 2

    def avg_of(terms) -> np.ndarray:
        out = np.zeros_like(m)
        for coef, power in terms:
            out = out + coef * _poly_avg_x(m, d, power)
        return out

    h_avg = avg_of([(a, 0), (b, 1), (c, 2)])
    b_avg = avg_of([(e, 0), (f, 2)])
    eta_avg = avg_of([(eta_c, 0), (s, 1)])
    u_avg = np.full_like(m, u)
    hu_avg = h_avg * u

    h2 = avg_of([
        (a * a, 0), (2 * a * b, 1), (b * b + 2 * a * c, 2), (2 * b * c, 3), (c * c, 4),
    ])
    hb = avg_of([
        (a * e, 0), (b * e, 1), (c * e + a * f, 2), (b * f, 3), (c * f, 4),
    ])
    b2 = avg_of([(e * e, 0), (2 * e * f, 2), (f * f, 4)])

    return {
        "h": h_avg, "hu": hu_avg, "u": u_avg, "eta": eta_avg, "bed": b_avg,
        "int_h2": h2 * 2.0 * d, "int_hb": hb * 2.0 * d, "int_b2": b2 * 2.0 * d,
        "int_h": h_avg * 2.0 * d,
    }


def exact_integrals(faces: np.ndarray, t: float, p: ThackerParams) -> Dict[str, float]:
    """Exact domain integrals (volume, energies) of the Thacker solution."""
    ca = exact_cell_averages(faces, t, p)
    dx = float(np.sum(np.diff(faces)))
    u = float(ca["u"][0])
    # 0.5 * int h u^2 dx with u spatially uniform -> 0.5 * u^2 * int h dx
    ke = 0.5 * u * u * float(np.sum(ca["int_h"]))
    pe_std = 0.5 * p.g * float(np.sum(ca["int_h2"]))
    bed_term = p.g * float(np.sum(ca["int_hb"]))
    e_std = ke + pe_std + bed_term
    # spec-style invariant:  int [0.5 h u^2 + 0.5 g (eta^2 - h^2)] dx
    # eta^2 - h^2 = 2 h b + b^2
    e_spec = ke + p.g * float(np.sum(ca["int_hb"])) + 0.5 * p.g * float(np.sum(ca["int_b2"]))
    return {
        "volume": float(np.sum(ca["int_h"])),
        "domain_length": dx,
        "kinetic": ke,
        "potential_std": pe_std,
        "bed_term": bed_term,
        "energy_std": e_std,
        "energy_spec": e_spec,
    }


# ---------------------------------------------------------------------------
# Certification of the reference
# ---------------------------------------------------------------------------


def _h_at(t: float, p: ThackerParams, side: str) -> float:
    """Water depth at the rim (``x = -R`` for ``side="left"``, ``x = +R`` else)."""
    s, _, u, _, eta_c, _ = _scalars(t, p)
    return eta_c + (s * p.R if side == "right" else -s * p.R)


def _eflux_at(t: float, p: ThackerParams, side: str) -> float:
    """Energy flux ``F_E = h u (0.5 u^2 + g eta)`` at the rim."""
    hu, _ = exact_boundary_flux(t, p, side)
    h = _h_at(t, p, side)
    u = hu / h
    s, _, _, _, eta_c, _ = _scalars(t, p)
    eta = eta_c + (s * p.R if side == "right" else -s * p.R)
    return h * u * (0.5 * u * u + p.g * eta)


def certify_reference(p: ThackerParams, n_x: int = 41, n_t: int = 21) -> Dict[str, float]:
    """Certify the closed form by evaluating the analytic PDE residuals.

    The residuals are computed in closed form (no finite differences):

        R_mass(x,t)    = h_t + (h u)_x = eta_c,t + u s + x (s_t - 2 h0 u/R^2)
        R_momentum(x,t)= u_t + u u_x + g eta_x = u_t + g s          (u_x = 0)

    Both must vanish identically for the family to be an exact solution.
    """
    xs = np.linspace(-p.R, p.R, n_x)
    ts = np.linspace(0.0, p.final_time, n_t)
    r_mass = np.zeros((n_t, n_x))
    r_mom = np.zeros((n_t, n_x))
    i1 = i2 = i3 = 0.0
    for j, t in enumerate(ts):
        s, s_t, u, u_t, eta_c, eta_c_t = _scalars(float(t), p)
        i1 = max(i1, abs(s_t - 2.0 * p.h0 * u / p.R ** 2))
        i2 = max(i2, abs(eta_c_t + u * s))
        i3 = max(i3, abs(u_t + p.g * s))
        r_mass[j] = eta_c_t + u * s + xs * (s_t - 2.0 * p.h0 * u / p.R ** 2)
        r_mom[j] = u_t + p.g * s

    out = {
        "identity_I1_s_t_minus_2h0u_over_R2": i1,
        "identity_I2_eta_c_t_plus_us": i2,
        "identity_I3_u_t_plus_gs": i3,
        "mass_residual_max_abs": float(np.max(np.abs(r_mass))),
        "momentum_residual_max_abs": float(np.max(np.abs(r_mom))),
        "n_x": n_x, "n_t": n_t,
    }

    # Cross-check against the repo copy of the reference (independent of it).
    try:
        from tensordg import swe_exact as _repo
        x = np.linspace(-p.R, p.R, 101)
        for t in (0.0, 0.1, 0.25, 0.5):
            h1, u1, e1 = exact_solution(x, t, p)
            h2, u2, e2 = _repo.thacker_planar_basin(
                x, t, p.h0, p.amplitude, p.R, gravity=p.g)
            out[f"repo_max_abs_diff_t{t}"] = float(max(
                np.max(np.abs(h1 - h2)), np.max(np.abs(u1 - u2)),
                np.max(np.abs(e1 - e2))))
    except Exception as exc:            # pragma: no cover - defensive
        out["repo_max_abs_diff_t0.5"] = float("nan")
        out["repo_cross_check_error"] = repr(exc)

    # Exact volume and its time derivative vs the boundary flux (mass balance).
    faces = np.linspace(-p.R, p.R, 2001)
    v0 = exact_integrals(faces, 0.0, p)["volume"]
    v1 = exact_integrals(faces, p.final_time, p)["volume"]
    n_tb = 4001
    tb = np.linspace(0.0, p.final_time, n_tb)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    # Mass balance: d/dt int h dx = (hu)(-R) - (hu)(+R)  (SWE: h_t + (hu)_x = 0)
    flux = np.array([
        exact_boundary_flux(float(t), p, "left")[0]
        - exact_boundary_flux(float(t), p, "right")[0] for t in tb])
    net_flux = float(trap(flux, tb))
    out["volume_change_exact"] = v1 - v0
    out["volume_change_from_boundary_flux"] = net_flux
    out["mass_balance_closure_abs"] = abs((v1 - v0) - net_flux)
    out["mass_balance_closure_rel"] = abs((v1 - v0) - net_flux) / max(abs(v1 - v0), 1e-30)

    # Energy *balance* (the basin has a through-flow, so total energy is not a
    # constant; the invariant is d/dt E = F_E(-R) - F_E(+R) with
    # E = int [0.5 h u^2 + 0.5 g h^2 + g h b] dx and F_E = h u (0.5 u^2 + g eta)).
    def _energy_flux(t: float, side: str) -> float:
        hu, _ = exact_boundary_flux(t, p, side)
        h = hu / (exact_boundary_flux(t, p, side)[0] / _h_at(t, p, side)) if False else None
        return 0.0

    def _h_at(t: float, side: str) -> float:
        s, _, u, _, eta_c, _ = _scalars(t, p)
        return eta_c + (s * p.R if side == "right" else -s * p.R)

    eflux = np.array([
        _eflux_at(float(t), p, "left") - _eflux_at(float(t), p, "right") for t in tb])
    net_energy = float(trap(eflux, tb))
    e0 = exact_integrals(faces, 0.0, p)["energy_std"]
    e1 = exact_integrals(faces, p.final_time, p)["energy_std"]
    out["energy_change_exact"] = e1 - e0
    out["energy_change_from_boundary_flux"] = net_energy
    out["energy_balance_closure_abs"] = abs((e1 - e0) - net_energy)
    out["energy_balance_closure_rel"] = abs((e1 - e0) - net_energy) / max(abs(e1 - e0), 1e-30)

    # Raw (non-invariant) drifts, for the record.
    e_std = [exact_integrals(faces, float(t), p)["energy_std"] for t in tb[::200]]
    e_spec = [exact_integrals(faces, float(t), p)["energy_spec"] for t in tb[::200]]
    out["exact_energy_std_drift_rel"] = (max(e_std) - min(e_std)) / abs(e_std[0])
    out["exact_energy_spec_drift_rel"] = (max(e_spec) - min(e_spec)) / abs(e_spec[0])
    out["exact_volume_drift_rel"] = (max(
        exact_integrals(faces, float(t), p)["volume"] for t in tb[::200]) - min(
        exact_integrals(faces, float(t), p)["volume"] for t in tb[::200])) / abs(v0)
    return out


def certify_spec_literal_formula(p: ThackerParams, n_x: int = 41,
                                  n_t: int = 21) -> Dict[str, float]:
    """Certify (falsify) the formula quoted in the original design spec.

    Spec: ``eta(x,t) = h0 (1 - x^2/R^2) cos(omega t)``, ``u(x,t) = -omega x sin(omega t)``.
    Two readings are tested:

    * ``reading="surface"``: ``eta`` is the free-surface elevation on the
      parabolic bed, so ``h = eta - z_b``;
    * ``reading="depth"``: ``eta`` is the water depth on a flat bed.

    In both readings the analytic mass residual is reported.
    """
    xs = np.linspace(-p.R, p.R, n_x)
    ts = np.linspace(0.0, p.final_time, n_t)
    out: Dict[str, float] = {}
    for reading in ("surface", "depth"):
        r_mass = np.zeros((n_t, n_x))
        r_mom = np.zeros((n_t, n_x))
        for j, t in enumerate(ts):
            w = p.omega
            sn, cs = math.sin(w * t), math.cos(w * t)
            eta = p.h0 * (1.0 - (xs / p.R) ** 2) * cs
            u = -w * xs * sn
            eta_t = -p.h0 * (1.0 - (xs / p.R) ** 2) * w * sn
            eta_x = -2.0 * p.h0 * xs / p.R ** 2 * cs
            u_t = -w * xs * w * cs
            u_x = -w * sn
            if reading == "surface":
                zb = bed(xs, p)
                zb_x = bed_slope(xs, p)
                h = eta - zb
                h_t = eta_t
                h_x = eta_x - zb_x
            else:
                zb = np.zeros_like(xs)
                h = eta
                h_t = eta_t
                h_x = eta_x
            r_mass[j] = h_t + u * h_x + h * u_x
            r_mom[j] = u_t + u * u_x + p.g * eta_x
        out[f"{reading}_mass_residual_max_abs"] = float(np.max(np.abs(r_mass)))
        out[f"{reading}_momentum_residual_max_abs"] = float(np.max(np.abs(r_mom)))
    return out


def certify_still_water_equilibrium(p: ThackerParams) -> Dict[str, float]:
    """Check the design spec's initial condition ('still water').

    With ``z_b = -h0 (1 - (x/R)^2)`` and ``h(x,0) = h0 (1 - (x/R)^2)`` the free
    surface is flat, i.e. ``eta(x,0) = 0`` and ``u = 0``.  Both PDE residuals
    then vanish identically: the state is an *equilibrium* of the SWE, so the
    oscillation demanded by the design spec cannot start from it.
    """
    xs = np.linspace(-p.R, p.R, 101)
    zb = bed(xs, p)
    zb_x = bed_slope(xs, p)
    h = p.h0 * (1.0 - (xs / p.R) ** 2)
    eta = h + zb
    r_mass = np.zeros_like(xs)          # h_t = 0, u = 0
    r_mom = p.g * np.gradient(eta, xs)   # u_t = 0, u u_x = 0, g eta_x
    return {
        "surface_elevation_max_abs": float(np.max(np.abs(eta))),
        "mass_residual_max_abs": float(np.max(np.abs(r_mass))),
        "momentum_residual_max_abs": float(np.max(np.abs(r_mom))),
    }


if __name__ == "__main__":                # pragma: no cover
    import json
    p = ThackerParams()
    print(json.dumps({
        "params": p.as_dict(),
        "certify_reference": certify_reference(p),
        "certify_spec_literal_formula": certify_spec_literal_formula(p),
        "certify_still_water_equilibrium": certify_still_water_equilibrium(p),
    }, indent=2, default=float))
