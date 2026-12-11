#!/usr/bin/env python3
"""DG-SWE-THACKER-1D: 1-D Thacker (1981) parabolic-basin sloshing on TensorDG.

One-click reproduction:

    PYTHONPATH=. python3 benchmarks/DG-SWE-THACKER-1D/run.py

What this script does
---------------------
1. loads the machine-readable case description (``case.json``);
2. certifies the *reference* itself (analytic PDE residuals of the closed form,
   agreement with the repo copy, and a falsification test of the formula that
   the original design spec quoted) -- see ``reference.py``;
3. runs the 1-D nonlinear SWE DG solver (``tensordg.swe_1d.solve_swe_1d``)
   with the analytic bed slope and the exact rim fluxes;
4. compares the DG **cell averages** (the actual DG unknowns) with the exact
   cell averages of the certified solution;
5. checks the mass balance and the energy balance (the basin has a through-flow,
   so both are *balance* laws, not constants -- see the notes in ``case.json``);
6. writes ``results.json`` and ``verdict.json`` and renders the figures.

Round-2 correction of the round-1 metric
-----------------------------------------
Round 1 (m31360) formed the free surface as ``h_avg + (zb_L + zb_R)/2``.  For a
curved bed that trapezoidal mean is *not* the cell average of the quadratic bed:
it is off by ``(2/3) h0 d^2/R^2`` per cell (d = dx/2).  At N = 64 this is
1.63e-4 m, i.e. 0.0121 % of the surface elevation -- the same size as the error
round 1 reported.  This script uses the **exact** cell average of the bed, so
the reported free-surface error is the solver's error, not a post-processing
artifact (both numbers are reported).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from tensordg.swe_1d import GRAVITY as SOLVER_GRAVITY  # noqa: E402
from tensordg.swe_1d import solve_swe_1d  # noqa: E402

import reference as ref  # noqa: E402

CASE_JSON = HERE / "case.json"
DEFAULT_CASE = json.loads(CASE_JSON.read_text())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _params(case: dict) -> ref.ThackerParams:
    pr = case["params"]
    return ref.ThackerParams(
        R=float(pr["R"]), g=float(pr["g"]), h0=float(pr["h0"]),
        amplitude=float(pr["amplitude"]), final_time=float(pr["final_time"]),
    )


def _rel_l2(num: np.ndarray, exact: np.ndarray, dx: float) -> float:
    """Continuum relative L2 error ``||num-ex||_2 / ||ex||_2`` (dimensionless)."""
    num = np.asarray(num, dtype=float)
    exact = np.asarray(exact, dtype=float)
    num_norm = math.sqrt(float(np.sum((num - exact) ** 2)) * dx)
    den = math.sqrt(float(np.sum(exact ** 2)) * dx)
    return num_norm / den


def _rms_over_max(num: np.ndarray, exact: np.ndarray) -> float:
    """Round-1 style metric: RMS(error) / max|exact| (kept for continuity)."""
    num = np.asarray(num, dtype=float)
    exact = np.asarray(exact, dtype=float)
    return float(np.sqrt(np.mean((num - exact) ** 2)) / np.max(np.abs(exact)))


def _dg_polynomial(coeff: torch.Tensor, degree: int, xi: np.ndarray) -> np.ndarray:
    """Evaluate the DG polynomial of a field at cell-local ``xi`` in [-1, 1].

    ``coeff`` has shape (ncells, degree+1, 2); component 0 is h, 1 is hu.
    The modal basis is Legendre with the mode-0 coefficient equal to the cell
    average (see ``tensordg.swe_1d._l2_projection``).
    """
    leg = np.stack(
        [np.polynomial.legendre.legval(xi, np.eye(degree + 1)[k]) for k in range(degree + 1)],
        axis=-1)                                     # (nq, degree+1)
    c = coeff.detach().cpu().numpy()                  # (ncells, degree+1, 2)
    return np.einsum("qk,ckf->cqf", leg, c)


def _numerical_integrals(coeff: torch.Tensor, degree: int, x_centers: np.ndarray,
                         p: ref.ThackerParams, n_q: int = 5) -> dict:
    """Domain integrals of the DG state (h, hu) against the analytic bed.

    Gauss-Legendre quadrature with ``n_q`` points per cell; the integrands are
    degree <= 4 polynomials for p <= 2, so 5 points are exact.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_q)
    xi = nodes
    poly = _dg_polynomial(coeff, degree, xi)          # (ncells, n_q, 2)
    h_q = poly[:, :, 0]
    hu_q = poly[:, :, 1]
    u_q = np.where(np.abs(h_q) > 1e-300, hu_q / h_q, 0.0)
    d = 0.5 * (x_centers[1] - x_centers[0]) if len(x_centers) > 1 else 0.0
    d = float(np.diff(x_centers).mean()) / 2.0
    x_q = x_centers[:, None] + d * nodes[None, :]
    b_q = ref.bed(x_q, p)
    w = weights[None, :] * d

    ke = float(np.sum(w * 0.5 * h_q * u_q ** 2))
    pe = 0.5 * p.g * float(np.sum(w * h_q ** 2))
    bed_term = p.g * float(np.sum(w * h_q * b_q))
    e_std = ke + pe + bed_term
    e_spec = ke + p.g * float(np.sum(w * h_q * b_q)) + 0.5 * p.g * float(np.sum(w * b_q ** 2))
    return {
        "volume": float(np.sum(w * h_q)),
        "kinetic": ke,
        "energy_std": e_std,
        "energy_spec": e_spec,
    }


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def run_case(case: dict, ncells: int | None = None, degree: int | None = None,
             cfl: float | None = None, g: float | None = None,
             final_time: float | None = None, boundary: str = "exact_flux",
             verbose: bool = True) -> dict:
    """Run one configuration and return a results dict."""
    pr = dict(case["params"])
    if ncells is not None:
        pr["ncells"] = ncells
    if degree is not None:
        pr["degree"] = degree
    if cfl is not None:
        pr["cfl"] = cfl
    if g is not None:
        pr["g"] = g
    if final_time is not None:
        pr["final_time"] = final_time
    p = ref.ThackerParams(
        R=float(pr["R"]), g=float(pr["g"]), h0=float(pr["h0"]),
        amplitude=float(pr["amplitude"]), final_time=float(pr["final_time"]),
    )
    # `solve_swe_1d` has no gravity argument: the acceleration is the module
    # constant `tensordg.swe_1d.GRAVITY`.  Changing g here would silently change
    # the *reference* and the rim fluxes only, leaving the solver at 9.81 m/s^2
    # -- a meaningless comparison.  Fail loudly instead.
    if abs(p.g - SOLVER_GRAVITY) > 1e-12:
        raise ValueError(
            f"g = {p.g} cannot be exercised: tensordg.swe_1d.solve_swe_1d uses the "
            f"module constant GRAVITY = {SOLVER_GRAVITY} m/s^2 and exposes no "
            f"gravity argument.  The dimensionless g = 1 of the design spec would "
            f"need a solver change (out of scope for this verification mission).")
    n_cells = int(pr["ncells"])
    deg = int(pr["degree"])
    domain = (-p.R, p.R)

    def _init_h(x: torch.Tensor) -> torch.Tensor:
        h, _u, _e = ref.exact_solution(x.detach().cpu().numpy().astype(float), 0.0, p)
        return torch.as_tensor(h, dtype=x.dtype)

    def _init_u(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def _zb(x: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(ref.bed(x.detach().cpu().numpy().astype(float), p),
                               dtype=x.dtype)

    def _zb_slope(x: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(ref.bed_slope(x.detach().cpu().numpy().astype(float), p),
                               dtype=x.dtype)

    kwargs = dict(
        ncells=n_cells, degree=deg, final_time=p.final_time, domain=domain,
        cfl=float(pr["cfl"]), flux_kind=str(pr.get("flux", "hll")),
        limiter=pr.get("limiter"), rk_order=int(pr.get("rk_order", 3)),
        device="cpu", dtype=torch.float64, zb_slope=_zb_slope,
    )
    if boundary == "exact_flux":
        kwargs["bc_left_flux"] = lambda t: torch.as_tensor(
            ref.exact_boundary_flux(float(t), p, "left"), dtype=torch.float64)
        kwargs["bc_right_flux"] = lambda t: torch.as_tensor(
            ref.exact_boundary_flux(float(t), p, "right"), dtype=torch.float64)

    t_start = time.perf_counter()
    x, coeff, zb_faces, meta = solve_swe_1d(_init_h, _init_u, _zb, **kwargs)
    wall = time.perf_counter() - t_start

    if not meta.get("reached_final_time", False):
        raise RuntimeError(
            f"integrator did not reach final_time (t={meta.get('time_reached')})")

    xc = x.detach().cpu().numpy().astype(float)
    dx = float(np.diff(xc).mean())
    faces = np.concatenate([xc - dx / 2.0, [xc[-1] + dx / 2.0]])

    # --- DG state (cell averages) -----------------------------------------
    c = coeff.detach().cpu().numpy().astype(float)
    h_avg = c[:, 0, 0]
    hu_avg = c[:, 0, 1]
    u_avg = np.where(np.abs(h_avg) > 1e-300, hu_avg / h_avg, 0.0)

    # --- exact reference (cell averages) ----------------------------------
    ex = ref.exact_cell_averages(faces, p.final_time, p)
    ex0 = ref.exact_cell_averages(faces, 0.0, p)
    bed_avg = ex["bed"]                       # exact cell average of the bed
    zb_trap = 0.5 * (zb_faces[:, 0].numpy() + zb_faces[:, 1].numpy())
    eta_num = h_avg + bed_avg                 # correct: exact bed cell average
    eta_num_round1 = h_avg + zb_trap          # round-1 post-processing
    eta_ex = ex["eta"]
    u_ex = ex["u"]
    h_ex = ex["h"]

    # --- errors ------------------------------------------------------------
    err = {
        "eta_rel_l2": _rel_l2(eta_num, eta_ex, dx),
        "eta_rel_l2_round1_postproc": _rel_l2(eta_num_round1, eta_ex, dx),
        "eta_rms_over_max_round1": _rms_over_max(eta_num_round1, eta_ex),
        "eta_rms_over_max_correct": _rms_over_max(eta_num, eta_ex),
        "u_rel_l2": _rel_l2(u_avg, u_ex, dx),
        "h_rel_l2": _rel_l2(h_avg, h_ex, dx),
        "eta_max_abs": float(np.max(np.abs(eta_num - eta_ex))),
        "u_max_abs": float(np.max(np.abs(u_avg - u_ex))),
    }

    # --- mass balance ------------------------------------------------------
    num_int = _numerical_integrals(coeff, deg, xc, p)
    v_ex_t = ref.exact_integrals(faces, p.final_time, p)["volume"]
    v_ex_0 = ref.exact_integrals(faces, 0.0, p)["volume"]
    v_num_t = num_int["volume"]
    mass = {
        "volume_exact_t0": v_ex_0,
        "volume_exact_tT": v_ex_t,
        "volume_num_tT": v_num_t,
        "volume_rel_err_pct": abs(v_num_t - v_ex_t) / v_ex_t * 100.0,
        "volume_change_exact": v_ex_t - v_ex_0,
        "volume_change_num": v_num_t - v_ex_0,
        "volume_change_rel_err_pct": abs((v_num_t - v_ex_0) - (v_ex_t - v_ex_0))
        / max(abs(v_ex_t - v_ex_0), 1e-30) * 100.0,
    }

    # --- energy balance ----------------------------------------------------
    e_std_t = num_int["energy_std"]
    e_std_0 = ref.exact_integrals(faces, 0.0, p)["energy_std"]
    e_std_ex_t = ref.exact_integrals(faces, p.final_time, p)["energy_std"]
    tb = np.linspace(0.0, p.final_time, 4001)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    eflux = np.array([ref._eflux_at(float(t), p, "left") - ref._eflux_at(float(t), p, "right")
                      for t in tb])
    energy = {
        "energy_std_exact_t0": e_std_0,
        "energy_std_exact_tT": e_std_ex_t,
        "energy_std_num_tT": e_std_t,
        "energy_std_change_exact": e_std_ex_t - e_std_0,
        "energy_std_change_num": e_std_t - e_std_0,
        "energy_std_change_rel_err_pct": abs((e_std_t - e_std_0) - (e_std_ex_t - e_std_0))
        / max(abs(e_std_ex_t - e_std_0), 1e-30) * 100.0,
        "energy_std_boundary_flux_integral": float(trap(eflux, tb)),
        "energy_std_change_vs_flux_abs": abs((e_std_t - e_std_0) - float(trap(eflux, tb))),
        "energy_spec_num_tT": num_int["energy_spec"],
        "energy_spec_exact_tT": ref.exact_integrals(faces, p.final_time, p)["energy_spec"],
    }

    out = {
        "config": {
            "ncells": n_cells, "degree": deg, "cfl": float(pr["cfl"]),
            "g": p.g, "R": p.R, "h0": p.h0, "amplitude": p.amplitude,
            "final_time": p.final_time, "boundary": boundary,
            "flux": str(pr.get("flux", "hll")), "limiter": pr.get("limiter"),
            "rk_order": int(pr.get("rk_order", 3)), "omega": p.omega, "period": p.period,
        },
        "errors": err,
        "mass": mass,
        "energy": energy,
        "solver": {
            "steps": meta["steps"],
            "wall_time_s": wall,
            "exact_boundary_flux": meta.get("exact_boundary_flux"),
            "exact_bed_slope": meta.get("exact_bed_slope"),
            "hydrostatic_reconstruction": meta.get("hydrostatic_reconstruction"),
            "bed_representation": meta.get("bed_representation"),
            "reached_final_time": meta.get("reached_final_time"),
            "time_reached": meta.get("time_reached"),
        },
        "fields": {
            "x": xc.tolist(),
            "eta_num": eta_num.tolist(),
            "eta_exact": eta_ex.tolist(),
            "u_num": u_avg.tolist(),
            "u_exact": u_ex.tolist(),
        },
    }
    if verbose:
        print(f"  N={n_cells} P={deg} CFL={pr['cfl']} g={p.g} "
              f"eta_rel_l2={err['eta_rel_l2']*100:.6f}% "
              f"u_rel_l2={err['u_rel_l2']*100:.6f}% "
              f"h_rel_l2={err['h_rel_l2']*100:.6f}% "
              f"mass={mass['volume_rel_err_pct']:.3e}% "
              f"Ebal={energy['energy_std_change_rel_err_pct']:.3e}% "
              f"steps={meta['steps']} ({wall:.1f}s)")
    return out


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def make_figures(results: dict, out_dir: Path, sweep: dict | None = None) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    # --- 1. profiles -------------------------------------------------------
    f = results["fields"]
    x = np.asarray(f["x"])
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.0), sharex=True)
    ax = axes[0]
    ax.plot(x, f["eta_exact"], "k-", lw=2.2, label="exact (Thacker 1981)")
    ax.plot(x, f["eta_num"], "o", ms=3.2, mfc="none", mew=1.1, color="tab:red",
            label="TensorDG P2 DG (cell averages)")
    ax.set_ylabel(r"$\eta(x)$  [m]")
    ax.set_title(f"DG-SWE-THACKER-1D: free surface at t={results['config']['final_time']} s "
                 f"(N={results['config']['ncells']}, P={results['config']['degree']})")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    ax.text(0.02, 0.05, f"relative L2 error = {results['errors']['eta_rel_l2']*100:.6f} %",
            transform=ax.transAxes, bbox=dict(boxstyle="round", fc="wheat", alpha=0.6))

    ax = axes[1]
    ax.plot(x, f["u_exact"], "k-", lw=2.2, label="exact")
    ax.plot(x, f["u_num"], "o", ms=3.2, mfc="none", mew=1.1, color="tab:blue", label="TensorDG")
    ax.set_xlabel("x  [m]")
    ax.set_ylabel(r"$u(x)$  [m/s]")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    ax.text(0.02, 0.05, f"relative L2 error = {results['errors']['u_rel_l2']*100:.6f} %",
            transform=ax.transAxes, bbox=dict(boxstyle="round", fc="wheat", alpha=0.6))
    fig.tight_layout()
    p1 = out_dir / "fig_thacker_profiles.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    written.append(str(p1))

    # --- 2. reference certificate -----------------------------------------
    cert = results.get("certificate") or {}
    if cert:
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        labels, vals, colors = [], [], []
        for k, v in cert.get("certify_reference", {}).items():
            if k.startswith(("mass_residual", "momentum_residual", "identity")):
                labels.append(k.replace("_", " "))
                vals.append(max(float(v), 1e-18))
                colors.append("tab:green")
        for k, v in cert.get("certify_spec_literal_formula", {}).items():
            if "residual" in k:
                labels.append("spec-literal: " + k.replace("_", " "))
                vals.append(max(float(v), 1e-18))
                colors.append("tab:red")
        y = np.arange(len(labels))
        ax.barh(y, vals, color=colors)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("max |PDE residual|  (analytic, dimensionless)")
        ax.set_title("Reference certificate: certified solution vs. the design-spec formula")
        ax.axvline(1e-12, ls="--", color="k", lw=1)
        ax.text(1.3e-12, len(labels) * 0.02, "round-off", fontsize=8)
        fig.tight_layout()
        p2 = out_dir / "fig_reference_certificate.png"
        fig.savefig(p2, dpi=140)
        plt.close(fig)
        written.append(str(p2))

    # --- 3. convergence ----------------------------------------------------
    if sweep:
        rows = sweep.get("rows", [])
        if rows:
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
            for deg in sorted({r["config"]["degree"] for r in rows}):
                sel = sorted([r for r in rows if r["config"]["degree"] == deg],
                             key=lambda r: r["config"]["ncells"])
                ns = [r["config"]["ncells"] for r in sel]
                e_eta = [r["errors"]["eta_rel_l2"] * 100 for r in sel]
                e_u = [r["errors"]["u_rel_l2"] * 100 for r in sel]
                axes[0].loglog(ns, e_eta, "o-", label=f"P{deg}")
                axes[1].loglog(ns, e_u, "o-", label=f"P{deg}")
            for ax, ttl in zip(axes, [r"$\eta$ relative $L_2$ error [%]",
                                      r"$u$ relative $L_2$ error [%]"]):
                ax.axhline(3.0, ls="--", color="k", lw=1, label="3 % acceptance bar")
                ax.set_xlabel("cells N")
                ax.set_ylabel(ttl)
                ax.set_title(ttl)
                ax.grid(alpha=0.3, which="both")
                ax.legend(fontsize=8)
            fig.tight_layout()
            p3 = out_dir / "fig_thacker_convergence.png"
            fig.savefig(p3, dpi=140)
            plt.close(fig)
            written.append(str(p3))
    return written


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def build_verdict(case: dict, results: dict, cert: dict, tol: float,
                   artifacts: list[str], repro: str) -> dict:
    err = results["errors"]
    mass = results["mass"]
    energy = results["energy"]
    rel = {
        "eta_rel_l2": err["eta_rel_l2"],
        "u_rel_l2": err["u_rel_l2"],
        "h_rel_l2": err["h_rel_l2"],
        "mass_volume_rel_err": mass["volume_rel_err_pct"] / 100.0,
        "mass_balance_rel_err": mass["volume_change_rel_err_pct"] / 100.0,
        "energy_balance_rel_err": energy["energy_std_change_rel_err_pct"] / 100.0,
    }
    checks = {
        "eta_rel_l2": rel["eta_rel_l2"] <= tol,
        "u_rel_l2": rel["u_rel_l2"] <= tol,
        "h_rel_l2": rel["h_rel_l2"] <= tol,
        "mass_volume": rel["mass_volume_rel_err"] <= 1e-6,
        "mass_balance": rel["mass_balance_rel_err"] <= 1e-4,
        "energy_balance": rel["energy_balance_rel_err"] <= 1e-2,
    }
    return {
        "mission_id": 31374,
        "round": 2,
        "benchmark": case["code"],
        "verdict": "PASS" if all(checks.values()) else "FAIL",
        "ref": {
            "solution": case["reference"]["solution"],
            "omega": results["config"]["omega"],
            "period": results["config"]["period"],
            "certification": cert.get("certify_reference"),
            "spec_literal_formula_status": cert.get("certify_spec_literal_formula"),
        },
        "got": {
            "eta_rel_l2": rel["eta_rel_l2"],
            "u_rel_l2": rel["u_rel_l2"],
            "h_rel_l2": rel["h_rel_l2"],
            "mass_volume_rel_err": rel["mass_volume_rel_err"],
            "mass_balance_rel_err": rel["mass_balance_rel_err"],
            "energy_balance_rel_err": rel["energy_balance_rel_err"],
            "steps": results["solver"]["steps"],
            "wall_time_s": results["solver"]["wall_time_s"],
        },
        "rel_error": rel,
        "tolerance": {"rel_tol": tol, "quantity": case["tolerance"]["quantity"]},
        "checks": checks,
        "repro_cmd": repro,
        "artifacts": artifacts,
        "notes": case.get("notes", ""),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ncells", type=int, default=None)
    ap.add_argument("--degree", type=int, default=None)
    ap.add_argument("--cfl", type=float, default=None)
    ap.add_argument("--g", type=float, default=None)
    ap.add_argument("--final-time", type=float, default=None)
    ap.add_argument("--boundary", choices=["exact_flux", "transmissive"],
                    default="exact_flux")
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    case = DEFAULT_CASE
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("DG-SWE-THACKER-1D  (round 2, mission 31374)")
    print("=" * 74)

    # --- 1. reference certification ---------------------------------------
    p = _params(case)
    cert = {
        "certify_reference": ref.certify_reference(p),
        "certify_spec_literal_formula": ref.certify_spec_literal_formula(p),
        "certify_still_water_equilibrium": ref.certify_still_water_equilibrium(p),
    }
    cr = cert["certify_reference"]
    print("\n[1] reference certificate")
    print(f"    analytic PDE residuals : mass {cr['mass_residual_max_abs']:.3e}, "
          f"momentum {cr['momentum_residual_max_abs']:.3e}")
    print(f"    agreement with tensordg.swe_exact : "
          f"{max(v for k, v in cr.items() if k.startswith('repo_max_abs_diff')):.3e}")
    print(f"    spec-literal formula residuals : "
          f"{max(cert['certify_spec_literal_formula'].values()):.3e}  (=> NOT a solution)")
    print(f"    spec 'still water' residual : "
          f"{cert['certify_still_water_equilibrium']['momentum_residual_max_abs']:.3e} "
          f"(=> equilibrium, cannot oscillate)")

    # --- 2. numerical run --------------------------------------------------
    print("\n[2] DG run")
    results = run_case(case, ncells=args.ncells, degree=args.degree, cfl=args.cfl,
                       g=args.g, final_time=args.final_time, boundary=args.boundary)
    results["certificate"] = cert

    # --- 3. figures --------------------------------------------------------
    artifacts = []
    if not args.no_figures:
        fig_dir = out_dir / "figures"
        artifacts = make_figures(results, fig_dir)
        print(f"\n[3] figures: {len(artifacts)}")

    def _rel(path) -> str:
        try:
            return str(Path(path).resolve().relative_to(REPO))
        except ValueError:
            return str(path)

    artifacts = [_rel(a) for a in artifacts]
    for extra in (out_dir / "results_sweep.json", out_dir / "figures" / "fig_thacker_convergence.png"):
        if extra.exists():
            artifacts.append(_rel(extra))

    # --- 4. results / verdict ---------------------------------------------
    tol = float(case["tolerance"]["rel_tol"])
    repro = ("PYTHONPATH=. python3 benchmarks/DG-SWE-THACKER-1D/run.py  "
             f"# N={results['config']['ncells']} P={results['config']['degree']} "
             f"g={results['config']['g']} t={results['config']['final_time']}")
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(results, indent=2, default=float))
    artifacts.append(_rel(res_path))

    verdict = build_verdict(case, results, cert, tol, artifacts, repro)
    verdict["round1_comparison"] = {
        "round1_eta_rms_over_max_pct": results["errors"]["eta_rms_over_max_round1"] * 100.0,
        "round1_eta_rms_over_max_pct_correct_bed": results["errors"]["eta_rms_over_max_correct"] * 100.0,
        "comment": ("round 1 used (zb_L+zb_R)/2 for the bed cell average, which for a "
                    "curved bed biases eta by (2/3) h0 d^2/R^2 per cell; with the exact "
                    "bed cell average the reported free-surface error changes."),
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2, default=float))

    print("\n[4] verdict")
    v = verdict["verdict"]
    for k, ok in verdict["checks"].items():
        print(f"    {k:22s} {'PASS' if ok else 'FAIL'}")
    print(f"    OVERALL: {v}")
    print(f"    -> {out_dir/'verdict.json'}")
    print(f"    -> {out_dir/'results.json'}")
    return 0 if v == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
