#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ADVECT-3D-COSBELL.

3D periodic linear advection of a NON-separable, compact-support cosine bell
(LeVeque C1 profile) on the periodic unit cube:

    u_t + (1, 0.5, 0.25).grad(u) = 0,
    u0(x,y,z) = 0.5*(1 + cos(pi*r/R))  for r <= R,  else 0,
    r = periodic distance to the centre (0.5, 0.5, 0.5),  R = 0.15.

The exact solution is the rigidly translated bell
u(x,y,z,t) = bell(x - a_x t, y - a_y t, z - a_z t)  (periodic/torus distance),
available in closed form at every time (LeVeque 2002 Ch. 19). At T=1 the
centre is (0.5, 0.0, 0.75) mod 1, so the bell crosses the y=0/1 periodic
boundary and u(T) != u0; the L2 error is a genuine accuracy measure.

Gates (predeclared in case.json):
  * relative L2 error at T=1, primary config P2 on 32^3 cells  <= 0.03
  * max relative global mass drift over T=1 (all 6 runs)      <= 0.03

The profile is C1 (second derivative jumps at r=R), so the convergence order
is regularity-limited; the EOC is reported as a diagnostic, not a hard gate.

Reuses the existing TensorDG capability (tensordg.advection_3d:
solve_advection_3d / error_3d / mass_3d); no new solver is introduced.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-3D-COSBELL/run.py
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-3D-COSBELL/run.py --figures-only

The full 6-config ladder is ~90 min single-core (P2 32^3 dominates); run it
on the compute cluster, not on a <10 min local shell.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root

from tensordg.advection_3d import (  # noqa: E402
    error_3d, mass_3d, solve_advection_3d,
)


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------
def make_cosine_bell(center, R):
    """Return the periodic (torus) cosine-bell callable on the unit cube."""
    cx, cy, cz = (float(v) for v in center)

    def bell(x, y, z):
        dx = torch.abs(x - cx); dx = torch.minimum(dx, 1.0 - dx)
        dy = torch.abs(y - cy); dy = torch.minimum(dy, 1.0 - dy)
        dz = torch.abs(z - cz); dz = torch.minimum(dz, 1.0 - dz)
        r = torch.sqrt(dx * dx + dy * dy + dz * dz)
        return torch.where(r <= R, 0.5 * (1.0 + torch.cos(math.pi * r / R)),
                           torch.zeros_like(r))
    return bell


def bell_mass_analytic(R: float) -> float:
    """Analytic integral of the 3D cosine bell over the unit cube.

    u(r) = 0.5(1 + cos(pi r / R)) for r <= R. Integrating in spherical
    coordinates:  M = 4*pi*int_0^R 0.5(1+cos(pi r/R)) r^2 dr
                  = (2*pi/3 - 4/pi) * R^3.
    """
    return (2.0 * math.pi / 3.0 - 4.0 / math.pi) * R ** 3


# ---------------------------------------------------------------------------
# DG field evaluation (for figures)
# ---------------------------------------------------------------------------
def _legendre_values(points: np.ndarray, degree: int) -> np.ndarray:
    """Unnormalised Legendre values P_k(points) for k = 0..degree."""
    values = []
    for k in range(degree + 1):
        polynomial = np.zeros(k + 1)
        polynomial[-1] = 1.0
        values.append(np.polynomial.legendre.legval(points, polynomial))
    return np.stack(values, axis=-1)


def _eval_field(coeff: torch.Tensor, xs, ys, zs) -> np.ndarray:
    """Evaluate the DG modal field at arbitrary physical points (xs, ys, zs)."""
    values = coeff.detach().cpu().numpy()
    nx, ny, nz, nk, nl, nm = values.shape
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    zs = np.asarray(zs, dtype=float)
    ix = np.minimum((xs * nx).astype(int), nx - 1)
    iy = np.minimum((ys * ny).astype(int), ny - 1)
    iz = np.minimum((zs * nz).astype(int), nz - 1)
    xi = 2.0 * (xs * nx - ix) - 1.0
    eta = 2.0 * (ys * ny - iy) - 1.0
    zeta = 2.0 * (zs * nz - iz) - 1.0
    phi_x = _legendre_values(xi, nk - 1)
    phi_y = _legendre_values(eta, nl - 1)
    phi_z = _legendre_values(zeta, nm - 1)
    c = values[ix, iy, iz]
    num = np.einsum("nklm,nk->nlm", c, phi_x)
    num = np.einsum("nlm,nl->nm", num, phi_y)
    num = np.einsum("nm,nm->n", num, phi_z)
    return num


def _eoc(err_coarse: float, err_fine: float) -> float:
    return math.log2(err_coarse / err_fine)


# ---------------------------------------------------------------------------
# Figures + verdict
# ---------------------------------------------------------------------------
def _write_figures_and_verdict(case, velocity, final_time, bell,
                               degrees, ncells_list, ladder, eoc, primary,
                               primary_coeff, runs_dir) -> str:
    rel_tol = case["tolerance"]["rel_tol"]
    mass_analytic = bell_mass_analytic(case["params"]["R"])
    l2_pass = primary["relative_l2"] <= rel_tol
    max_drift = max(e["mass_drift_rel"] for d in degrees for e in ladder[d])
    mass_pass = max_drift <= rel_tol
    verdict = "PASS" if (l2_pass and mass_pass) else "FAIL"

    fig_paths = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # --- slice through the T=1 bell centre (z = 0.75, x-y plane) -------
        # At T=1 the centre is (0.5, 0.0, 0.75); the bell wraps across y=0/1.
        z_fixed = 0.75
        npts = 161
        xg = (np.arange(npts) + 0.5) / npts
        X, Y = np.meshgrid(xg, xg)
        num_slice = _eval_field(primary_coeff, X.ravel(), Y.ravel(),
                                np.full(X.size, z_fixed)).reshape(X.shape)
        exact_slice = bell(torch.as_tensor(X, dtype=torch.float64),
                           torch.as_tensor(Y, dtype=torch.float64),
                           torch.as_tensor(np.full_like(X, z_fixed),
                                           dtype=torch.float64)).numpy()
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        vmax = max(np.abs(num_slice).max(), np.abs(exact_slice).max())
        for ax, field, label in (
            (axes[0], num_slice, "numerical (DG P2, 32^3)"),
            (axes[1], exact_slice, "exact closed form"),
            (axes[2], num_slice - exact_slice, "difference"),
        ):
            if label == "difference":
                im = ax.contourf(X, Y, field, levels=20, cmap="RdBu_r",
                                 vmin=-vmax / 20, vmax=vmax / 20)
            else:
                im = ax.contourf(X, Y, field, levels=20, cmap="viridis",
                                 vmin=-vmax, vmax=vmax)
            ax.set_title(f"z = {z_fixed} slice, T = 1: {label}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, shrink=0.85)
        fig.suptitle("DG-ADVECT-3D-COSBELL | P2, 32^3 cells, "
                     "v=(1, 0.5, 0.25), T=1 (bell wraps y=0/1)")
        fig.tight_layout()
        p = runs_dir / "slice_T1.png"
        fig.savefig(p, dpi=80)
        plt.close(fig)
        fig_paths.append(str(p))

        # --- centerline u(x, 0.0, 0.75): clean 1D cosine bell in x --------
        xline = np.linspace(0.0, 1.0, 401)
        num_line = _eval_field(primary_coeff, xline,
                                np.full_like(xline, 0.0),
                                np.full_like(xline, z_fixed))
        exact_line = bell(torch.as_tensor(xline, dtype=torch.float64),
                          torch.as_tensor(np.full_like(xline, 0.0),
                                          dtype=torch.float64),
                          torch.as_tensor(np.full_like(xline, z_fixed),
                                          dtype=torch.float64)).numpy()
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        ax.plot(xline, num_line, lw=2.0, label="numerical (DG P2, 32^3)")
        ax.plot(xline, exact_line, "--", lw=1.6, label="exact closed form")
        ax.set_title("Centerline u(x, 0.0, 0.75) at T = 1")
        ax.set_xlabel("x")
        ax.set_ylabel("u")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = runs_dir / "centerline_T1.png"
        fig.savefig(p, dpi=80)
        plt.close(fig)
        fig_paths.append(str(p))

        # --- convergence ladder -------------------------------------------
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        for degree, color in zip(degrees, ("tab:blue", "tab:red")):
            errs = [e["relative_l2"] for e in ladder[degree]]
            ax.loglog(ncells_list, errs, "o-", color=color,
                      label=f"P{degree} (measured)")
            h = 1.0 / np.array(ncells_list)
            scale = errs[-1] / h[-1] ** (degree + 1)
            ax.loglog(ncells_list, scale * h ** (degree + 1), ":", color=color,
                      label=f"P{degree} design order {degree + 1}")
        ax.set_xlabel("cells per axis (h = 1/n)")
        ax.set_ylabel("relative L2 error at T = 1")
        ax.set_title("Convergence ladder, v=(1, 0.5, 0.25), RK4, cfl=0.08\n"
                    "(C1 profile: order is regularity-limited)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        p = runs_dir / "convergence.png"
        fig.savefig(p, dpi=80)
        plt.close(fig)
        fig_paths.append(str(p))
    except Exception as exc:  # figures are secondary; never fail the run
        print(f"WARNING: figure generation failed: {exc!r}", flush=True)

    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": {
            "relative_l2_error_at_T1_P2_n32": 0.0,
            "max_relative_mass_drift_over_T1": 0.0,
        },
        "got": {
            "relative_l2_error_at_T1_P2_n32": primary["relative_l2"],
            "max_relative_mass_drift_over_T1": max_drift,
        },
        "rel_error": {
            "relative_l2_error_at_T1_P2_n32": primary["relative_l2"],
            "max_relative_mass_drift_over_T1": max_drift,
        },
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": "relative L2 error vs exact solution at T=1"},
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ADVECT-3D-COSBELL/run.py",
        "artifacts": [
            "benchmarks/DG-ADVECT-3D-COSBELL/case.json",
            "benchmarks/DG-ADVECT-3D-COSBELL/run.py",
            "benchmarks/DG-ADVECT-3D-COSBELL/runs/results.json",
            "benchmarks/DG-ADVECT-3D-COSBELL/runs/primary_coeff.pt",
            "benchmarks/DG-ADVECT-3D-COSBELL/runs/slice_T1.png",
            "benchmarks/DG-ADVECT-3D-COSBELL/runs/centerline_T1.png",
            "benchmarks/DG-ADVECT-3D-COSBELL/runs/convergence.png",
        ],
        "notes": (
            "3D NON-separable periodic advection of a compact-support cosine "
            "bell (LeVeque C1), closed-form exact solution (LeVeque 2002 "
            "Ch.19); at T=1 the bell centre is (0.5,0.0,0.75) mod 1 and the "
            "bell crosses the y=0/1 periodic boundary, so the L2 error is a "
            f"genuine accuracy measure. Primary config P2 32^3: "
            f"relL2={primary['relative_l2']:.6e} (gate <= {rel_tol:g}) -> "
            f"{'PASS' if l2_pass else 'FAIL'}. Max mass drift over all 6 runs "
            f"= {max_drift:.3e} (gate <= {rel_tol:g}) -> "
            f"{'PASS' if mass_pass else 'FAIL'}; analytic bell mass = "
            f"{mass_analytic:.12e}, measured mass_T = "
            f"{primary['mass_T']:.12e}. EOC P2 finest pair (16->32) = "
            f"{eoc[2]['fine_pair']:.4f}, P1 = {eoc[1]['fine_pair']:.4f} "
            "(diagnostic; the C1 profile limits the order, so no hard EOC "
            f"gate). exact_l2 = {primary['exact_l2']:.12e}. RK4, cfl=0.08, "
            f"steps(P2 n=32) = {primary['steps']}, dt = "
            f"{primary['dt']:.6e}."
        ),
    }
    (CASE_DIR / "verdict.json").write_text(
        json.dumps(verdict_doc, indent=2), encoding="utf-8")
    return verdict


def main(figures_only: bool = False) -> int:
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    velocity = tuple(p["velocity"])
    degrees = list(p["degree"])
    ncells_list = list(p["ncells"])
    final_time = p["final_time"]
    cfl = p["cfl"]
    device = p.get("device", "cpu")
    bell = make_cosine_bell(p["center"], p["R"])
    mass_analytic = bell_mass_analytic(p["R"])

    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if figures_only:
        primary_coeff = torch.load(runs_dir / "primary_coeff.pt",
                                   weights_only=True)
        results = json.loads((runs_dir / "results.json").read_text(encoding="utf-8"))
        ladder = {int(k): v for k, v in results["ladder"].items()}
        eoc = {int(k): v for k, v in results["eoc"].items()}
        primary = ladder[2][-1]
        verdict = _write_figures_and_verdict(
            case, velocity, final_time, bell, degrees, ncells_list,
            ladder, eoc, primary, primary_coeff, runs_dir)
        print(f"verdict={verdict} (figures-only)", flush=True)
        return 0 if verdict == "PASS" else 1

    # --- convergence ladder: degree x ncells ------------------------------
    # Order the configs longest-first so the primary (P2 32^3) and the other
    # long runs complete before any wall-clock budget is exhausted; results are
    # written incrementally so a partial run still yields the primary gate.
    order = sorted(
        [(d, n) for d in degrees for n in ncells_list],
        key=lambda dn: (-(dn[0] + 1), -dn[1]),
    )
    ladder: dict[int, list[dict]] = {d: [] for d in degrees}
    primary_coeff = None
    for degree, n in order:
        t0 = time.perf_counter()
        x, y, z, coeff, meta = solve_advection_3d(
            ncells=n, degree=degree, final_time=final_time,
            velocity=velocity, cfl=cfl, device=device, initial=bell)
        metrics = error_3d(x, y, z, coeff, final_time, velocity, initial=bell)
        mass_T = mass_3d(coeff)
        drift_abs = abs(mass_T - mass_analytic)
        drift_rel = drift_abs / abs(mass_analytic)
        if degree == 2 and n == ncells_list[-1]:
            primary_coeff = coeff
            torch.save(coeff, runs_dir / "primary_coeff.pt")
        entry = {
            "degree": degree, "ncells": n,
            "relative_l2": metrics["relative_l2"],
            "absolute_l2": metrics["absolute_l2"],
            "exact_l2": metrics["exact_l2"],
            "mass_T": mass_T,
            "mass_drift_abs": drift_abs, "mass_drift_rel": drift_rel,
            "steps": meta["steps"], "dt": meta["dt"],
            "wall_seconds": time.perf_counter() - t0,
        }
        ladder[degree].append(entry)
        # keep each degree's list ordered by ncells for EOC
        ladder[degree].sort(key=lambda e: e["ncells"])
        # incremental results.json (survives a mid-run kill)
        _dump_results(case, ladder, runs_dir, eoc=None)
        print(f"P{degree} n={n:3d}: relL2={entry['relative_l2']:.6e} "
              f"massDrift={drift_rel:.3e} steps={meta['steps']} "
              f"({entry['wall_seconds']:.1f}s)", flush=True)

    # --- EOC per degree ----------------------------------------------------
    eoc: dict[int, dict[str, float]] = {}
    for degree in degrees:
        errs = [e["relative_l2"] for e in ladder[degree]]
        eoc[degree] = {
            "coarse_pair": _eoc(errs[0], errs[1]),
            "fine_pair": _eoc(errs[1], errs[2]),
        }
        print(f"EOC P{degree}: coarse={eoc[degree]['coarse_pair']:.4f} "
              f"fine={eoc[degree]['fine_pair']:.4f}", flush=True)

    primary = ladder[2][-1]
    _dump_results(case, ladder, runs_dir, eoc=eoc)

    verdict = _write_figures_and_verdict(
        case, velocity, final_time, bell, degrees, ncells_list,
        ladder, eoc, primary, primary_coeff, runs_dir)
    print(f"verdict={verdict}", flush=True)
    return 0 if verdict == "PASS" else 1


def _dump_results(case, ladder, runs_dir, eoc) -> None:
    doc = {
        "code": case["code"],
        "mass_analytic": bell_mass_analytic(case["params"]["R"]),
        "ladder": {str(d): ladder[d] for d in ladder},
        "eoc": ({str(d): eoc[d] for d in eoc} if eoc else None),
    }
    (runs_dir / "results.json").write_text(
        json.dumps(doc, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main(figures_only="--figures-only" in sys.argv))
