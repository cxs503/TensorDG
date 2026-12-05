#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ADVECT-3D-SEPARABLE.

3D periodic linear advection with a separable trigonometric profile.

    u_t + (1, 0.5, 0.25).grad(u) = 0   on the periodic unit cube,
    u0 = 1 + sin(2*pi*x)*sin(2*pi*y)*sin(2*pi*z).

The exact solution is the rigidly translated profile
u(x,y,z,t) = 1 + sin(2*pi*(x-t))*sin(2*pi*(y-0.5*t))*sin(2*pi*(z-0.25*t)),
available in closed form at every time (LeVeque 2002 Ch. 19). At T=1 the
shift (1, 0.5, 0.25) is NOT an integer period, so u(T) != u0 and the L2
error is a genuine accuracy measure.

Gates (predeclared in case.json):
  * relative L2 error at T=1, primary config P2 on 32^3 cells  <= 0.03
  * max relative global mass drift over T=1 (all 6 runs)      <= 0.03
  * EOC of the P2 ladder on the finest pair (16 -> 32) within 15% of 3.0

Reuses the existing TensorDG capability (tensordg.solve_advection_3d /
error_3d / mass_3d); no new solver is introduced.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-3D-SEPARABLE/run.py
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-3D-SEPARABLE/run.py --figures-only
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

from tensordg import error_3d, mass_3d, solve_advection_3d  # noqa: E402


def _legendre_values(points: np.ndarray, degree: int) -> np.ndarray:
    """Unnormalised Legendre values P_k(points) for k = 0..degree."""
    values = []
    for k in range(degree + 1):
        polynomial = np.zeros(k + 1)
        polynomial[-1] = 1.0
        values.append(np.polynomial.legendre.legval(points, polynomial))
    return np.stack(values, axis=-1)


def _slice_field(coeff: torch.Tensor, z_fixed: float, npts: int = 161):
    """Evaluate u(x, y, z_fixed) on a uniform (npts, npts) grid in [0,1]^2."""
    values = coeff.detach().cpu().numpy()
    nx, ny, nz, nk, nl, nm = values.shape
    x = (np.arange(npts) + 0.5) / npts
    y = (np.arange(npts) + 0.5) / npts
    xx, yy = np.meshgrid(x, y)
    ix = np.minimum((xx * nx).astype(int), nx - 1)
    iy = np.minimum((yy * ny).astype(int), ny - 1)
    iz = min(int(z_fixed * nz), nz - 1)
    xi = 2.0 * (xx * nx - ix) - 1.0
    eta = 2.0 * (yy * ny - iy) - 1.0
    zeta = 2.0 * (z_fixed * nz - iz) - 1.0
    phi_x = _legendre_values(xi.ravel(), nk - 1)
    phi_y = _legendre_values(eta.ravel(), nl - 1)
    phi_z = _legendre_values(np.array([zeta]), nm - 1)[0]
    c = values[ix.ravel(), iy.ravel(), iz]
    num = np.einsum("nklm,nk->nlm", c, phi_x)
    num = np.einsum("nlm,nl->nm", num, phi_y)
    num = np.einsum("nm,m->n", num, phi_z)
    return xx, yy, num.reshape(xx.shape)


def _centerline(coeff: torch.Tensor, fixed_y: float, fixed_z: float,
                points: int = 401) -> tuple[np.ndarray, np.ndarray]:
    """Sample u(x, fixed_y, fixed_z) along the x axis."""
    values = coeff.detach().cpu().numpy()
    nx, ny, nz, nk, nl, nm = values.shape
    x = np.linspace(0.0, 1.0, points)
    ix = np.minimum((x * nx).astype(int), nx - 1)
    iy = min(int(fixed_y * ny), ny - 1)
    iz = min(int(fixed_z * nz), nz - 1)
    xi = 2.0 * (x * nx - ix) - 1.0
    eta = 2.0 * (fixed_y * ny - iy) - 1.0
    zeta = 2.0 * (fixed_z * nz - iz) - 1.0
    phi_x = _legendre_values(xi, nk - 1)
    phi_y = _legendre_values(np.array([eta]), nl - 1)[0]
    phi_z = _legendre_values(np.array([zeta]), nm - 1)[0]
    c = values[ix, iy, iz]
    num = np.einsum("nklm,nk->nlm", c, phi_x)
    num = np.einsum("nlm,l->nm", num, phi_y)
    num = np.einsum("nm,m->n", num, phi_z)
    return x, num


def exact_3d(x, y, z, t: float, velocity) -> np.ndarray:
    """Closed-form exact solution (broadcastable coordinates)."""
    ax, ay, az = velocity
    return (1.0
            + np.sin(2.0 * math.pi * (x - ax * t))
            * np.sin(2.0 * math.pi * (y - ay * t))
            * np.sin(2.0 * math.pi * (z - az * t)))


def _eoc(err_coarse: float, err_fine: float) -> float:
    return math.log2(err_coarse / err_fine)


def _write_figures_and_verdict(case, p, velocity, final_time, cfl,
                               degrees, ncells_list, ladder, eoc, primary,
                               primary_coeff, runs_dir) -> str:
    """Figures (from the primary P2 n=32 state) + verdict.json; returns verdict."""
    rel_tol = case["tolerance"]["rel_tol"]
    eoc_ref = case["ref"][2]["value"]
    eoc_band = 0.15  # predeclared in case.json gates.eoc.rule
    l2_pass = primary["relative_l2"] <= rel_tol
    max_drift = max(e["mass_drift_rel"] for d in degrees for e in ladder[d])
    mass_pass = max_drift <= rel_tol
    eoc_fine = eoc[2]["fine_pair"]
    eoc_rel_err = abs(eoc_fine - eoc_ref) / abs(eoc_ref)
    eoc_pass = eoc_rel_err <= eoc_band
    verdict = "PASS" if (l2_pass and mass_pass and eoc_pass) else "FAIL"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xx, yy, num_slice = _slice_field(primary_coeff, z_fixed=0.5)
    exact_slice = exact_3d(xx, yy, np.full_like(xx, 0.5), final_time, velocity)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    vmax = max(np.abs(num_slice).max(), np.abs(exact_slice).max())
    for ax, field, label in (
        (axes[0], num_slice, "numerical (DG P2, 32^3)"),
        (axes[1], exact_slice, "exact closed form"),
        (axes[2], num_slice - exact_slice, "difference"),
    ):
        if label == "difference":
            im = ax.contourf(xx, yy, field, levels=20, cmap="RdBu_r",
                             vmin=-vmax / 20, vmax=vmax / 20)
        else:
            im = ax.contourf(xx, yy, field, levels=20, cmap="viridis",
                             vmin=-vmax, vmax=vmax)
        ax.set_title(f"z = 0.5 slice, T = 1: {label}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("DG-ADVECT-3D-SEPARABLE | P2, 32^3 cells, v=(1, 0.5, 0.25), T=1")
    fig.tight_layout()
    fig.savefig(runs_dir / "slice_T1.png", dpi=80)
    plt.close(fig)

    xline, num_line = _centerline(primary_coeff, fixed_y=0.5, fixed_z=0.5)
    exact_line = exact_3d(xline, np.full_like(xline, 0.5),
                          np.full_like(xline, 0.5), final_time, velocity)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(xline, num_line, lw=2.0, label="numerical (DG P2, 32^3)")
    ax.plot(xline, exact_line, "--", lw=1.6, label="exact closed form")
    ax.set_title("Centerline u(x, 0.5, 0.5) at T = 1")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(runs_dir / "centerline_T1.png", dpi=80)
    plt.close(fig)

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
    ax.set_title("Convergence ladder, v=(1, 0.5, 0.25), RK4, cfl=0.08")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(runs_dir / "convergence.png", dpi=80)
    plt.close(fig)

    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": {
            "relative_l2_error_at_T1_P2_n32": 0.0,
            "max_relative_mass_drift_over_T1": 0.0,
            "eoc_P2_fine_pair_16_to_32": eoc_ref,
        },
        "got": {
            "relative_l2_error_at_T1_P2_n32": primary["relative_l2"],
            "max_relative_mass_drift_over_T1": max_drift,
            "eoc_P2_fine_pair_16_to_32": eoc_fine,
        },
        "rel_error": {
            "relative_l2_error_at_T1_P2_n32": primary["relative_l2"],
            "max_relative_mass_drift_over_T1": max_drift,
            "eoc_P2_fine_pair_16_to_32": eoc_rel_err,
        },
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": "relative L2 error vs exact solution at T=1"},
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ADVECT-3D-SEPARABLE/run.py",
        "artifacts": [
            "benchmarks/DG-ADVECT-3D-SEPARABLE/case.json",
            "benchmarks/DG-ADVECT-3D-SEPARABLE/run.py",
            "benchmarks/DG-ADVECT-3D-SEPARABLE/runs/results.json",
            "benchmarks/DG-ADVECT-3D-SEPARABLE/runs/primary_coeff.pt",
            "benchmarks/DG-ADVECT-3D-SEPARABLE/runs/slice_T1.png",
            "benchmarks/DG-ADVECT-3D-SEPARABLE/runs/centerline_T1.png",
            "benchmarks/DG-ADVECT-3D-SEPARABLE/runs/convergence.png",
        ],
        "notes": (
            "3D separable periodic advection, closed-form exact solution "
            "(LeVeque 2002 Ch.19); at T=1 the shift (1,0.5,0.25) is not an "
            "integer period, so the L2 error is a genuine accuracy measure. "
            f"Primary config P2 32^3: relL2={primary['relative_l2']:.6e} "
            f"(gate <= {rel_tol:g}) -> {'PASS' if l2_pass else 'FAIL'}. "
            f"Max mass drift over all 6 runs = {max_drift:.3e} (gate <= "
            f"{rel_tol:g}) -> {'PASS' if mass_pass else 'FAIL'}; analytic "
            f"mass = 1.0, measured mass_T = {primary['mass_T']:.15f}. "
            f"EOC P2 finest pair = {eoc_fine:.4f} vs design 3.0 "
            f"(predeclared band +/-15%) -> {'PASS' if eoc_pass else 'FAIL'}. "
            f"EOC P1 = {eoc[1]['fine_pair']:.4f} vs design 2.0 (diagnostic). "
            f"exact_l2 = {primary['exact_l2']:.12f} matches analytic "
            f"sqrt(1.125) = {math.sqrt(1.125):.12f}. RK4, cfl=0.08, "
            f"steps(P2 n=32) = {primary['steps']}, dt = {primary['dt']:.6e}."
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

    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if figures_only:
        # Regenerate figures/verdict from the checkpointed primary state
        # (no re-solve); results.json must exist from a previous full run.
        primary_coeff = torch.load(runs_dir / "primary_coeff.pt",
                                   weights_only=True)
        results = json.loads((runs_dir / "results.json").read_text(encoding="utf-8"))
        ladder = {int(k): v for k, v in results["ladder"].items()}
        eoc = {int(k): v for k, v in results["eoc"].items()}
        primary = ladder[2][-1]
        verdict = _write_figures_and_verdict(
            case, p, velocity, final_time, cfl, degrees, ncells_list,
            ladder, eoc, primary, primary_coeff, runs_dir)
        print(f"verdict={verdict} (figures-only)")
        return 0 if verdict == "PASS" else 1

    # --- convergence ladder: degree x ncells ------------------------------
    ladder: dict[int, list[dict]] = {d: [] for d in degrees}
    primary_coeff = None
    for degree in degrees:
        for n in ncells_list:
            t0 = time.perf_counter()
            x, y, z, coeff, meta = solve_advection_3d(
                ncells=n, degree=degree, final_time=final_time,
                velocity=velocity, cfl=cfl, device=device,
            )
            _, _, _, coeff0, _ = solve_advection_3d(
                ncells=n, degree=degree, final_time=0.0,
                velocity=velocity, cfl=cfl, device=device,
            )
            metrics = error_3d(x, y, z, coeff, final_time, velocity)
            mass_0 = mass_3d(coeff0)
            mass_T = mass_3d(coeff)
            drift_abs = abs(mass_T - mass_0)
            drift_rel = drift_abs / abs(mass_0) if mass_0 else (
                0.0 if drift_abs == 0.0 else math.inf)
            if degree == 2 and n == ncells_list[-1]:
                primary_coeff = coeff
            entry = {
                "degree": degree, "ncells": n,
                "relative_l2": metrics["relative_l2"],
                "absolute_l2": metrics["absolute_l2"],
                "exact_l2": metrics["exact_l2"],
                "mass_0": mass_0, "mass_T": mass_T,
                "mass_drift_abs": drift_abs, "mass_drift_rel": drift_rel,
                "steps": meta["steps"], "dt": meta["dt"],
                "wall_seconds": time.perf_counter() - t0,
            }
            ladder[degree].append(entry)
            print(f"P{degree} n={n:3d}: relL2={entry['relative_l2']:.6e} "
                  f"massDrift={drift_rel:.3e} steps={meta['steps']} "
                  f"({entry['wall_seconds']:.1f}s)", flush=True)

    torch.save(primary_coeff, runs_dir / "primary_coeff.pt")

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

    # --- results.json (metrics only; figures/verdict written below) --------
    primary = ladder[2][-1]
    max_drift = max(e["mass_drift_rel"] for d in degrees for e in ladder[d])
    eoc_fine = eoc[2]["fine_pair"]
    results = {
        "code": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "params": p,
        "velocity": list(velocity),
        "final_time": final_time,
        "ladder": ladder,
        "eoc": eoc,
        "got": {
            "relative_l2_error_at_T1_P2_n32": primary["relative_l2"],
            "max_relative_mass_drift_over_T1": max_drift,
            "eoc_P2_fine_pair_16_to_32": eoc_fine,
        },
        "ref": {
            "relative_l2_error_at_T1_P2_n32": 0.0,
            "max_relative_mass_drift_over_T1": 0.0,
            "eoc_P2_fine_pair_16_to_32": case["ref"][2]["value"],
        },
        "rel_error": {
            "relative_l2_error_at_T1_P2_n32": primary["relative_l2"],
            "max_relative_mass_drift_over_T1": max_drift,
            "eoc_P2_fine_pair_16_to_32": abs(eoc_fine - case["ref"][2]["value"])
            / abs(case["ref"][2]["value"]),
        },
        "tolerance": {"rel_tol": case["tolerance"]["rel_tol"],
                      "quantity": "relative L2 error vs exact solution at T=1"},
    }
    (runs_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    # --- figures + verdict --------------------------------------------------
    verdict = _write_figures_and_verdict(
        case, p, velocity, final_time, cfl, degrees, ncells_list,
        ladder, eoc, primary, primary_coeff, runs_dir)
    results["gates"] = {
        "rel_l2": primary["relative_l2"] <= case["tolerance"]["rel_tol"],
        "mass_drift": max_drift <= case["tolerance"]["rel_tol"],
        "eoc": results["rel_error"]["eoc_P2_fine_pair_16_to_32"] <= 0.15,
    }
    results["verdict"] = verdict
    (runs_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    print(f"verdict={verdict}", flush=True)
    print(f"results: {runs_dir}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(figures_only="--figures-only" in sys.argv[1:]))
