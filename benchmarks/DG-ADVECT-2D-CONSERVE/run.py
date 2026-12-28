#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ADVECT-2D-CONSERVE.

2D constant-velocity linear advection on the periodic unit square,

    u_t + (1,1).grad(u) = 0,   u0(x,y) = sin(2*pi*x) * sin(2*pi*y),

with modal DG (Legendre, upwind flux, RK4).  Over one full translation
period T = 1 the velocity (1,1) shifts the field by exactly one period in
each direction, so the exact solution satisfies u(T) = u0 (LeVeque 2002,
Ch. 12/19).  The total mass integral is an invariant of the PDE on the
periodic domain.

Quantities checked against case.json refs:
  * mass_error   = |M(T) - M(0)| / M_abs,   ref 0.0   (gate, rel_tol 1e-10)
  * L2_rel_err   = ||u(T) - u(0)||_2 / ||u(0)||_2, ref 0.0 (diagnostic)
  * mass_error_literal for the companion mean-1 profile 1+sin*sin:
    |M(T) - M(0)| / |M(0)|, ref 0.0 (reproduces the spec formula verbatim)

Normalisation note: the spec defines mass_error relative to |integral(u0)|,
which is exactly zero for the prescribed zero-mean profile sin*sin (0/0 is
undefined).  The primary gate therefore normalises by the positive L1 mass
scale M_abs = integral |u0| = (2/pi)^2 (dimensionless, domain area 1), and
the literal |M(0)| normalisation is additionally reported on the companion
profile 1+sin*sin, where the denominator is 1.  Neither the reference value
(0.0) nor the tolerance (1e-10) is changed.

Reuses the existing TensorDG capability (tensordg.advection_2d.
solve_advection_2d, which this round gained an optional `initial` callable;
its default profile is 1+sin*sin, which is not the prescribed u0).

Usage (from the repository root):
    python benchmarks/DG-ADVECT-2D-CONSERVE/run.py --grid 100 100 --P 2 --CFL 0.5 --T 1.0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root

from tensordg.advection_2d import solve_advection_2d  # noqa: E402

# Small tensors: torch's default 128-thread pool is ~2.4x slower here
# (measured: 0.67 s / 20 steps at 1 thread vs 1.36 s at 128 threads).
torch.set_num_threads(min(4, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------
def zero_mean_profile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Prescribed u0 = sin(2*pi*x) * sin(2*pi*y) (zero mean, periodic)."""
    return torch.sin(2.0 * math.pi * x) * torch.sin(2.0 * math.pi * y)


def mean_one_profile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Companion profile 1 + sin(2*pi*x) * sin(2*pi*y) (unit domain mean)."""
    return 1.0 + zero_mean_profile(x, y)


PROFILES = {"sin": zero_mean_profile, "mean1": mean_one_profile}

# Analytic L1 mass scale of sin(2*pi*x)*sin(2*pi*y) on [0,1]^2.
L1_SCALE_SIN = (2.0 / math.pi) ** 2


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------
def total_mass(coeff: torch.Tensor) -> float:
    """Integral of u over the periodic unit square.

    The [0,0] modal coefficient is the cell average, so the physical cell
    integral is hx*hy*c00 and the total mass is hx*hy*sum(c00).
    """
    nx, ny = coeff.shape[:2]
    hx, hy = 1.0 / nx, 1.0 / ny
    return float(hx * hy * torch.sum(coeff[:, :, 0, 0]).item())


def quadrature_relative_l2(
    coeff: torch.Tensor,
    profile,
    shift: tuple[float, float] = (0.0, 0.0),
    quad_order: int = 8,
) -> dict:
    """Relative L2 error of the DG field against profile(x-sx, y-sy).

    Per-cell Gauss-Legendre quadrature identical in convention to
    tensordg.error_2d (Jacobian weight 0.25*hx*hy).
    """
    degree = coeff.shape[-1] - 1
    nx, ny = coeff.shape[:2]
    hx, hy = 1.0 / nx, 1.0 / ny
    nodes_np, weights_np = np.polynomial.legendre.leggauss(max(quad_order, 2 * degree + 4))
    nodes = torch.as_tensor(nodes_np, dtype=coeff.dtype)
    weights = torch.as_tensor(weights_np, dtype=coeff.dtype)
    basis = []
    for k in range(degree + 1):
        poly = np.zeros(k + 1)
        poly[-1] = 1.0
        basis.append(torch.as_tensor(
            np.polynomial.legendre.legval(nodes_np, poly), dtype=coeff.dtype))
    phi = torch.stack(basis, dim=1)
    numerical = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)
    xc = (torch.arange(nx, dtype=coeff.dtype) + 0.5) * hx
    yc = (torch.arange(ny, dtype=coeff.dtype) + 0.5) * hy
    xq = xc[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = yc[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    exact = profile(xq - shift[0], yq - shift[1])
    w2 = 0.25 * hx * hy * weights[None, None, :, None] * weights[None, None, None, :]
    error = float(torch.sqrt(torch.sum(w2 * (numerical - exact) ** 2)).item())
    norm = float(torch.sqrt(torch.sum(w2 * exact ** 2)).item())
    return {"absolute_l2": error, "exact_l2": norm, "relative_l2": error / norm}


def measure(
    ncells: tuple[int, int],
    degree: int,
    cfl: float,
    final_time: float,
    velocity: tuple[float, float],
    profile,
    l1_scale: float,
) -> dict:
    """Solve and return the conservation / translation diagnostics of one run."""
    t0 = time.time()
    x, y, coeff0, _ = solve_advection_2d(
        ncells=ncells, degree=degree, final_time=0.0, velocity=velocity,
        cfl=cfl, dtype=torch.float64, initial=profile,
    )
    _, _, coeffT, meta = solve_advection_2d(
        ncells=ncells, degree=degree, final_time=final_time, velocity=velocity,
        cfl=cfl, dtype=torch.float64, initial=profile,
    )
    wall = time.time() - t0
    mass_0 = total_mass(coeff0)
    mass_T = total_mass(coeffT)
    drift_abs = abs(mass_T - mass_0)
    l2 = quadrature_relative_l2(
        coeffT, profile, shift=(velocity[0] * final_time, velocity[1] * final_time),
    )
    return {
        "ncells": [int(ncells[0]), int(ncells[1])],
        "degree": degree,
        "cfl": cfl,
        "final_time": final_time,
        "velocity": [velocity[0], velocity[1]],
        "steps": meta["steps"],
        "dt": meta["dt"],
        "wall_seconds": wall,
        "mass_0": mass_0,
        "mass_T": mass_T,
        "mass_drift_abs": drift_abs,
        "mass_error": drift_abs / l1_scale,
        "l2_rel_err": l2["relative_l2"],
        "absolute_l2": l2["absolute_l2"],
        "exact_l2": l2["exact_l2"],
        "coeffT": coeffT,
    }


# ---------------------------------------------------------------------------
# ladder (convergence / sensitivity), feeds the report not the verdict
# ---------------------------------------------------------------------------
def build_ladder(velocity, final_time, l1_scale, main_run) -> dict:
    rows = []
    # p/grid refinement ladder at CFL 0.5 (reuse main run at 100x100 P2)
    specs = [
        ((25, 25), 2, 0.5),
        ((50, 50), 2, 0.5),
        ((50, 50), 1, 0.5),
        ((100, 100), 1, 0.5),
    ]
    for ncells, degree, cfl in specs:
        r = measure(ncells, degree, cfl, final_time, velocity,
                    zero_mean_profile, l1_scale)
        r.pop("coeffT")
        rows.append(r)
    main_row = {k: v for k, v in main_run.items() if k != "coeffT"}
    rows.append(main_row)
    rows.sort(key=lambda r: (r["degree"], r["ncells"][0]))

    # CFL sensitivity on a 50x50 P2 mesh
    cfl_rows = []
    for cfl in (0.5, 0.25):
        if cfl == 0.5:
            cfl_rows.append(next(
                r for r in rows if r["ncells"][0] == 50 and r["degree"] == 2))
        else:
            r = measure((50, 50), 2, cfl, final_time, velocity,
                        zero_mean_profile, l1_scale)
            r.pop("coeffT")
            cfl_rows.append(r)

    # mass drift time history (coarse 40x40 P2, one period in four segments)
    history = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        _, _, c0, _ = solve_advection_2d(
            ncells=(40, 40), degree=2, final_time=0.0, velocity=velocity,
            cfl=0.5, dtype=torch.float64, initial=zero_mean_profile)
        _, _, cT, _ = solve_advection_2d(
            ncells=(40, 40), degree=2, final_time=frac * final_time,
            velocity=velocity, cfl=0.5, dtype=torch.float64,
            initial=zero_mean_profile)
        m0, mT = total_mass(c0), total_mass(cT)
        history.append({
            "t": frac * final_time,
            "mass_0": m0, "mass_T": mT,
            "mass_drift_abs": abs(mT - m0),
            "mass_error": abs(mT - m0) / l1_scale,
        })

    # observed refinement orders for each polynomial degree
    order = {}
    for degree in (1, 2):
        pts = sorted(
            (r for r in rows if r["degree"] == degree),
            key=lambda r: r["ncells"][0],
        )
        ordered = []
        for a, b in zip(pts[:-1], pts[1:]):
            if b["ncells"][0] == 2 * a["ncells"][0] and a["l2_rel_err"] > 0:
                ordered.append(math.log2(a["l2_rel_err"] / b["l2_rel_err"]))
        order[f"P{degree}_l2_order"] = ordered

    return {
        "note": "Convergence/sensitivity ladder; the verdict gate is "
                "mass_error <= rel_tol on the main run only.",
        "runs": rows,
        "cfl_sensitivity": cfl_rows,
        "mass_drift_history_40x40_P2": history,
        "observed_orders": order,
    }


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def make_figures(runs_dir: Path, main_run: dict, ladder: dict, params: dict):
    from benchmarks._modal_2d import reconstruct, save_contours
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coeff = main_run["coeffT"]
    xx, yy, numerical = reconstruct(coeff, samples_per_cell=8)
    exact = (np.sin(2.0 * math.pi * (xx - params["velocity"][0] * params["T"]))
             * np.sin(2.0 * math.pi * (yy - params["velocity"][1] * params["T"])))
    title = (f"DG-ADVECT-2D-CONSERVE | P{main_run['degree']}, "
             f"{main_run['ncells'][0]}x{main_run['ncells'][1]} cells, T={params['T']:g}, "
             f"cfl={main_run['cfl']:g}")
    save_contours(runs_dir / "contours_T1.png", xx, yy, numerical, exact, title)

    # centreline y=0.5 comparison
    nx, ny = main_run["ncells"]
    degree = main_run["degree"]
    vals = coeff.detach().cpu().numpy()
    xline = np.linspace(0.0, 1.0, 401)
    yline = np.full_like(xline, 0.5)
    ix = np.minimum((xline * nx).astype(int), nx - 1)
    iy = np.minimum((yline * ny).astype(int), ny - 1)
    xi = 2.0 * (xline * nx - ix) - 1.0
    eta = 2.0 * (yline * ny - iy) - 1.0
    from benchmarks._modal_2d import _legendre_values
    px = _legendre_values(xi, degree)
    py = _legendre_values(eta, degree)
    num_line = np.einsum("nkl,nk,nl->n", vals[ix, iy], px, py)
    ex_line = (np.sin(2.0 * math.pi * (xline - params["velocity"][0] * params["T"]))
               * np.sin(2.0 * math.pi * (0.5 - params["velocity"][1] * params["T"])))
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                             constrained_layout=True)
    axes[0].plot(xline, ex_line, "k-", lw=2.0, label="exact u(T)=u0")
    axes[0].plot(xline, num_line, "r--", lw=1.4, label="DG numerical")
    axes[0].set_ylabel("u")
    axes[0].set_title("DG-ADVECT-2D-CONSERVE centreline y=0.5 at T=1")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].semilogy(xline, np.maximum(np.abs(num_line - ex_line), 1e-16))
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("|u_num - exact|")
    axes[1].grid(True, alpha=0.3, which="both")
    fig.savefig(runs_dir / "centerline_T1.png", dpi=160)
    plt.close(fig)

    # convergence + mass drift figure
    runs = ladder["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for degree, style in ((1, "o-"), (2, "s-")):
        pts = sorted((r for r in runs if r["degree"] == degree),
                     key=lambda r: r["ncells"][0])
        ns = [r["ncells"][0] for r in pts]
        axes[0].loglog(ns, [r["l2_rel_err"] for r in pts], style,
                       label=f"P{degree} L2 rel err")
        axes[1].loglog(ns, [max(r["mass_error"], 1e-18) for r in pts], style,
                       label=f"P{degree} mass_error")
    axes[0].set_xlabel("cells per direction N")
    axes[0].set_ylabel("relative L2 error at T=1")
    axes[0].set_title("Spatial convergence (cfl=0.5)")
    axes[0].grid(True, alpha=0.3, which="both")
    axes[0].legend()
    axes[1].axhline(1e-10, color="k", ls=":", label="gate rel_tol 1e-10")
    axes[1].set_xlabel("cells per direction N")
    axes[1].set_ylabel("mass_error = |dM| / L1 scale")
    axes[1].set_title("Mass conservation vs resolution")
    axes[1].grid(True, alpha=0.3, which="both")
    axes[1].legend()
    fig.savefig(runs_dir / "convergence.png", dpi=160)
    plt.close(fig)

    # mass drift history
    hist = ladder["mass_drift_history_40x40_P2"]
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    ts = [h["t"] for h in hist]
    ax.plot(ts, [max(h["mass_error"], 1e-18) for h in hist], "o-")
    ax.set_yscale("log")
    ax.axhline(1e-10, color="k", ls=":", label="gate rel_tol 1e-10")
    ax.set_xlabel("t")
    ax.set_ylabel("mass_error")
    ax.set_title("Mass drift over one period (40x40 P2)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    fig.savefig(runs_dir / "mass_drift_history.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", nargs=2, type=int,
                    default=[p["grid"][0], p["grid"][1]])
    ap.add_argument("--P", dest="degree", type=int, default=p["P"])
    ap.add_argument("--CFL", dest="cfl", type=float, default=p["CFL"])
    ap.add_argument("--T", dest="final_time", type=float, default=p["T"])
    ap.add_argument("--initial", choices=sorted(PROFILES), default="sin")
    ap.add_argument("--skip-ladder", action="store_true")
    args = ap.parse_args(argv)

    velocity = (float(p["velocity"][0]), float(p["velocity"][1]))
    ncells = (int(args.grid[0]), int(args.grid[1]))
    degree = int(args.degree)
    cfl = float(args.cfl)
    final_time = float(args.final_time)
    rel_tol = float(case["tolerance"]["rel_tol"])

    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    profile = PROFILES[args.initial]
    l1_scale = L1_SCALE_SIN if args.initial == "sin" else 1.0
    main_run = measure(ncells, degree, cfl, final_time, velocity, profile, l1_scale)
    coeffT = main_run.pop("coeffT")

    # Companion run: the spec's literal |integral(u0)| normalisation, which is
    # well defined only for a nonzero-mean profile (1+sin*sin, |M(0)| = 1).
    companion = None
    if args.initial == "sin" and not args.skip_ladder:
        comp = measure(ncells, degree, cfl, final_time, velocity,
                       mean_one_profile, 1.0)
        comp.pop("coeffT")
        companion = {
            "profile": "1 + sin(2*pi*x)*sin(2*pi*y)",
            "mass_0": comp["mass_0"],
            "mass_T": comp["mass_T"],
            "mass_error_literal": comp["mass_drift_abs"] / abs(comp["mass_0"]),
            "l2_rel_err": comp["l2_rel_err"],
            "steps": comp["steps"],
            "dt": comp["dt"],
            "wall_seconds": comp["wall_seconds"],
        }

    mass_error = main_run["mass_error"]
    l2_rel = main_run["l2_rel_err"]
    mass_pass = (mass_error <= rel_tol) and (main_run["mass_drift_abs"] <= rel_tol)
    companion_pass = (companion is None
                      or companion["mass_error_literal"] <= rel_tol)
    all_pass = mass_pass and companion_pass
    verdict = "PASS" if all_pass else "FAIL"

    # --- ladder ------------------------------------------------------------
    ladder = None
    if not args.skip_ladder:
        main_for_ladder = dict(main_run)
        main_for_ladder["coeffT"] = coeffT
        ladder = build_ladder(velocity, final_time, l1_scale, main_for_ladder)
        (runs_dir / "ladder.json").write_text(
            json.dumps(ladder, indent=2), encoding="utf-8")
        make_figures(runs_dir, main_for_ladder, ladder, {
            "T": final_time, "velocity": velocity})

    results = {
        "code": case["code"],
        "mission_id": case.get("mission_id"),
        "round": case.get("round"),
        "params": {
            "grid": [ncells[0], ncells[1]], "P": degree,
            "CFL": cfl, "T": final_time, "velocity": list(velocity),
            "initial": args.initial,
        },
        "metadata": {
            "ncells": main_run["ncells"], "degree": main_run["degree"],
            "dt": main_run["dt"], "steps": main_run["steps"],
            "wall_seconds": main_run["wall_seconds"],
            "torch_num_threads": torch.get_num_threads(),
        },
        "ref": {
            "mass_error": 0.0,
            "L2_rel_err": 0.0,
        },
        "got": {
            "mass_error": mass_error,
            "L2_rel_err": l2_rel,
        },
        "detail": {
            "mass_0": main_run["mass_0"],
            "mass_T": main_run["mass_T"],
            "mass_drift_abs": main_run["mass_drift_abs"],
            "l1_scale": l1_scale,
            "absolute_l2": main_run["absolute_l2"],
            "exact_l2": main_run["exact_l2"],
            "mass_error_normalisation":
                "|M(T)-M(0)| / integral|u0| because integral(u0)=0 for sin*sin",
        },
        "companion_mean1": companion,
        "rel_error": {"mass_error": mass_error, "L2_rel_err": l2_rel},
        "tolerance": case["tolerance"],
        "gate": {
            "quantity": "mass_error",
            "rel_tol": rel_tol,
            "mass_pass": mass_pass,
            "companion_pass": companion_pass,
        },
        "verdict": verdict,
    }
    (runs_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    verdict_doc = {
        "mission_id": case.get("mission_id"),
        "round": case.get("round"),
        "verdict": verdict,
        "ref": results["ref"],
        "got": results["got"],
        "rel_error": results["rel_error"],
        "tolerance": case["tolerance"],
        "repro_cmd": ("python benchmarks/DG-ADVECT-2D-CONSERVE/run.py "
                      "--grid 100 100 --P 2 --CFL 0.5 --T 1.0"),
        "artifacts": [
            "benchmarks/DG-ADVECT-2D-CONSERVE/case.json",
            "benchmarks/DG-ADVECT-2D-CONSERVE/run.py",
            "benchmarks/DG-ADVECT-2D-CONSERVE/runs/results.json",
            "benchmarks/DG-ADVECT-2D-CONSERVE/runs/ladder.json",
            "benchmarks/DG-ADVECT-2D-CONSERVE/runs/contours_T1.png",
            "benchmarks/DG-ADVECT-2D-CONSERVE/runs/centerline_T1.png",
            "benchmarks/DG-ADVECT-2D-CONSERVE/runs/convergence.png",
            "benchmarks/DG-ADVECT-2D-CONSERVE/runs/mass_drift_history.png",
        ],
        "notes": (
            "u0 = sin(2*pi*x)*sin(2*pi*y) has integral(u0)=0 exactly, so the "
            "spec's relative mass_error = |dM|/|integral(u0)| is 0/0; the gate "
            "uses the positive L1 mass scale integral|u0|=(2/pi)^2=0.405285 and "
            "additionally checks |dM|<=rel_tol absolutely, plus the literal "
            "|dM|/|M(0)| formula on the companion profile 1+sin*sin where "
            "M(0)=1. Measured: mass_error="
            f"{mass_error:.3e}, |dM|={main_run['mass_drift_abs']:.3e}, "
            f"literal companion mass_error="
            f"{companion['mass_error_literal'] if companion else float('nan'):.3e}, "
            f"L2_rel_err={l2_rel:.3e} (diagnostic, ref 0). "
            f"dt={main_run['dt']:.3e}, steps={main_run['steps']}, RK4, "
            f"cfl={cfl}. Reference value and tolerance unchanged from case.json. "
            f"{verdict}."
        ),
    }
    (CASE_DIR / "verdict.json").write_text(
        json.dumps(verdict_doc, indent=2), encoding="utf-8")

    print(f"steps={main_run['steps']} dt={main_run['dt']:.6e} "
          f"wall={main_run['wall_seconds']:.1f}s")
    print(f"mass_0={main_run['mass_0']:.3e} mass_T={main_run['mass_T']:.3e} "
          f"|dM|={main_run['mass_drift_abs']:.3e}")
    print(f"mass_error={mass_error:.3e} (tol {rel_tol:g}) "
          f"{'OK' if mass_pass else 'OVER'}")
    if companion:
        print(f"companion literal mass_error="
              f"{companion['mass_error_literal']:.3e} "
              f"{'OK' if companion_pass else 'OVER'}")
    print(f"L2_rel_err={l2_rel:.3e}")
    print(f"verdict={verdict}")
    print(f"results: {runs_dir}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
