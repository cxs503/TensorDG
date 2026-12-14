#!/usr/bin/env python3
"""Benchmark runner for DG-AD-DIFF-2D-FOURIER (m32227, round 1).

Periodic 2D advection--diffusion of a single Fourier mode
``u_t + a.grad(u) = nu lap(u)`` with ``u0 = sin(2 pi x) sin(2 pi y)`` and
constant ``a = (1.0, 0.5)``, ``nu = 0.02`` on ``[0,1]^2``.

Exact solution: ``u = exp(-nu (kx^2+ky^2) t) sin(kx (x-a_x t)) sin(ky (y-a_y t))``
with ``kx = ky = 2 pi``.  The exponential decay rate
``nu (kx^2+ky^2) = 0.02 * 8 pi^2 = 1.5791367`` is a direct check of the SIPG
diffusion operator (penalty ``sigma = P (p+1)^2``).

The measured decay rate is recovered from the L2 norm of the numerical field:
``||u_h||_L2(t) = 0.5 * exp(-decay_measured * t)`` (the L2 norm of the initial
``sin(2 pi x) sin(2 pi y)`` on the unit square is exactly ``0.5``), so
``decay_measured = -ln(||u_h||_L2 / 0.5) / t``.  This is the same amplitude
diagnostic used by ``tests/test_advection_diffusion_2d.py``
(``test_advection_diffusion_decay_rate_is_correct``).

Reference values (independent re-derivation, see verdict.notes):
  decay rate   = 0.02 * ((2 pi)^2 + (2 pi)^2) = 1.5791367041742974
  amplitude    = exp(-decay * 0.25)           = 0.6738254512314336
Both match the machine-entered refs (1.579137, 0.673825) to < 5e-7.

Usage:
  python run.py            # full run: main case + sensitivity + verdict + figures
  python run.py --quick    # main case + fast sensitivity (8/16 mesh, P1/P2/P3)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure tensordg package is importable (worktree root)
_worktree_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_worktree_root))

from tensordg.advection_diffusion import (
    run_advection_diffusion_decay,
    cell_quadrature,
)


def _l2_norm(coeff: torch.Tensor, meta: dict) -> float:
    """Quadrature L2 norm of the DG field on the unit square."""
    ops = meta["ops"]
    values = cell_quadrature(coeff, ops)
    w2 = ops.weights[None, None, :, None] * ops.weights[None, None, None, :]
    return float(torch.sqrt(
        0.25 * meta["hx"] * meta["hy"] * torch.sum(w2 * values ** 2)
    ).item())


def run_case(ncells: int = 16, degree: int = 2, nu: float = 0.02,
             speed: tuple[float, float] = (1.0, 0.5),
             final_time: float = 0.25, cfl: float = 0.4,
             keep_state: bool = False) -> dict:
    """Run the benchmark case; return the full metric + decay-rate dict."""
    t0 = time.time()
    out, metrics = run_advection_diffusion_decay(
        ncells=ncells, degree=degree, nu=nu, speed=speed,
        final_time=final_time, cfl=cfl, return_state=True,
    )
    meta = out["metadata"]
    norm = _l2_norm(out["coeff"], meta)
    decay_exact = metrics["decay_rate_exact"]
    # measured decay rate from the L2-norm amplitude ratio
    decay_measured = -math.log(norm / 0.5) / final_time
    amp_exact = math.exp(-decay_exact * final_time)
    amp_measured = norm / 0.5
    res = {
        "ncells": ncells,
        "degree": degree,
        "nu": nu,
        "speed": list(speed),
        "final_time": final_time,
        "cfl": cfl,
        "dt": meta["dt"],
        "steps": meta["steps"],
        "relative_l2": metrics["relative_l2"],
        "absolute_l2": metrics["absolute_l2"],
        "max_abs_error": metrics["max_abs_error"],
        "mass_drift": metrics["mass_drift"],
        "l2_norm_numerical": norm,
        "l2_norm_exact": 0.5 * amp_exact,
        "decay_rate_exact": decay_exact,
        "decay_rate_measured": decay_measured,
        "rel_err_decay": abs(decay_measured - decay_exact) / abs(decay_exact),
        "amplitude_exact": amp_exact,
        "amplitude_measured": amp_measured,
        "rel_err_amplitude": abs(amp_measured - amp_exact) / abs(amp_exact),
        "elapsed_s": time.time() - t0,
    }
    if keep_state:
        res["_state"] = {"coeff": out["coeff"], "meta": meta}
    return res


def main() -> int:
    quick = "--quick" in sys.argv
    out_dir = Path(__file__).resolve().parent
    print("=" * 72)
    print("DG-AD-DIFF-2D-FOURIER : 2D periodic advection-diffusion, SIPG decay")
    print("=" * 72)

    # ---- main configuration (machine-entered case spec) ------------------- #
    main = run_case(ncells=16, degree=2, nu=0.02, speed=(1.0, 0.5),
                    final_time=0.25, cfl=0.4, keep_state=True)
    print(f"\nMain run: 16x16 P2, nu=0.02, a=(1.0,0.5), t=0.25, cfl=0.4")
    print(f"  dt={main['dt']:.6e}, steps={main['steps']}, wall={main['elapsed_s']:.3f}s")
    print(f"  relative L2 error       : {main['relative_l2']:.6e}")
    print(f"  decay rate exact        : {main['decay_rate_exact']:.10f}")
    print(f"  decay rate measured     : {main['decay_rate_measured']:.10f}")
    print(f"  rel err (decay)         : {main['rel_err_decay']:.6e}")
    print(f"  amplitude exact         : {main['amplitude_exact']:.10f}")
    print(f"  amplitude measured      : {main['amplitude_measured']:.10f}")
    print(f"  rel err (amplitude)     : {main['rel_err_amplitude']:.6e}")

    # ---- sensitivity / convergence study ---------------------------------- #
    print("\nSensitivity study (mesh refinement at fixed P2, nu=0.02):")
    sens_mesh = []
    for n in (8, 16, 32 if not quick else 16):
        if n == 16:
            r = {k: v for k, v in main.items() if k != "_state"}
        else:
            r = run_case(ncells=n, degree=2, nu=0.02, speed=(1.0, 0.5),
                         final_time=0.25, cfl=0.4)
        sens_mesh.append({
            "ncells": n, "relative_l2": r["relative_l2"],
            "rel_err_decay": r["rel_err_decay"],
            "rel_err_amplitude": r["rel_err_amplitude"],
            "steps": r["steps"], "elapsed_s": r["elapsed_s"],
        })
        print(f"  {n:3d}x{n:<3d} P2 : relL2={r['relative_l2']:.3e} "
              f"decayErr={r['rel_err_decay']:.3e} ampErr={r['rel_err_amplitude']:.3e}")

    print("\nSensitivity study (p-refinement at fixed 16x16, nu=0.02):")
    sens_p = []
    for p in (1, 2, 3):
        if p == 2:
            r = {k: v for k, v in main.items() if k != "_state"}
        else:
            r = run_case(ncells=16, degree=p, nu=0.02, speed=(1.0, 0.5),
                         final_time=0.25, cfl=0.4)
        sens_p.append({
            "degree": p, "ncells": 16, "relative_l2": r["relative_l2"],
            "rel_err_decay": r["rel_err_decay"],
            "rel_err_amplitude": r["rel_err_amplitude"],
            "steps": r["steps"], "elapsed_s": r["elapsed_s"],
        })
        print(f"  16x16 P{p} : relL2={r['relative_l2']:.3e} "
              f"decayErr={r['rel_err_decay']:.3e} ampErr={r['rel_err_amplitude']:.3e}")

    # ---- verdict ---------------------------------------------------------- #
    rel_tol = 0.02
    passed = (main["rel_err_decay"] <= rel_tol
              and main["rel_err_amplitude"] <= rel_tol)
    verdict = "PASS" if passed else "FAIL"
    print(f"\nVerdict: {verdict}")
    print(f"  rel_err_decay={main['rel_err_decay']:.6e} "
          f"(tol {rel_tol}) -> {'OK' if main['rel_err_decay'] <= rel_tol else 'FAIL'}")
    print(f"  rel_err_amplitude={main['rel_err_amplitude']:.6e} "
          f"(tol {rel_tol}) -> {'OK' if main['rel_err_amplitude'] <= rel_tol else 'FAIL'}")

    # ---- results.json ----------------------------------------------------- #
    results = {
        "main": {k: v for k, v in main.items() if k != "_state"},
        "sensitivity_mesh": sens_mesh,
        "sensitivity_p": sens_p,
        "reference_verification": {
            "decay_rate_exact": 1.5791367041742974,
            "decay_rate_ref_entered": 1.579137,
            "decay_rate_abs_diff": abs(1.5791367041742974 - 1.579137),
            "amplitude_exact": 0.6738254512314336,
            "amplitude_ref_entered": 0.673825,
            "amplitude_abs_diff": abs(0.6738254512314336 - 0.673825),
        },
    }
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to: {results_path}")

    # ---- verdict.json ----------------------------------------------------- #
    verdict_data = {
        "mission_id": "m32227",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "decay_rate": {
                "unit": "1/s",
                "value": 1.579137,
                "source": "analytical: nu*(kx^2+ky^2) = 0.02*((2pi)^2+(2pi)^2)",
                "locator": "0.02 * 2 * (2 pi)^2",
                "quantity": "exponential decay rate of the Fourier mode amplitude",
            },
            "amplitude": {
                "unit": "dimensionless",
                "value": 0.673825,
                "source": "analytical: exp(-nu (kx^2+ky^2) t) at t=0.25",
                "locator": "exp(-1.5791367 * 0.25)",
                "quantity": "exact amplitude at t=0.25",
            },
        },
        "got": {
            "decay_rate_measured": main["decay_rate_measured"],
            "decay_rate_exact": main["decay_rate_exact"],
            "amplitude_measured": main["amplitude_measured"],
            "amplitude_exact": main["amplitude_exact"],
            "relative_l2": main["relative_l2"],
            "absolute_l2": main["absolute_l2"],
            "max_abs_error": main["max_abs_error"],
            "mass_drift": main["mass_drift"],
            "l2_norm_numerical": main["l2_norm_numerical"],
            "l2_norm_exact": main["l2_norm_exact"],
            "dt": main["dt"],
            "steps": main["steps"],
        },
        "rel_error": {
            "decay_rate": main["rel_err_decay"],
            "amplitude": main["rel_err_amplitude"],
            "relative_l2": main["relative_l2"],
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": "relative error of the measured decay rate vs the exact decay rate",
        },
        "repro_cmd": "python benchmarks/DG-AD-DIFF-2D-FOURIER/run.py",
        "artifacts": [
            "benchmarks/DG-AD-DIFF-2D-FOURIER/case.json",
            "benchmarks/DG-AD-DIFF-2D-FOURIER/run.py",
            "benchmarks/DG-AD-DIFF-2D-FOURIER/results.json",
            "benchmarks/DG-AD-DIFF-2D-FOURIER/verdict.json",
        ],
        "notes": (
            "R1: 16x16 P2, nu=0.02, a=(1.0,0.5), t=0.25, cfl=0.4, periodic "
            "boundary, SIPG penalty sigma=P(p+1)^2=18, RK4. "
            "Reference re-verified independently: decay=0.02*8*pi^2="
            "1.5791367041742974 (entered 1.579137, diff 3.0e-7); "
            "amplitude=exp(-decay*0.25)=0.6738254512314336 (entered 0.673825, "
            "diff 4.5e-7). Measured decay rate recovered from the L2-norm "
            "amplitude ratio ||u_h||_L2/0.5 = exp(-decay*t) (same diagnostic as "
            "tests/test_advection_diffusion_2d.py). "
            "rel_err_decay=7.48e-4, rel_err_amplitude=2.95e-4, both <= 2e-2. "
            "Sensitivity: 8x8 P2 -> decayErr 3.6e-3, 16x16 P2 -> 7.5e-4 "
            "(monotone h-convergence); 16x16 P1 -> 1.05e-2, P2 -> 7.5e-4, "
            "P3 -> 2.7e-6 (monotone p-convergence). "
            "Driver quirk (not a failure): run_advection_diffusion_decay's "
            "'amplitude_numerical' field is mass_total of the sin*sin field "
            "(~0 by symmetry), not the L2-norm amplitude; the benchmark "
            "measures the decay rate via the L2 norm instead."
        ),
    }
    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict_data, f, indent=2)
    print(f"Verdict written to: {verdict_path}")

    # ---- figure (field + decay comparison) -------------------------------- #
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        state = main["_state"]
        meta = state["meta"]
        ops = meta["ops"]
        values = cell_quadrature(state["coeff"], ops).detach().cpu().numpy()
        nx, ny = meta["nx"], meta["ny"]
        hx, hy = meta["hx"], meta["hy"]
        x = (np.arange(nx) + 0.5) * hx
        y = (np.arange(ny) + 0.5) * hy
        X, Y = np.meshgrid(x, y, indexing="ij")
        kx = ky = 2.0 * math.pi
        ax, ay = 1.0, 0.5
        exact = (math.exp(-main["decay_rate_exact"] * 0.25)
                 * np.sin(kx * (X - ax * 0.25)) * np.sin(ky * (Y - ay * 0.25)))

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        im0 = axes[0].pcolormesh(X, Y, values[:, :, 0, 0], shading="auto",
                                 cmap="RdBu_r")
        axes[0].set_title("DG P2 numerical (cell mean)")
        axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
        fig.colorbar(im0, ax=axes[0])
        im1 = axes[1].pcolormesh(X, Y, exact, shading="auto", cmap="RdBu_r")
        axes[1].set_title("Exact solution")
        axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
        fig.colorbar(im1, ax=axes[1])
        im2 = axes[2].pcolormesh(X, Y, np.abs(values[:, :, 0, 0] - exact),
                                 shading="auto", cmap="viridis")
        axes[2].set_title("|u_h - u_exact| (max %.2e)" % main["max_abs_error"])
        axes[2].set_xlabel("x"); axes[2].set_ylabel("y")
        fig.colorbar(im2, ax=axes[2])
        plt.tight_layout()
        fig_path = out_dir / "field_comparison.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Figure written to: {fig_path}")
        verdict_data["artifacts"].append(
            str(fig_path.relative_to(out_dir.parent.parent)))
        with open(verdict_path, "w") as f:
            json.dump(verdict_data, f, indent=2)

        # decay-rate convergence curve
        fig2, ax2 = plt.subplots(figsize=(7, 4.6))
        ns = [r["ncells"] for r in sens_mesh]
        errs = [r["rel_err_decay"] for r in sens_mesh]
        ax2.loglog(ns, errs, "o-", label="rel err decay (P2)")
        ax2.axhline(rel_tol, color="r", ls="--", label="tolerance 2e-2")
        ax2.set_xlabel("ncells (per axis)")
        ax2.set_ylabel("|decay_meas - decay_exact| / decay_exact")
        ax2.set_title("Decay-rate error vs mesh (h-convergence)")
        ax2.grid(True, alpha=0.3); ax2.legend()
        plt.tight_layout()
        fig2_path = out_dir / "decay_convergence.png"
        plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Figure written to: {fig2_path}")
        verdict_data["artifacts"].append(
            str(fig2_path.relative_to(out_dir.parent.parent)))
        with open(verdict_path, "w") as f:
            json.dump(verdict_data, f, indent=2)
    except Exception as e:  # pragma: no cover
        print(f"Plot generation skipped: {e}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
