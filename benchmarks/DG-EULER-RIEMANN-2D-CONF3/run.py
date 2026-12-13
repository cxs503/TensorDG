#!/usr/bin/env python3
"""One-click reproduction driver for DG-EULER-RIEMANN-2D-CONF3 (m31942, round 1).

2-D Euler four-quadrant Riemann problem, Lax & Liu (1998) configuration 3
(two-shock interaction) on [0,1]^2 with transmissive boundaries.

This driver *reuses* the established case module ``benchmarks/riemann_2d_cks1998.py``
(same solver path: ``tensordg.euler_dg_2d.solve_euler_dg_2d`` with the config-3
quadrant data, HLLC flux, SSP-RK3, TVB limiter, transmissive boundaries) and its
pre-declared gates, so no solver code is duplicated here.

Graded quantities (spec refs are both 0.0, so the well-posed error measures are
the scale-normalized flux-balance residual and the relative L1 self-convergence
distance itself):

  C1  positivity: rho > 0 and p > 0 at all volume quadrature points and cell
      averages (both legs)
  C2  self-convergence: relative L1(density) between 64x64 and the block-averaged
      32x32 < 0.05 (pre-declared gate of benchmarks/riemann_2d_cks1998.py,
      fixed before any run of this configuration)
  C3  finite: no NaN/Inf in the final state (both legs)
  C4  discrete flux balance: |Q(t) - Q(0) - boundary flux| / scale < 1e-10
      (spec rel_tol; scale = max(|Q0|, |boundary flux|) as implemented in
      tensordg.euler_dg_2d)

Usage (from the repo root):

    # one mesh leg (dispatch the 64x64 leg to the cluster queue; ~43 min on 1 core)
    PYTHONPATH=. python3 benchmarks/DG-EULER-RIEMANN-2D-CONF3/run.py leg --ncells 32
    PYTHONPATH=. python3 benchmarks/DG-EULER-RIEMANN-2D-CONF3/run.py leg --ncells 64
    # merge the two legs: recompute C2 from the stored arrays, grade, write
    # results.json + verdict.json + figures
    PYTHONPATH=. python3 benchmarks/DG-EULER-RIEMANN-2D-CONF3/run.py merge
    # small local pipeline check (16x16 P1, t=0.05)
    PYTHONPATH=. python3 benchmarks/DG-EULER-RIEMANN-2D-CONF3/run.py smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
REPO = CASE_DIR.parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.riemann_2d_cks1998 import (  # noqa: E402
    GATES,
    judge,
    leg_stem,
    load_leg,
    run_riemann_2d,
    self_convergence_l1,
    write_leg,
)

MISSION_ID = 31942
ROUND = 1
DEGREE = 2
FINAL_TIME = 0.25
CFL = 0.2
LIMITER = "tvb"
TVB_CONSTANT = 1.0
MESHES = (32, 64)

# Pre-declared grading thresholds (see case.json "grading").
TOL_FLUX_BALANCE = 1e-10          # spec tolerance block
TOL_SELF_CONVERGENCE = 0.05      # GATES["C2_self_convergence_l1"], pre-declared


def _leg_output_dir() -> Path:
    return CASE_DIR / "runs"


def cmd_leg(args: argparse.Namespace) -> int:
    ncells = args.ncells
    if ncells not in MESHES:
        print(f"error: --ncells must be one of {MESHES}", file=sys.stderr)
        return 2
    command = (f"PYTHONPATH=. python3 {CASE_DIR.relative_to(REPO)}/run.py "
               f"leg --ncells {ncells}")
    record = run_riemann_2d(
        ncells=ncells,
        degree=DEGREE,
        final_time=FINAL_TIME,
        cfl=CFL,
        limiter=LIMITER,
        tvb_constant=TVB_CONSTANT,
        device=args.device,
    )
    json_path, npz_path = write_leg(record, _leg_output_dir(), command=command)
    print(f"leg written: {json_path}")
    print(f"  steps={record['steps']} dt={record['dt']:.3e} "
          f"wall={record['wall_seconds']:.1f}s "
          f"rho=[{record['positivity']['rho_min']:.6e}, "
          f"{record['positivity']['rho_max']:.6f}] "
          f"p_min={record['positivity']['p_min']:.6e} "
          f"max_flux_balance_residual={record['max_flux_balance_residual']:.3e}")
    return 0


def _upsample(means: torch.Tensor, factor: int) -> torch.Tensor:
    """Replicate each cell of an (n, n) array to a (n*factor, n*factor) array."""
    return torch.repeat_interleave(torch.repeat_interleave(means, factor, dim=0),
                                    factor, dim=1)


def self_convergence_l1_upsampled(coarse_means: torch.Tensor,
                                  fine_means: torch.Tensor) -> float:
    """Relative L1 on the *fine* grid: |fine - coarse upsampled| / |fine|.

    The spec's literal wording ("64x64 vs block-averaged 32x32 density") is this
    direction; the pre-declared C2 gate of the case module folds the fine mesh
    down instead.  Both are reported; the gate is graded on the pre-declared one.
    """
    factor = int(fine_means.shape[0]) // int(coarse_means.shape[0])
    up = _upsample(coarse_means, factor)
    return float(torch.abs(fine_means - up).sum()) / max(
        float(torch.abs(fine_means).sum()), 1e-30)


def cmd_merge(args: argparse.Namespace) -> int:
    out_dir = _leg_output_dir()
    legs = {}
    for n in MESHES:
        record = load_leg(out_dir, DEGREE, n, FINAL_TIME, CFL)
        if record is None:
            print(f"error: leg p{DEGREE}_{n}_t{FINAL_TIME:g}_cfl{CFL:g} not found "
                  f"under {out_dir}/legs -- run 'leg --ncells {n}' first",
                  file=sys.stderr)
            return 2
        legs[n] = record

    coarse, fine = legs[32], legs[64]
    l1_folded = self_convergence_l1(coarse["cell_means_rho"], fine["cell_means_rho"])
    l1_upsampled = self_convergence_l1_upsampled(
        coarse["cell_means_rho"], fine["cell_means_rho"])

    rows = [coarse, fine]
    convergence = {"32_vs_64": l1_folded}
    verdicts = judge(rows, convergence=convergence, gates=GATES)

    mass = {n: legs[n]["conservation"]["mass"] for n in MESHES}
    c4_worst = max(legs[n]["max_flux_balance_residual"] for n in MESHES)

    passed = bool(
        verdicts["C1_positivity"]["passed"]
        and verdicts["C3_finite"]["passed"]
        and verdicts["C4_flux_balance"]["passed"]
        and l1_folded < TOL_SELF_CONVERGENCE
    )
    verdict = "PASS" if passed else "FAIL"

    results = {
        "case": "DG-EULER-RIEMANN-2D-CONF3",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "degree": DEGREE, "final_time": FINAL_TIME, "cfl": CFL,
            "limiter": LIMITER, "tvb_constant": TVB_CONSTANT,
            "boundary": "transmissive (zero-gradient outflow)",
            "solver": "tensordg.euler_dg_2d.solve_euler_dg_2d "
                      "(HLLC flux, SSP-RK3, modal DG, L2 initial projection)",
        },
        "legs": {
            str(n): {
                "steps": legs[n]["steps"],
                "dt": legs[n]["dt"],
                "wall_seconds": legs[n]["wall_seconds"],
                "dofs": legs[n]["dofs"],
                "positivity": legs[n]["positivity"],
                "total_mass": legs[n]["total_mass"],
                "initial_mass": legs[n]["initial_mass"],
                "conservation": legs[n]["conservation"],
                "max_flux_balance_residual": legs[n]["max_flux_balance_residual"],
                "finite": legs[n]["finite"],
            }
            for n in MESHES
        },
        "self_convergence": {
            "l1_folded_fine_to_coarse": l1_folded,
            "l1_upsampled_coarse_to_fine": l1_upsampled,
            "gate": "l1_folded_fine_to_coarse < 0.05 (pre-declared)",
        },
        "gates": verdicts,
        "verdict": verdict,
    }
    (CASE_DIR / "results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")

    verdict_payload = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "discrete_flux_balance_residual_mass": 0.0,
            "relative_l1_self_convergence_64vs32": 0.0,
        },
        "got": {
            "discrete_flux_balance_residual_mass_rel_64x64":
                mass[64]["relative_residual"],
            "discrete_flux_balance_residual_mass_rel_32x32":
                mass[32]["relative_residual"],
            "discrete_flux_balance_residual_all_quantities_worst_rel": c4_worst,
            "relative_l1_self_convergence_64vs32_folded": l1_folded,
            "relative_l1_self_convergence_64vs32_upsampled": l1_upsampled,
            "positivity_rho_min_64x64": fine["positivity"]["rho_min"],
            "positivity_p_min_64x64": fine["positivity"]["p_min"],
            "finite_64x64": fine["finite"],
            "finite_32x32": coarse["finite"],
        },
        "rel_error": {
            "discrete_flux_balance_residual_mass":
                mass[64]["relative_residual"],
            "relative_l1_self_convergence_64vs32": l1_folded,
            "note": ("both spec refs are 0.0, so |got-ref|/|ref| is undefined; "
                     "the well-posed error measures are the scale-normalized "
                     "flux-balance residual (scale = max(|Q0|, |boundary flux|)) "
                     "and the relative L1 self-convergence distance itself"),
        },
        "tolerance": {
            "discrete_flux_balance_residual_mass": TOL_FLUX_BALANCE,
            "relative_l1_self_convergence_64vs32": TOL_SELF_CONVERGENCE,
        },
        "repro_cmd": (
            "PYTHONPATH=. python3 benchmarks/DG-EULER-RIEMANN-2D-CONF3/run.py "
            "leg --ncells 32 && PYTHONPATH=. python3 "
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/run.py leg --ncells 64 && "
            "PYTHONPATH=. python3 benchmarks/DG-EULER-RIEMANN-2D-CONF3/run.py merge"
        ),
        "artifacts": [
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/case.json",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/run.py",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/results.json",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/verdict.json",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/runs/legs/"
            f"{leg_stem(DEGREE, 32, FINAL_TIME, CFL)}.json",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/runs/legs/"
            f"{leg_stem(DEGREE, 32, FINAL_TIME, CFL)}.npz",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/runs/legs/"
            f"{leg_stem(DEGREE, 64, FINAL_TIME, CFL)}.json",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/runs/legs/"
            f"{leg_stem(DEGREE, 64, FINAL_TIME, CFL)}.npz",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/fig_density_32.png",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/fig_density_64.png",
            "benchmarks/DG-EULER-RIEMANN-2D-CONF3/fig_selfconvergence.png",
        ],
        "notes": (
            "Solver: modal DG P2, HLLC flux, SSP-RK3, TVB limiter (M=1.0, "
            "limiter_stage='every'), transmissive (zero-gradient) boundaries, "
            "CFL=0.2, t=0.25, float64. Config-3 quadrant states match "
            "tensordg.euler_dg_2d.LAX_LIU_CONFIG_3 bit for bit. C2 threshold "
            "0.05 is the pre-declared gate of benchmarks/riemann_2d_cks1998.py "
            "(fixed before any run); the spec's tolerance block only pins the "
            "flux-balance residual at 1e-10. The 64x64 leg was dispatched to "
            "the cluster queue (repo-internal 1-core measurement ~2587 s). "
            "C5 (periodic control) and C6 (a-priori magnitude bounds) are "
            "reported in results.json as controls, not graded by this spec."
        ),
    }
    (CASE_DIR / "verdict.json").write_text(
        json.dumps(verdict_payload, indent=2, default=str), encoding="utf-8")

    _make_figures(coarse, fine)

    print(f"verdict: {verdict}")
    print(f"  C1 positivity: {verdicts['C1_positivity']['passed']} "
          f"(rho_min={verdicts['C1_positivity']['worst_rho_min']:.3e}, "
          f"p_min={verdicts['C1_positivity']['worst_p_min']:.3e})")
    print(f"  C2 self-convergence L1 (folded): {l1_folded:.6e} "
          f"(gate < {TOL_SELF_CONVERGENCE})")
    print(f"  C2 self-convergence L1 (upsampled): {l1_upsampled:.6e}")
    print(f"  C3 finite: {verdicts['C3_finite']['passed']}")
    print(f"  C4 flux balance worst relative residual: {c4_worst:.3e} "
          f"(gate < {TOL_FLUX_BALANCE})")
    return 0 if passed else 1


def _make_figures(coarse: dict, fine: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"warning: figures skipped ({exc})")
        return

    rho_c = coarse["cell_means_rho"].numpy()
    rho_f = fine["cell_means_rho"].numpy()
    xc = (np.arange(rho_c.shape[0]) + 0.5) / rho_c.shape[0]
    xf = (np.arange(rho_f.shape[0]) + 0.5) / rho_f.shape[0]

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    pcm = ax.pcolormesh(xc, xc, rho_c.T, shading="auto", cmap="viridis")
    ax.set_title("density, 32x32 P2, t=0.25")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(pcm, ax=ax, label=r"$\rho$")
    fig.tight_layout()
    fig.savefig(CASE_DIR / "fig_density_32.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    pcm = ax.pcolormesh(xf, xf, rho_f.T, shading="auto", cmap="viridis")
    ax.set_title("density, 64x64 P2, t=0.25")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(pcm, ax=ax, label=r"$\rho$")
    fig.tight_layout()
    fig.savefig(CASE_DIR / "fig_density_64.png", dpi=140)
    plt.close(fig)

    up = np.kron(rho_c, np.ones((2, 2)))
    diff = np.abs(rho_f - up)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0))
    pcm = axes[0].pcolormesh(xf, xf, diff.T, shading="auto", cmap="magma")
    axes[0].set_title(r"$|\rho_{64} - \rho_{32}^{\,block}|$")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(pcm, ax=axes[0], label=r"$\Delta\rho$")
    cut = 32
    axes[1].plot(xf, rho_f[cut, :], label=r"$\rho_{64}$ (cut y=0.5)")
    axes[1].plot(xc, rho_c[16, :], "o-", ms=3, label=r"$\rho_{32}$ (cut y=0.5)")
    axes[1].set_title("horizontal cut at y=0.5")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel(r"$\rho$")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(CASE_DIR / "fig_selfconvergence.png", dpi=140)
    plt.close(fig)
    print("figures written")


def cmd_smoke(args: argparse.Namespace) -> int:
    started = time.time()
    record = run_riemann_2d(ncells=16, degree=1, final_time=0.05, cfl=CFL,
                            limiter=LIMITER, tvb_constant=TVB_CONSTANT,
                            device=args.device)
    verdicts = judge([record])
    ok = (verdicts["C1_positivity"]["passed"]
          and verdicts["C3_finite"]["passed"]
          and verdicts["C4_flux_balance"]["passed"])
    print(f"smoke 16x16 P1 t=0.05: {time.time() - started:.1f}s "
          f"steps={record['steps']} "
          f"C1={verdicts['C1_positivity']['passed']} "
          f"C3={verdicts['C3_finite']['passed']} "
          f"C4={verdicts['C4_flux_balance']['passed']} "
          f"(resid={record['max_flux_balance_residual']:.2e})")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_leg = sub.add_parser("leg", help="run and persist one mesh leg")
    p_leg.add_argument("--ncells", type=int, required=True)
    p_leg.add_argument("--device", default="cpu")
    p_leg.set_defaults(func=cmd_leg)
    p_merge = sub.add_parser("merge", help="merge legs, grade, write verdict")
    p_merge.set_defaults(func=cmd_merge)
    p_smoke = sub.add_parser("smoke", help="small local pipeline check")
    p_smoke.add_argument("--device", default="cpu")
    p_smoke.set_defaults(func=cmd_smoke)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
