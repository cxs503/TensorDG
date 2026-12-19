#!/usr/bin/env python3
"""DG-NS-2D-SHEAR-WAVE: 2-D compressible Navier--Stokes decaying shear wave.

Physical content
----------------
A single Fourier shear mode

    u = A sin(k y) exp(-nu k^2 t),   v = 0,   rho = const,   p = const

in the fully periodic unit box is an exact solution of the compressible
Navier--Stokes equations up to O(A^2) viscous heating (negligible for
A = 0.01).  It isolates the BR1/SIPG viscous operator of
``tensordg.ns_dg_2d``: the analytic decay rate ``nu k^2`` and the
design-order (``p + 1``) spatial accuracy of the diffusive discretisation.
Analytic source: Stokes shear-wave decay (Schlichting, *Boundary-Layer
Theory*, 1979); the same state is implemented by
``tensordg.ns_dg_2d.shear_wave_exact``.

Reference values (``case.json``) were verified before the run:
``exp(-0.05 * (2*pi)**2 * 0.1) = 0.8208687174155399`` reproduces to machine
precision, and the self-anchored error locators match the repository's own
verification record ``validation/ns_dg_2d/summary.json`` (P1 (2,8)
2.252181e-2, P1 (2,12) 9.867212e-3, observed order 2.035).

Metrics
-------
* ``relative L2 error`` of velocity_x against the exact solution at the DG
  quadrature points, repo convention of ``benchmarks/verify_ns_dg_2d.py``
  (equal cells, unweighted point sum; the Gauss-weighted variant is recorded
  as a cross-check).
* ``shear-mode amplitude`` ``a1 = <u_h, sin(k y)> / <sin(k y), sin(k y)>``
  (Gauss-weighted inner products).  For the exact sine profile the mode
  amplitude equals both the peak amplitude and ``A * exp(-nu k^2 t)``, so the
  decay factor is ``a1 / A``.  This measure has no peak-sampling bias.
* ``observed order`` ``p = ln(E_8/E_12) / ln(12/8)`` from the two P1 runs.

Acceptance (``case.json`` ``tolerance``): every quantity within ``rel_tol =
0.03`` of its reference.  References with ``value = 0`` are self-anchored
error quantities: the measured error itself must be ``<= rel_tol``.

Usage (from the repository root):

    python benchmarks/DG-NS-2D-SHEAR-WAVE/run.py --runs 2x8xP1 2x12xP1 2x8xP2 --final-time 0.1

Writes ``results.json`` (raw measurements) and ``verdict.json``
(PASS/FAIL bookkeeping) next to this script.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tensordg.euler_dg_2d import legendre_operators  # noqa: E402
from tensordg.ns_dg_2d import shear_wave_exact, solve_shear_wave_dg_2d  # noqa: E402

CASE_DIR = Path(__file__).resolve().parent


def parse_run(token: str) -> dict:
    """``2x8xP1`` -> ``{"ncells": [2, 8], "degree": 1, "label": "2x8xP1"}``."""
    parts = token.lower().split("x")
    if len(parts) != 3 or not parts[2].startswith("p"):
        raise ValueError(f"run token must look like 2x8xP1, got {token!r}")
    return {
        "ncells": [int(parts[0]), int(parts[1])],
        "degree": int(parts[2][1:]),
        "label": token,
    }


def diagnose(coeff: torch.Tensor, params: dict, final_time: float) -> dict:
    """Quadrature-space diagnostics of the final DG state."""
    degree = coeff.shape[-2] - 1
    nq = max(degree + 2, 3)
    nodes, weights, basis, _derivative, _signs = legendre_operators(degree, nq)
    nx, ny = int(coeff.shape[0]), int(coeff.shape[1])
    dx, dy = 1.0 / nx, 1.0 / ny

    xq = (torch.arange(nx, dtype=torch.float64)[:, None, None, None] + 0.5) * dx \
        + 0.5 * dx * nodes[None, None, :, None]
    yq = (torch.arange(ny, dtype=torch.float64)[None, :, None, None] + 0.5) * dy \
        + 0.5 * dy * nodes[None, None, None, :]
    shape = (nx, ny, nq, nq)
    xq = xq.expand(*shape).contiguous()
    yq = yq.expand(*shape).contiguous()

    nodal = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    u_h = nodal[..., 1] / nodal[..., 0]

    exact = shear_wave_exact(
        xq, yq, final_time, params["amplitude"], params["wavenumber"],
        params["kinematic_viscosity"], params["pressure"],
    )["velocity_x"]

    diff = u_h - exact
    # Repo convention (benchmarks/verify_ns_dg_2d.py): equal cells, the
    # constant jacobian cancels in the ratio, unweighted point sum.
    rel_l2 = float(diff.pow(2).sum().sqrt() / exact.pow(2).sum().sqrt())

    # Gauss-weighted L2 (proper discrete norm) as a cross-check.
    w2 = (weights[:, None] * weights[None, :]) * (0.5 * dx) * (0.5 * dy)
    rel_l2_gauss = float(
        (w2 * diff.pow(2)).sum().sqrt() / (w2 * exact.pow(2)).sum().sqrt()
    )

    # Fundamental shear-mode amplitude via Gauss-weighted projection.
    s = torch.sin(params["wavenumber"] * yq)
    a1 = float((w2 * u_h * s).sum() / (w2 * s * s).sum())

    return {
        "relative_l2_velocity_x": rel_l2,
        "relative_l2_velocity_x_gauss": rel_l2_gauss,
        "mode_amplitude": a1,
        "decay_factor": a1 / params["amplitude"],
        "peak_velocity_quadrature_points": float(u_h.abs().max()),
        "steps": None,  # filled by caller from metadata
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=None,
                        help="run tokens, e.g. 2x8xP1 2x12xP1 2x8xP2 "
                             "(default: case.json params.runs)")
    parser.add_argument("--final-time", type=float, default=None)
    parser.add_argument("--case", type=str, default=str(CASE_DIR / "case.json"))
    args = parser.parse_args()

    case = json.loads(Path(args.case).read_text())
    params = dict(case["params"])
    final_time = args.final_time if args.final_time is not None else params["final_time"]
    rel_tol = float(case["tolerance"]["rel_tol"])

    if args.runs:
        runs = [parse_run(token) for token in args.runs]
    else:
        runs = [{"ncells": list(r["ncells"]), "degree": r["degree"],
                 "label": f"{r['ncells'][0]}x{r['ncells'][1]}xP{r['degree']}"}
                for r in params["runs"]]

    # Consistency of the spec's viscosity pair (mu, rho) with nu.
    nu = params["mu"] / params["rho"]
    assert abs(nu - params["kinematic_viscosity"]) < 1e-15, "mu/rho != kinematic_viscosity"

    results = []
    for run in runs:
        nx, ny = run["ncells"]
        degree = run["degree"]
        _x, _y, coeff, metadata = solve_shear_wave_dg_2d(
            ncells=(nx, ny),
            degree=degree,
            final_time=final_time,
            amplitude=params["amplitude"],
            wavenumber=params["wavenumber"],
            mu=params["mu"],
            pressure=params["pressure"],
            temperature=params["temperature"],
            cfl=params["cfl"],
            cfl_viscous=params["cfl_viscous"],
        )
        diag = diagnose(coeff, params, final_time)
        diag["steps"] = metadata["steps"]
        diag["dt"] = metadata["dt"]
        diag["prandtl"] = metadata["prandtl"]
        entry = {
            "label": run["label"],
            "ncells": [nx, ny],
            "degree": degree,
            **diag,
        }
        results.append(entry)
        print(f"[{run['label']}] steps={metadata['steps']:4d} "
              f"rel_l2={diag['relative_l2_velocity_x']:.6e} "
              f"decay={diag['decay_factor']:.6f} "
              f"amplitude={diag['mode_amplitude']:.6e}", flush=True)

    by_label = {entry["label"]: entry for entry in results}

    # Observed P1 viscous order between the two P1 runs.
    p1_runs = [entry for entry in results if entry["degree"] == 1]
    p1_runs.sort(key=lambda entry: entry["ncells"][1])
    e_fine, e_coarse = p1_runs[-1], p1_runs[-2]
    n_fine, n_coarse = e_fine["ncells"][1], e_coarse["ncells"][1]
    order = float(np.log(e_coarse["relative_l2_velocity_x"]
                         / e_fine["relative_l2_velocity_x"])
                  / np.log(n_fine / n_coarse))

    # ---- comparisons against the reference values ----
    # The decay/amplitude references are gated on the *worst* run (all runs
    # must reproduce the analytic decay within rel_tol).
    worst_decay = max(entry["decay_factor"] for entry in results)
    worst_decay_error = max(
        abs(entry["decay_factor"] - case["ref"][0]["value"]) / case["ref"][0]["value"]
        for entry in results)
    worst_amp = min(entry["mode_amplitude"] for entry in results)
    worst_amp_error = max(
        abs(entry["mode_amplitude"] - case["ref"][1]["value"]) / case["ref"][1]["value"]
        for entry in results)

    got_2x8_p1 = by_label.get("2x8xP1")
    got_2x8_p2 = by_label.get("2x8xP2")
    if got_2x8_p1 is None or got_2x8_p2 is None:
        raise SystemExit("this benchmark requires runs 2x8xP1 and 2x8xP2 for "
                         "the self-anchored error references")

    checks = {
        "decay_factor_exp_nu_k2_t": {
            "ref": case["ref"][0]["value"],
            "got": worst_decay,
            "rel_error": worst_decay_error,
            "pass": worst_decay_error <= rel_tol,
        },
        "peak_velocity_amplitude": {
            "ref": case["ref"][1]["value"],
            "got": worst_amp,
            "rel_error": worst_amp_error,
            "pass": worst_amp_error <= rel_tol,
        },
        "rel_l2_velocity_x_2x8_P1": {
            "ref": case["ref"][2]["value"],
            "got": got_2x8_p1["relative_l2_velocity_x"],
            "rel_error": None,  # self-anchored: got is itself the error
            "pass": got_2x8_p1["relative_l2_velocity_x"] <= rel_tol,
        },
        "rel_l2_velocity_x_2x8_P2": {
            "ref": case["ref"][3]["value"],
            "got": got_2x8_p2["relative_l2_velocity_x"],
            "rel_error": None,  # self-anchored
            "pass": got_2x8_p2["relative_l2_velocity_x"] <= rel_tol,
        },
        "viscous_order_P1_2x8_to_2x12": {
            "ref": case["ref"][4]["value"],
            "got": order,
            "rel_error": abs(order - case["ref"][4]["value"]) / case["ref"][4]["value"],
            "pass": abs(order - case["ref"][4]["value"]) / case["ref"][4]["value"] <= rel_tol,
        },
    }
    verdict = "PASS" if all(check["pass"] for check in checks.values()) else "FAIL"

    # Reproducibility cross-check against the design single's smoke run.
    smoke = {
        "rel_l2_2x8_P1": 2.2522e-2,
        "rel_l2_2x12_P1": 9.8672e-3,
        "rel_l2_2x8_P2": 2.1500e-3,
        "order_P1": 2.04,
    }
    reproducibility = {
        "rel_l2_2x8_P1": got_2x8_p1["relative_l2_velocity_x"] / smoke["rel_l2_2x8_P1"] - 1.0,
        "rel_l2_2x12_P1": e_fine["relative_l2_velocity_x"] / smoke["rel_l2_2x12_P1"] - 1.0,
        "rel_l2_2x8_P2": got_2x8_p2["relative_l2_velocity_x"] / smoke["rel_l2_2x8_P2"] - 1.0,
        "order_P1": order / smoke["order_P1"] - 1.0,
    }

    out_results = {
        "benchmark": case["code"],
        "final_time": final_time,
        "params": params,
        "runs": results,
        "observed_order_p1": order,
        "checks": checks,
        "reproducibility_vs_smoke_run_rel_deviation": reproducibility,
    }
    (CASE_DIR / "results.json").write_text(json.dumps(out_results, indent=2) + "\n")

    out_verdict = {
        "mission_id": 33424,
        "round": 1,
        "benchmark": case["code"],
        "verdict": verdict,
        "ref": {name: check["ref"] for name, check in checks.items()},
        "got": {name: check["got"] for name, check in checks.items()},
        "rel_error": {name: check["rel_error"] for name, check in checks.items()},
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": case["tolerance"]["quantity"],
            "self_anchored_rule": "for ref==0 entries the measured relative L2 "
                                  "error itself must be <= rel_tol",
        },
        "repro_cmd": "python benchmarks/DG-NS-2D-SHEAR-WAVE/run.py "
                     "--runs 2x8xP1 2x12xP1 2x8xP2 --final-time 0.1",
        "artifacts": [
            "benchmarks/DG-NS-2D-SHEAR-WAVE/case.json",
            "benchmarks/DG-NS-2D-SHEAR-WAVE/results.json",
            "benchmarks/DG-NS-2D-SHEAR-WAVE/run.py",
        ],
        "notes": (
            "Reference values verified before the run: exp(-0.05*(2*pi)^2*0.1) "
            "recomputed = 0.8208687174155399 (machine-precision match); "
            "self-anchored error locators match validation/ns_dg_2d/summary.json "
            "(P1 (2,8) 2.252181e-2, P1 (2,12) 9.867212e-3, order 2.035; P2 (2,8) "
            "2.15e-3 consistent with (2,6) P2 4.97e-3 under design-order-3 "
            "scaling). Decay/amplitude gated on the worst run. "
            f"Reproducibility vs smoke run (rel deviation): "
            + ", ".join(f"{key} {value:+.2e}" for key, value in reproducibility.items())
        ),
    }
    (CASE_DIR / "verdict.json").write_text(json.dumps(out_verdict, indent=2) + "\n")

    print(f"\n{verdict}: " + "; ".join(
        f"{name} got={check['got']:.6g} ref={check['ref']:.6g}"
        + ("" if check["rel_error"] is None else f" rel_err={check['rel_error']:.3g}")
        + ("" if check["pass"] else " ** OVER TOLERANCE **")
        for name, check in checks.items()), flush=True)
    print(f"results -> {CASE_DIR / 'results.json'}\n"
          f"verdict -> {CASE_DIR / 'verdict.json'}", flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
