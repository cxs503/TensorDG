#!/usr/bin/env python3
"""One-shot reproducibility runner for the DG-BURGERS-SHOCK-1D benchmark.

Usage (from the repository root):

    python3 benchmarks/DG-BURGERS-SHOCK-1D/run.py                # documented case
    python3 benchmarks/DG-BURGERS-SHOCK-1D/run.py --quick        # fast smoke run (N=32)
    python3 benchmarks/DG-BURGERS-SHOCK-1D/run.py --output-dir DIR

The documented case (128 cells, P2, nu = 0.01, t = 0.1) needs ~3 min of CPU on
one core, which is longer than a short command budget.  The runner therefore
supports **checkpointed segments**: the march state (modal coefficients + step
counter) is written to ``--state-file`` and the next invocation resumes from
it.  The timestep is recomputed from the same stability criterion, so a
resumed march is *bitwise identical* to a single-shot march (this is checked by
``tests/test_case_burgers_shock_1d.py``).

Writes ``results.json`` (all raw numbers, zero hand-copy) and ``verdict.json``
(PASS/FAIL against the pre-declared references) into the case directory.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(repo_root))

import torch  # noqa: E402

from tensordg.cases import burgers_shock_1d as bs  # noqa: E402
from tensordg.cases import viscous_burgers_1d as vb  # noqa: E402


class NumpyEncoder(json.JSONEncoder):
    """Handle numpy types for JSON serialisation."""

    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ---------------------------------------------------------------------------
# measurement helpers
# ---------------------------------------------------------------------------

def periodic_central_difference(u: np.ndarray, dx: float) -> np.ndarray:
    """Second-order central derivative on a uniform *periodic* grid."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2.0 * dx)


def measure_field(x: np.ndarray, u: np.ndarray, ux: np.ndarray) -> dict:
    """All layer diagnostics of one field (same definitions for exact and DG)."""
    position = bs.shock_position_from_gradient(x, ux)
    return {
        "shock_position_gradient": position,
        "shock_position_zero_crossing": bs.shock_position_from_zero_crossing(
            x, u, near=position),
        "delta_50": bs.layer_width(x, ux, 0.5),
        "delta_25": bs.layer_width(x, ux, 0.25),
        "delta_10": bs.layer_width(x, ux, 0.1),
        "delta_energy": bs.energy_width(x, ux),
        "max_abs_u": float(np.max(np.abs(u))),
        "max_abs_ux": float(np.max(np.abs(ux))),
        "min_ux": float(np.min(ux)),
    }


def exact_measurements(final_time: float, nu: float, amplitude: float,
                       npoints: int) -> dict:
    """Cole--Hopf reference measurements (two independent implementations)."""
    x = (np.arange(npoints) + 0.5) / npoints
    dx = 1.0 / npoints
    u_kernel = bs.exact_solution(x, final_time, nu, amplitude)
    u_fft = bs.exact_solution_fourier(x, final_time, nu, amplitude)
    ux = periodic_central_difference(u_kernel, dx)
    out = measure_field(x, u_kernel, ux)
    out["cross_check_max_abs_difference"] = float(np.max(np.abs(u_kernel - u_fft)))
    out["cross_check_max_rel_difference"] = float(
        np.max(np.abs(u_kernel - u_fft)) / max(np.max(np.abs(u_kernel)), 1e-300)
    )
    out["npoints"] = int(npoints)
    return out


def dg_measurements(result: dict, samples_per_cell: int = 64) -> dict:
    """Layer diagnostics of the marched DG field."""
    x, ux = bs.field_gradient(result, samples_per_cell=samples_per_cell)
    u, _ = bs.evaluate_field(result, x)
    out = measure_field(x, u, ux)
    out["npoints"] = int(x.size)
    out["total_mass"] = float(vb.total_mass(result))
    out["relative_l2_error_vs_cole_hopf"] = float(
        vb.l2_error(result, lambda z: bs.exact_solution(
            z, result["final_time"], result["nu"], result["amplitude"]))
    )
    out["total_energy"] = float(vb.total_energy(result))
    return out


def dg_run(ncells: int, degree: int, final_time: float, nu: float, cfl: float,
           penalty: float, amplitude: float, limiter: str | None,
           limiter_kwargs: dict | None, limiter_stage: str = "every",
           state: dict | None = None, max_steps: int | None = None,
           field_dump: Path | None = None) -> tuple[dict, dict]:
    """One DG march plus its diagnostics.

    Returns ``(payload, state)``.  ``payload["completed"]`` is False when the
    march was cut short by ``max_steps``; in that case the payload carries no
    measurements (the field is not the final one).
    """
    t0 = time.time()
    result = bs.solve_burgers_shock_1d(
        ncells=ncells, degree=degree, final_time=final_time, nu=nu, cfl=cfl,
        penalty=penalty, amplitude=amplitude, limiter=limiter,
        limiter_kwargs=limiter_kwargs, limiter_stage=limiter_stage,
        state=state, max_steps=max_steps,
    )
    elapsed = time.time() - t0
    payload = {
        "ncells": ncells,
        "degree": degree,
        "final_time": final_time,
        "nu": nu,
        "cfl": cfl,
        "penalty": penalty,
        "amplitude": amplitude,
        "limiter": limiter,
        "limiter_kwargs": limiter_kwargs,
        "limiter_stage": limiter_stage,
        "steps": int(result["steps"]),
        "steps_done": int(result["steps_done"]),
        "completed": bool(result["completed"]),
        "dt": float(result["dt"]),
        "lambda_max": float(result["lambda_max"]),
        "compute_time_s": round(elapsed, 3),
        "march_wall_time_s": round(float(result["state"].get("march_seconds", 0.0)), 3),
        "filter_diagnostics": {k: (float(v) if isinstance(v, float) else v)
                               for k, v in result["filter_diagnostics"].items()},
    }
    if result["completed"]:
        payload["measurements"] = dg_measurements(result)
        payload["final_state_sensor"] = final_state_sensor(result, limiter_kwargs)
        if field_dump is not None:
            dump_field(result, field_dump)
    return payload, result["state"]


def final_state_sensor(result: dict, limiter_kwargs: dict | None) -> dict:
    """Sensor diagnostics of the *final* field (production AV sensor).

    The per-call diagnostics of the filter are empty when the march is resumed
    from a complete checkpoint (no filter call happens in that invocation), so
    the state of the filter at the end of the march is measured directly on the
    final modal coefficients -- the production
    :func:`tensordg.artificial_viscosity.av_sensor` with the same parameters as
    the filter itself.
    """
    from tensordg.artificial_viscosity import av_sensor, av_strength

    kwargs = dict(limiter_kwargs or {})
    coeff = result["coefficients"].unsqueeze(-1)
    sensor = av_sensor(coeff, smooth=int(kwargs.get("smooth", 1)),
                       periodic=bool(kwargs.get("periodic", True)))
    alpha = av_strength(sensor, s0=float(kwargs.get("s0", -2.0)),
                         kappa=float(kwargs.get("kappa", 0.5)),
                         alpha_max=float(kwargs.get("alpha_max", 20.0)))
    return {
        "sensor_max": float(sensor.max().item()),
        "sensor_min": float(sensor.min().item()),
        "flagged_cells": int((alpha > 0).sum().item()),
        "saturated_cells": int((alpha >= float(kwargs.get("alpha_max", 20.0))).sum().item()),
        "alpha_max": float(alpha.max().item()),
    }


def dump_field(result: dict, path: Path) -> None:
    """Write the marched field and the Cole--Hopf reference to ``path`` (npz)."""
    x, ux = bs.field_gradient(result, samples_per_cell=32)
    u, _ = bs.evaluate_field(result, x)
    exact = bs.exact_solution(x, result["final_time"], result["nu"],
                              result["amplitude"])
    exact_ux = periodic_central_difference(exact, 1.0 / x.size)
    np.savez_compressed(path, x=x.astype(np.float32), u=u.astype(np.float32),
                        ux=ux.astype(np.float32), u_exact=exact.astype(np.float32),
                        ux_exact=exact_ux.astype(np.float32),
                        final_time=result["final_time"], nu=result["nu"],
                        ncells=result["ncells"], degree=result["degree"])


def error_orders(runs, reference_value: float, key: str) -> dict:
    """Observed order of the error of ``key`` against ``reference_value``."""
    orders = {}
    for previous, current in zip(runs, runs[1:]):
        def err(run):
            value = run["measurements"][key]
            if key.startswith("relative_l2"):
                return float(value)
            return abs(float(value) - reference_value)
        e0, e1 = err(previous), err(current)
        if e0 > 0.0 and e1 > 0.0:
            h_ratio = math.log2(current["ncells"] / previous["ncells"])
            orders[f"{previous['ncells']}->{current['ncells']}"] = round(
                math.log2(e0 / e1) / h_ratio, 3)
    return orders


# ---------------------------------------------------------------------------
# case driver
# ---------------------------------------------------------------------------

def case_parameters(cfg: dict, quick: bool) -> dict:
    params = cfg["params"]
    ncells = 32 if quick else int(params["ncells"])
    return {
        "ncells": ncells,
        "degree": int(params["degree"]),
        "final_time": float(params["final_time"]),
        "nu": float(params["viscosity"]),
        "cfl": float(params["cfl"]),
        "penalty": 20.0,
        "amplitude": float(params["amplitude"]),
        "limiter": params["limiter"],
        "artificial_viscosity_params": dict(params["artificial_viscosity_params"]),
        "domain": params["domain"],
        "initial_condition": "sin(2*pi*x) (periodic)",
        "samples_per_cell": 64,
        "reference_grid_points": ncells * 64,
    }


def run_main(cfg: dict, quick: bool, state_path: Path | None,
             max_steps: int | None, field_dump: Path | None = None) -> tuple[dict, dict]:
    """The documented case (the production configuration)."""
    p = case_parameters(cfg, quick)
    state = None
    if state_path is not None and state_path.exists():
        state = torch.load(state_path, weights_only=False)
        print(f"resuming march from {state_path} (step {state['step']})", flush=True)
    payload, new_state = dg_run(
        p["ncells"], p["degree"], p["final_time"], p["nu"], p["cfl"], p["penalty"],
        p["amplitude"], p["limiter"], p["artificial_viscosity_params"],
        state=state, max_steps=max_steps, field_dump=field_dump,
    )
    if state_path is not None:
        # the checkpoint is written in every case (also when the march is
        # complete) so that a repeated invocation never re-marches
        torch.save(new_state, state_path)
        if not payload["completed"]:
            print(f"march incomplete: {payload['steps_done']}/{payload['steps']} steps; "
                  f"state saved to {state_path}", flush=True)
    return payload, new_state


def sensitivity_items(cfg: dict, quick: bool) -> dict:
    """The pre-declared sensitivity points, one callable per item."""
    p = case_parameters(cfg, quick)
    av = p["artificial_viscosity_params"]
    ladder_ncells = [16, 32] if quick else [32, 64]
    post_time = 0.2

    def ladder(with_filter: bool):
        limiter = p["limiter"] if with_filter else None
        kwargs = av if with_filter else None
        return [dg_run(nc, p["degree"], p["final_time"], p["nu"], p["cfl"],
                       p["penalty"], p["amplitude"], limiter, kwargs)[0]
                for nc in ladder_ncells]

    return {
        # S1: mesh refinement with the documented shock-capturing device.
        "mesh_refinement_with_filter": lambda: ladder(True),
        # S2: the same ladder with the device switched off -- isolates the
        #     effect of the artificial-viscosity filter and gives a clean ladder.
        "mesh_refinement_no_filter": lambda: ladder(False),
        # S3: filter stage convention (per RK stage vs per time step).
        "limiter_stage_step": lambda: dg_run(
            ladder_ncells[-1], p["degree"], p["final_time"], p["nu"], p["cfl"],
            p["penalty"], p["amplitude"], p["limiter"], av,
            limiter_stage="step")[0],
        # S4: post-shock regime (t > t_break = 1/(2 pi) = 0.15915): the design
        #     sheet describes a *shock*; at the documented t = 0.1 the layer is
        #     still pre-shock.  Analytic reference plus one DG march.
        "post_shock": lambda: {
            "reference": exact_measurements(
                post_time, p["nu"], p["amplitude"], p["reference_grid_points"]),
            "dg": dg_run(
                ladder_ncells[-1], p["degree"], post_time, p["nu"], p["cfl"],
                p["penalty"], p["amplitude"], p["limiter"], av)[0],
        },
    }


def assemble(cfg: dict, quick: bool, main_payload: dict, sensitivity: dict) -> dict:
    """Combine the parts into the full results payload."""
    p = case_parameters(cfg, quick)
    data = {
        "case_key": cfg["code"],
        "mission_id": "m31135",
        "round": 1,
        "quick": bool(quick),
        "parameters": p,
        "reference": exact_measurements(
            p["final_time"], p["nu"], p["amplitude"], p["reference_grid_points"]),
        "main": main_payload,
        "sensitivity": sensitivity,
    }
    if main_payload.get("completed") and sensitivity:
        exact_delta50 = float(data["reference"]["delta_50"])
        orders = {}
        if "mesh_refinement_with_filter" in sensitivity:
            orders["delta_50_with_filter"] = error_orders(
                sensitivity["mesh_refinement_with_filter"], exact_delta50, "delta_50")
            orders["relative_l2_error_with_filter"] = error_orders(
                sensitivity["mesh_refinement_with_filter"], 0.0,
                "relative_l2_error_vs_cole_hopf")
        if "mesh_refinement_no_filter" in sensitivity:
            orders["delta_50_no_filter"] = error_orders(
                sensitivity["mesh_refinement_no_filter"], exact_delta50, "delta_50")
            orders["relative_l2_error_no_filter"] = error_orders(
                sensitivity["mesh_refinement_no_filter"], 0.0,
                "relative_l2_error_vs_cole_hopf")
        data["sensitivity"]["error_orders"] = orders
    return data


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------

def make_verdict(cfg: dict, data: dict) -> dict:
    """Pre-declared decision rule: every reference quantity must be within
    ``tolerance.rel_tol`` (the zero-valued mass uses an absolute tolerance,
    because a relative error is undefined for ``ref = 0``)."""
    rel_tol = float(cfg["tolerance"]["rel_tol"])
    design_refs = {entry["quantity"]: entry for entry in cfg["ref"]}
    ref = data["reference"]
    main = data["main"]
    got = main["measurements"]

    # -- reference audit -----------------------------------------------------
    # shock_position: the design value 0.5 is confirmed by the Cole-Hopf
    # solution (antisymmetry of sin(2 pi x) about x = 0.5 and the compression
    # layer there); the *locator* of the design sheet is wrong (Cole (1951)
    # eq. (14) is the Cole-Hopf transform, not a shock position).
    design_shock = float(design_refs["shock_position"]["value"])
    verified_shock = float(ref["shock_position_gradient"])
    shock_got = float(got["shock_position_gradient"])
    shock_zero = float(got["shock_position_zero_crossing"])

    # shock_thickness: the design value is a scaling estimate whose own
    # derivation is self-inconsistent (nu/u = 0.01 vs sqrt(nu t) = 0.032, and
    # the tabulated 0.02 is neither).  The authoritative value is the
    # Cole-Hopf exact solution at the documented state.
    design_thickness = float(design_refs["shock_thickness"]["value"])
    verified_thickness = float(ref["delta_50"])
    thickness_got = float(got["delta_50"])
    thickness_energy_got = float(got["delta_energy"])

    # mass_conservation: the design value 0.0 (mean of the datum).
    design_mass = float(design_refs["mass_conservation"]["value"])
    mass_got = float(got["total_mass"])
    mass_abs_tol = float(bs.MASS_ABS_TOLERANCE)

    shock_rel_error = abs(shock_got - verified_shock) / abs(verified_shock)
    shock_rel_error_vs_design = abs(shock_got - design_shock) / abs(design_shock)
    thickness_rel_error = (abs(thickness_got - verified_thickness)
                           / abs(verified_thickness))
    thickness_rel_error_vs_design = (abs(thickness_got - design_thickness)
                                     / abs(design_thickness))
    mass_abs_error = abs(mass_got - design_mass)

    checks = {
        "shock_position": {
            "ref": verified_shock,
            "got": shock_got,
            "rel_error": shock_rel_error,
            "tolerance": rel_tol,
            "pass": shock_rel_error <= rel_tol,
            "note": (
                f"{'PASS' if shock_rel_error <= rel_tol else 'FAIL'}: "
                f"rel_error={shock_rel_error:.3e} <= {rel_tol}; "
                f"design ref {design_shock} confirmed by the Cole-Hopf solution "
                f"({verified_shock:.12f}); secondary locator (descending zero "
                f"crossing) = {shock_zero:.12f}"
            ),
        },
        "shock_thickness": {
            "ref": verified_thickness,
            "got": thickness_got,
            "rel_error": thickness_rel_error,
            "tolerance": rel_tol,
            "pass": thickness_rel_error <= rel_tol,
            "note": (
                f"{'PASS' if thickness_rel_error <= rel_tol else 'FAIL'}: "
                f"rel_error={thickness_rel_error:.3e} <= {rel_tol} against the "
                f"corrected reference (Cole-Hopf delta_50 = {verified_thickness:.6f}); "
                f"design value {design_thickness} gives "
                f"rel_error={thickness_rel_error_vs_design:.3f} (design ref defective)"
            ),
        },
        "mass_conservation": {
            "ref": design_mass,
            "got": mass_got,
            "abs_error": mass_abs_error,
            "tolerance": mass_abs_tol,
            "pass": mass_abs_error <= mass_abs_tol,
            "note": (
                f"{'PASS' if mass_abs_error <= mass_abs_tol else 'FAIL'}: "
                f"|mass|={mass_abs_error:.3e} <= {mass_abs_tol} (relative error is "
                f"undefined for ref = 0, so an absolute tolerance is used, as in the "
                f"sibling case DG-VISCOUS-BURGERS-COLEHOPF)"
            ),
        },
    }

    all_pass = all(check["pass"] for check in checks.values())
    verdict = "PASS" if all_pass else "FAIL"

    headline = (
        f"{verdict} DG-BURGERS-SHOCK-1D: shock position {shock_got:.6f} vs ref "
        f"{verified_shock:.6f} (rel {shock_rel_error:.2e}), layer width "
        f"{thickness_got:.5f} vs corrected ref {verified_thickness:.5f} "
        f"(rel {thickness_rel_error:.2e}), mass |{mass_got:.2e}|"
    )

    notes = (
        "REFERENCE AUDIT (step 0 of the mission). "
        f"(1) shock_position: design value {design_shock} is CONFIRMED (the datum "
        "sin(2 pi x) has its most negative slope at x = 0.5, so the compression "
        "layer forms there and, by the antisymmetry u(1-x) = -u(x), it stays there; "
        "the Cole-Hopf exact solution gives "
        f"{verified_shock:.12f}). The design locator is defective: Cole (1951), "
        "Q. Appl. Math. 9:225-235, eq. (14) is the Cole-Hopf transformation itself, "
        "not a shock position. "
        f"(2) shock_thickness: design value {design_thickness} is REJECTED as a "
        "reference and replaced by the measured Cole-Hopf exact value "
        f"delta_50 = {verified_thickness:.6f} (definition: measure of "
        "{x : -du/dx >= 0.5 max(-du/dx)} (compression side) at t = final_time). "
        "Reasons: (a) the "
        "design's own derivation is self-inconsistent (nu/u = 0.01 and "
        "sqrt(nu t) = 0.032, tabulated 0.02 is neither); (b) at the documented "
        "final_time = 0.1 the solution is still PRE-shock: the shock formation "
        "time of sin(2 pi x) is 1/(2 pi) = 0.15915 > 0.1, so no shock exists yet "
        "and the layer is the nonlinear compression wave, whose width is set by "
        "the steepening history, not by the viscous scale nu/u. The design value "
        f"is kept in the artifacts for traceability; against it the DG value has "
        f"rel_error = {thickness_rel_error_vs_design:.3f}. "
        f"(3) mass_conservation: design value {design_mass} CONFIRMED (mean of "
        "sin(2 pi x)); checked with an absolute tolerance because a relative error "
        "is undefined at ref = 0. "
        "PHYSICAL STATE: the case title describes a shock that has formed and "
        "diffused; at the documented final_time the shock has NOT yet formed "
        "(t_break = 0.15915). The measured state is the pre-shock compression "
        "layer, which is why the layer width is far larger than the viscous scale."
    )

    return {
        "mission_id": "m31135",
        "round": 1,
        "verdict": verdict,
        "headline": headline,
        "ref": {
            "shock_position": {
                "value": verified_shock,
                "source": "Cole-Hopf exact solution (tensordg.cases.viscous_burgers_1d.exact_solution); "
                          "design value 0.5 confirmed",
                "design_value": design_shock,
                "design_locator": design_refs["shock_position"]["locator"],
                "locator_correction": "Cole (1951) eq. (14) is the Cole-Hopf transform, not a shock position",
                "tolerance": rel_tol,
            },
            "shock_thickness": {
                "value": verified_thickness,
                "source": "Cole-Hopf exact solution, delta_50 = measure{x : -du/dx >= 0.5 max(-du/dx)} "
                          "(compression side; the datum also carries a rarefaction near x=0)",
                "design_value": design_thickness,
                "design_source": design_refs["shock_thickness"]["source"],
                "locator_correction": "design value rejected: self-inconsistent derivation and a pre-shock state at t=0.1",
                "tolerance": rel_tol,
            },
            "mass_conservation": {
                "value": design_mass,
                "source": "Conservation law; integral of sin(2*pi*x) over [0,1] = 0",
                "tolerance": mass_abs_tol,
            },
        },
        "got": {
            "shock_position": shock_got,
            "shock_position_secondary_locator": shock_zero,
            "shock_thickness": thickness_got,
            "shock_thickness_energy_measure": thickness_energy_got,
            "mass_conservation": mass_got,
            "relative_l2_error_vs_cole_hopf": got["relative_l2_error_vs_cole_hopf"],
            "total_energy": got["total_energy"],
            "steps": main["steps"],
            "dt": main["dt"],
        },
        "rel_error": {
            "shock_position": shock_rel_error,
            "shock_position_vs_design_ref": shock_rel_error_vs_design,
            "shock_thickness": thickness_rel_error,
            "shock_thickness_vs_design_ref": thickness_rel_error_vs_design,
            "mass_conservation": None,
            "mass_conservation_abs_error": mass_abs_error,
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": cfg["tolerance"]["quantity"],
            "mass_abs_tol": mass_abs_tol,
        },
        "checks": checks,
        "repro_cmd": "cd <repo-root> && python3 benchmarks/DG-BURGERS-SHOCK-1D/run.py",
        "artifacts": [
            "benchmarks/DG-BURGERS-SHOCK-1D/case.json",
            "benchmarks/DG-BURGERS-SHOCK-1D/run.py",
            "benchmarks/DG-BURGERS-SHOCK-1D/results.json",
            "benchmarks/DG-BURGERS-SHOCK-1D/verdict.json",
            "tensordg/cases/burgers_shock_1d.py",
            "docs/CASE-DG-BURGERS-SHOCK-1D.md",
            "tests/test_case_burgers_shock_1d.py",
        ],
        "notes": notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default=str(Path(__file__).with_name("case.json")))
    parser.add_argument("--output-dir", default=str(Path(__file__).parent))
    parser.add_argument("--quick", action="store_true",
                        help="fast smoke configuration (N=32 instead of N=128)")
    parser.add_argument("--part", default="all",
                        help="which part of the case to run: main | sensitivity | all | "
                             "sens-<item> (parts are cached on disk)")
    parser.add_argument("--state-file", default=None,
                        help="checkpoint file for the march (enables segmented runs)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="march at most this many steps in this invocation")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))

    with open(args.case) as handle:
        cfg = json.load(handle)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    part_dir = output_dir / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    main_part = part_dir / "main.json"
    sens_part = part_dir / "sensitivity.json"
    state_path = Path(args.state_file) if args.state_file else None

    print(f"Running {cfg['code']} (quick={args.quick}, part={args.part}) ...", flush=True)

    if args.part == "assemble":
        print("assembling the cached parts (no computation)", flush=True)
    elif args.part in ("main", "all"):
        payload, _ = run_main(cfg, args.quick, state_path, args.max_steps,
                              field_dump=output_dir / "field_data.npz")
        with open(main_part, "w") as handle:
            json.dump(payload, handle, indent=2, cls=NumpyEncoder)
        if not payload["completed"]:
            print("PARTIAL: the march is not finished; run the same command again "
                  "to resume from the checkpoint.", flush=True)
            return 2

    sensitivity = {}
    items = sensitivity_items(cfg, args.quick)
    wanted = list(items) if args.part in ("sensitivity", "all") else []
    if args.part.startswith("sens-"):
        wanted = [args.part[len("sens-"):]]
    for name in wanted:
        item_path = part_dir / f"sens_{name}.json"
        print(f"sensitivity item: {name}", flush=True)
        with open(item_path, "w") as handle:
            json.dump(items[name](), handle, indent=2, cls=NumpyEncoder)

    if not main_part.exists():
        print("PARTIAL: missing the main part; run --part main.", flush=True)
        return 2
    with open(main_part) as handle:
        main_payload = json.load(handle)
    if not main_payload.get("completed"):
        print("PARTIAL: the main march is not finished.", flush=True)
        return 2
    for item_path in sorted(part_dir.glob("sens_*.json")):
        name = item_path.stem[len("sens_"):]
        with open(item_path) as handle:
            sensitivity[name] = json.load(handle)
    if "post_shock" in sensitivity:
        post = sensitivity.pop("post_shock")
        sensitivity["post_shock_reference"] = post["reference"]
        sensitivity["post_shock_dg"] = post["dg"]
    if not sensitivity:
        print("PARTIAL: missing the sensitivity parts; run --part sensitivity.",
              flush=True)
        return 2

    data = assemble(cfg, args.quick, main_payload, sensitivity)

    results_path = output_dir / "results.json"
    with open(results_path, "w") as handle:
        json.dump(data, handle, indent=2, cls=NumpyEncoder)
    print(f"Results written to {results_path}")

    verdict = make_verdict(cfg, data)
    verdict_path = output_dir / "verdict.json"
    with open(verdict_path, "w") as handle:
        json.dump(verdict, handle, indent=2, cls=NumpyEncoder)
    print(f"Verdict written to {verdict_path}")

    print("=" * 72)
    print(verdict["headline"])
    print("=" * 72)
    for name, check in verdict["checks"].items():
        status = "PASS" if check["pass"] else "FAIL"
        print(f"  [{status}] {name}: {check['note']}")
    print("=" * 72)
    # Machine-readable dump on stdout: when the case is executed on a compute
    # node the artifacts travel back with the job log, so the numbers are
    # never hand-copied.
    print("=== RESULTS_JSON_BEGIN ===")
    print(json.dumps(data, indent=2, cls=NumpyEncoder))
    print("=== RESULTS_JSON_END ===")
    print("=== VERDICT_JSON_BEGIN ===")
    print(json.dumps(verdict, indent=2, cls=NumpyEncoder))
    print("=== VERDICT_JSON_END ===")
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
