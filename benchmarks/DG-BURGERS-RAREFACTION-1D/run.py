#!/usr/bin/env python3
"""One-shot reproducibility runner for the DG-BURGERS-RAREFACTION-1D benchmark.

Usage (from the repository root):

    PYTHONPATH=. python3 benchmarks/DG-BURGERS-RAREFACTION-1D/run.py

Solves the inviscid Burgers equation

    u_t + (u^2/2)_x = 0

with the modal DG solver of :mod:`tensordg.burgers_shock_1d` (Rusanov
interface flux, SSP-RK3 time stepping, no limiter) on the centred rarefaction
Riemann data ``u_L = 0 < u_R = 1`` at ``x0 = 0`` on the domain ``[-1, 2]``,
and compares against the exact self-similar fan

    u(x, t) = 0        x < 0
             x / t      0 < x < t
             1          x > t

(Whitham 1974, *Linear and Nonlinear Waves*, Ch. 2).  The fan is continuous
with a slope kink at the two edges, so no shock-capturing limiter is applied:
the unlimited P2 modal DG is the design-order configuration for this regime.

Writes ``results.json`` (all raw numbers, zero hand-copy) and ``verdict.json``
(PASS/FAIL against the pre-declared references of ``case.json``) into the
case directory, plus ``field_data.npz`` and the report figures.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

case_dir = Path(__file__).resolve().parent
repo_root = case_dir.parent.parent
sys.path.insert(0, str(repo_root))

import torch  # noqa: E402

from tensordg.burgers_shock_1d import (  # noqa: E402
    RiemannData,
    exact_solution,
    solve_burgers_shock,
)

# ---------------------------------------------------------------------------
# measurement helpers
# ---------------------------------------------------------------------------

def _legendre_values(xi: float, degree: int) -> list[float]:
    """Unnormalised Legendre values P_0(xi) .. P_degree(xi)."""
    out = []
    for k in range(degree + 1):
        poly = np.zeros(k + 1)
        poly[-1] = 1.0
        out.append(float(np.polynomial.legendre.legval(xi, poly)))
    return out


def evaluate_quadrature(coeff: torch.Tensor, x: torch.Tensor, dx: float,
                        degree: int, nq: int) -> tuple[torch.Tensor, torch.Tensor]:
    """DG field at Gauss-Lobatto-free Gauss points of every cell.

    Returns ``(xq, u)`` with shapes ``(ncells, nq)``.
    """
    nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
    nodes = torch.as_tensor(nodes_np, device=coeff.device, dtype=coeff.dtype)
    basis = []
    for k in range(degree + 1):
        poly = np.zeros(k + 1)
        poly[-1] = 1.0
        basis.append(torch.as_tensor(
            np.polynomial.legendre.legval(nodes_np, poly),
            device=coeff.device, dtype=coeff.dtype,
        ))
    phi = torch.stack(basis, dim=1)
    u = coeff @ phi.T
    xq = x[:, None] + 0.5 * dx * nodes[None, :]
    return xq, u


def relative_l2_error(coeff: torch.Tensor, x: torch.Tensor, dx: float,
                      degree: int, final_time: float,
                      data: RiemannData) -> dict:
    """Relative L2 error of the DG field against the exact entropy solution."""
    nq = 2 * degree + 3
    nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
    weights = torch.as_tensor(weights_np, device=coeff.device, dtype=coeff.dtype)
    xq, u_num = evaluate_quadrature(coeff, x, dx, degree, nq)
    u_ex = exact_solution(xq, final_time, data)
    err2 = 0.5 * dx * torch.sum(weights[None, :] * (u_num - u_ex) ** 2)
    norm2 = 0.5 * dx * torch.sum(weights[None, :] * u_ex ** 2)
    return {
        "relative_l2": float(torch.sqrt(err2 / norm2)),
        "absolute_l2": float(torch.sqrt(err2)),
        "exact_l2_norm": float(torch.sqrt(norm2)),
    }


def point_value(coeff: torch.Tensor, x: torch.Tensor, dx: float, degree: int,
                target: float) -> dict:
    """DG point value at ``target``.

    If ``target`` lies strictly inside a cell the modal polynomial is
    evaluated there.  If it lies on a cell interface (as x = 0.5 does for the
    documented 200-cell mesh) the value is the average of the two one-sided
    traces -- the standard DG interface value.
    """
    lower = float(x[0]) - 0.5 * dx
    i = int(math.floor((target - lower) / dx))
    xi = (target - (lower + (i + 0.5) * dx)) / (0.5 * dx)
    if abs(xi) < 1.0 - 1e-12:  # interior of cell i
        c = coeff[i].tolist()
        val = sum(c[k] * v for k, v in enumerate(_legendre_values(xi, degree)))
        return {"value": val, "mode": "interior", "cell": i}
    # interface: average of right trace of cell i-1 and left trace of cell i
    c_l = coeff[i - 1].tolist()
    c_r = coeff[i].tolist()
    v_l = sum(c_l[k] * v for k, v in enumerate(_legendre_values(1.0, degree)))
    v_r = sum(c_r[k] * v for k, v in enumerate(_legendre_values(-1.0, degree)))
    return {"value": 0.5 * (v_l + v_r), "mode": "interface_average",
            "left_trace": v_l, "right_trace": v_r,
            "trace_disagreement": abs(v_l - v_r),
            "cell_left": i - 1, "cell_right": i}


# ---------------------------------------------------------------------------
# case driver
# ---------------------------------------------------------------------------

def run_case(ncells: int, degree: int, final_time: float, cfl: float,
             lower: float, upper: float, data: RiemannData) -> dict:
    """One DG march plus all measurements of the benchmark."""
    t0 = time.time()
    x, coeff, meta = solve_burgers_shock(
        ncells=ncells, degree=degree, final_time=final_time, cfl=cfl,
        flux="rusanov", limiter=None, data=data, periodic=False,
        lower=lower, upper=upper, device="cpu", dtype=torch.float64,
    )
    elapsed = time.time() - t0
    dx = meta["dx"]
    l2 = relative_l2_error(coeff, x, dx, degree, final_time, data)
    pv = point_value(coeff, x, dx, degree, 0.5)
    nq = 2 * degree + 3
    xq, u_num = evaluate_quadrature(coeff, x, dx, degree, nq)
    u_ex = exact_solution(xq, final_time, data)
    pointwise = (u_num - u_ex).abs()
    return {
        "ncells": ncells,
        "degree": degree,
        "final_time": final_time,
        "cfl": cfl,
        "flux": "rusanov",
        "limiter": None,
        "steps": int(meta["steps"]),
        "dt": float(meta["dt"]),
        "compute_time_s": round(elapsed, 3),
        "relative_l2_error": l2["relative_l2"],
        "absolute_l2_error": l2["absolute_l2"],
        "exact_l2_norm": l2["exact_l2_norm"],
        "point_value_x0p5": pv["value"],
        "point_value_mode": pv["mode"],
        "point_value_rel_error": abs(pv["value"] - 0.5) / 0.5,
        "trace_disagreement": pv.get("trace_disagreement"),
        "max_pointwise_error": float(pointwise.max()),
        "u_dg_min": float(u_num.min()),
        "u_dg_max": float(u_num.max()),
        "x": x.detach().cpu().numpy(),
        "coeff": coeff.detach().cpu().numpy(),
    }


def observed_order(runs: list[dict], key: str) -> dict:
    """Observed convergence order of ``key`` across the mesh ladder."""
    orders = {}
    for prev, cur in zip(runs, runs[1:]):
        e0, e1 = prev[key], cur[key]
        if e0 > 0.0 and e1 > 0.0:
            h_ratio = math.log2(cur["ncells"] / prev["ncells"])
            orders[f"{prev['ncells']}->{cur['ncells']}"] = round(
                math.log2(e0 / e1) / h_ratio, 3)
    return orders


def main() -> int:
    cfg = json.loads((case_dir / "case.json").read_text())
    p = cfg["params"]
    data = RiemannData(u_left=float(p["u_left"]), u_right=float(p["u_right"]),
                       x0=0.0)
    lower, upper = (float(v) for v in p["domain"])
    degree = int(p["degree"])
    final_time = float(p["final_time"])
    cfl = float(p["cfl"])
    ncells = int(p["ncells"])

    print(f"[1/4] documented case: ncells={ncells} P{degree} cfl={cfl} "
          f"t={final_time} domain=[{lower}, {upper}]", flush=True)
    doc = run_case(ncells, degree, final_time, cfl, lower, upper, data)

    print("[2/4] convergence ladder ncells = 50, 100, 200 (P2, cfl=0.4)",
          flush=True)
    ladder = [run_case(nc, degree, final_time, cfl, lower, upper, data)
              for nc in (50, 100, 200)]
    ladder_orders = observed_order(ladder, "relative_l2_error")

    print("[3/4] CFL sensitivity cfl = 0.2, 0.4 (ncells=200, P2)", flush=True)
    cfl_runs = [run_case(ncells, degree, final_time, c, lower, upper, data)
                for c in (0.2, 0.4)]

    # ------------------------------------------------------------------
    # verdict against the pre-declared references of case.json
    # ------------------------------------------------------------------
    rel_tol = float(cfg["tolerance"]["rel_tol"])
    ref_l2 = cfg["ref"][0]   # relative L2 error, design value 0.0 (target)
    ref_pt = cfg["ref"][1]   # fan value at (0.5, 1.0) = 0.5

    got_l2 = doc["relative_l2_error"]
    got_pt = doc["point_value_x0p5"]
    rel_err_l2 = got_l2  # ref value is 0.0 (ideal); the check is got <= rel_tol
    rel_err_pt = abs(got_pt - float(ref_pt["value"])) / abs(float(ref_pt["value"]))

    checks = {
        "relative_l2_error": {
            "ref": float(ref_l2["value"]),
            "got": got_l2,
            "rel_error": rel_err_l2,
            "tolerance": rel_tol,
            "pass": bool(got_l2 <= rel_tol),
            "note": ("design value 0.0 is the ideal (exact-solver) target; "
                     "the pre-declared check is got <= rel_tol"),
        },
        "fan_value_x0p5_t1": {
            "ref": float(ref_pt["value"]),
            "got": got_pt,
            "rel_error": rel_err_pt,
            "tolerance": rel_tol,
            "pass": bool(rel_err_pt <= rel_tol),
            "note": (f"DG point value at the cell interface x=0.5 "
                     f"({doc['point_value_mode']})"),
        },
    }
    verdict = "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"

    results = {
        "case_key": cfg["code"],
        "mission_id": "m31941",
        "round": 1,
        "solver": {
            "module": "tensordg.burgers_shock_1d.solve_burgers_shock",
            "flux": "rusanov",
            "time_stepping": "SSP-RK3 (3 stages, as implemented in the solver)",
            "limiter": None,
            "dtype": "float64",
            "device": "cpu",
            "note": ("case.json names 'tensordg.burgers_1d (Rusanov flux)'; "
                     "that module is the smooth periodic sine case and cannot "
                     "express Riemann data. The Rusanov-flux modal DG solver "
                     "for Riemann data is tensordg.burgers_shock_1d, which is "
                     "what is used here (same flux, same SSP-RK3)."),
        },
        "parameters": {
            "ncells": doc["ncells"], "degree": doc["degree"],
            "final_time": doc["final_time"], "cfl": doc["cfl"],
            "domain": [lower, upper],
            "u_left": data.u_left, "u_right": data.u_right, "x0": data.x0,
            "flux": doc["flux"], "limiter": doc["limiter"],
        },
        "documented_case": {k: v for k, v in doc.items()
                            if k not in ("x", "coeff")},
        "convergence_ladder": [
            {k: v for k, v in r.items() if k not in ("x", "coeff")}
            for r in ladder
        ],
        "convergence_orders_relative_l2": ladder_orders,
        "cfl_sensitivity": [
            {k: v for k, v in r.items() if k not in ("x", "coeff")}
            for r in cfl_runs
        ],
        "reference_audit": {
            "relative_l2_error": {
                "design_value": float(ref_l2["value"]),
                "status": "confirmed-as-target",
                "note": ("0.0 is the ideal value of the error itself; the "
                         "pre-declared acceptance is got <= rel_tol = "
                         f"{rel_tol} (Whitham 1974 Ch. 2 fan)."),
            },
            "fan_value_x0p5_t1": {
                "design_value": float(ref_pt["value"]),
                "status": "confirmed",
                "note": ("analytic: at t=1.0 the point x=0.5 lies inside the "
                         "fan (0 < 0.5 < 1), so u = x/t = 0.5 exactly "
                         "(Whitham 1974 Ch. 2)."),
            },
        },
        "checks": checks,
        "verdict": verdict,
    }

    (case_dir / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": "m31941",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "relative_l2_error": float(ref_l2["value"]),
            "fan_value_x0p5_t1": float(ref_pt["value"]),
        },
        "got": {
            "relative_l2_error": got_l2,
            "fan_value_x0p5_t1": got_pt,
        },
        "rel_error": {
            "relative_l2_error": rel_err_l2,
            "fan_value_x0p5_t1": rel_err_pt,
        },
        "tolerance": dict(cfg["tolerance"]),
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-BURGERS-RAREFACTION-1D/run.py",
        "artifacts": [
            "benchmarks/DG-BURGERS-RAREFACTION-1D/case.json",
            "benchmarks/DG-BURGERS-RAREFACTION-1D/run.py",
            "benchmarks/DG-BURGERS-RAREFACTION-1D/results.json",
            "benchmarks/DG-BURGERS-RAREFACTION-1D/verdict.json",
            "benchmarks/DG-BURGERS-RAREFACTION-1D/field_data.npz",
            "benchmarks/DG-BURGERS-RAREFACTION-1D/fig_field.png",
            "benchmarks/DG-BURGERS-RAREFACTION-1D/fig_convergence.png",
        ],
        "notes": (
            "REFERENCE AUDIT: both design references confirmed. (1) The "
            "relative-L2 reference 0.0 is the ideal error target; the "
            "pre-declared check is got <= 0.03. (2) u(0.5, 1.0) = 0.5 is "
            "analytic (x/t inside the fan, Whitham 1974 Ch. 2). SOLVER "
            "NOTE: case.json names 'tensordg.burgers_1d (Rusanov flux)'; "
            "that module only handles the smooth periodic sine case, so the "
            "Rusanov-flux modal DG solver for Riemann data, "
            "tensordg.burgers_shock_1d.solve_burgers_shock (same flux, same "
            "SSP-RK3, no limiter), is used. The DG point value at x=0.5 is "
            "the average of the two one-sided cell traces because x=0.5 "
            "coincides with a cell interface on the 200-cell mesh. "
            "Boundary ghost states (u_left=0 at x=-1, u_right=1 at x=2) "
            "match the exact boundary values at t=1.0, so the non-periodic "
            "run is consistent with the exact solution."
        ),
    }
    (case_dir / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    # ------------------------------------------------------------------
    # field dump + figures
    # ------------------------------------------------------------------
    nq = 2 * degree + 3
    xq, u_num = evaluate_quadrature(torch.as_tensor(doc["coeff"]),
                                    torch.as_tensor(doc["x"]),
                                    doc["x"][1] - doc["x"][0], degree, nq)
    u_ex = exact_solution(xq, final_time, data)
    xs_np = xq.detach().cpu().numpy().reshape(-1)
    us_np = u_num.detach().cpu().numpy().reshape(-1)
    ue_np = u_ex.detach().cpu().numpy().reshape(-1)
    np.savez_compressed(
        case_dir / "field_data.npz",
        x=xs_np, u_dg=us_np, u_exact=ue_np,
        ncells=ncells, degree=degree, final_time=final_time, cfl=cfl,
    )

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs, us, ue = xs_np, us_np, ue_np

        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=140)
        ax.plot(xs, ue, "k-", lw=1.6, label="exact fan $u=x/t$")
        ax.plot(xs, us, "b.", ms=2.2, alpha=0.7, label="DG P2 (Rusanov)")
        ax.set_xlabel("x")
        ax.set_ylabel("u")
        ax.set_title("Burgers rarefaction, t = 1.0, 200 cells P2, cfl = 0.4")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(case_dir / "fig_field.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=140)
        ax.loglog([r["ncells"] for r in ladder],
                 [r["relative_l2_error"] for r in ladder], "o-",
                 label="relative L2 error")
        ax.loglog([r["ncells"] for r in ladder],
                 [r["point_value_rel_error"] for r in ladder], "s--",
                 label="|u(0.5)-0.5|/0.5")
        ax.axhline(rel_tol, color="r", ls=":", lw=1.2,
                   label=f"tolerance {rel_tol}")
        ax.set_xlabel("ncells")
        ax.set_ylabel("relative error")
        ax.set_title("Convergence ladder (P2, cfl = 0.4)")
        ax.legend()
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(case_dir / "fig_convergence.png")
        plt.close(fig)
        print("[4/4] figures written", flush=True)
    except Exception as exc:  # figures are report aids, not the verdict
        print(f"[4/4] figure generation skipped: {exc}", flush=True)

    print(f"verdict: {verdict}")
    print(f"  relative L2 error      = {got_l2:.6e}  (tol {rel_tol})")
    print(f"  u(0.5, 1.0)            = {got_pt:.6f}  (ref 0.5, "
          f"rel err {rel_err_pt:.3e})")
    print(f"  convergence orders     = {ladder_orders}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
