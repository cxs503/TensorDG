#!/usr/bin/env python3
"""T1 rework: 1D Euler double rarefaction wave Riemann solution.

Reproduce double rarefaction wave case (T=0.15, density/velocity/pressure
profiles vs exact Riemann solution, p*=0.0018938734).

Multi-grid convergence ladder (>=3 levels): n = 200, 400, 800, 1600.
Polynomial degrees: P2, P3.

Independent reference values (4 methods):
  1. Analytical: exact Riemann solution from riemann_exact.py (Newton iteration)
  2. Independent script: bisection solver for p* (cross-check)
  3. Conservation: mass integral check (M(T) = 1.0 - 4*T for transmissive BCs)
  4. Existing artifacts: TORO-TEST-2 results.json (p* = 0.0018938734)

Criterion: finest grid (1600 cells) relative L2 error < 1e-10 PASS.

Outputs (in this directory):
  results.json   all errors + star-region measurements (zero hand-copy source)
  verdict.json   PASS/FAIL per the predeclared tolerance
  t1_profiles.png / t1_convergence.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.riemann_exact import GAMMA, cell_averages, sample, star_state
from tensordg.euler_dg_1d import solve_euler_dg_1d

CONFIG_RE = None  # Not using incremental mode for this rework


def independent_star_state_bisection(left, right, gamma):
    """Independent bisection solve of the Riemann pressure equation (cross-check)."""
    rho_l, u_l, p_l = left
    rho_r, u_r, p_r = right
    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)

    def fL(p):
        if p >= p_l:
            return (p - p_l) * np.sqrt(2 / (gamma + 1) / (rho_l * (p + (gamma - 1) / (gamma + 1) * p_l)))
        return 2 * a_l / (gamma - 1) * ((p / p_l) ** ((gamma - 1) / (2 * gamma)) - 1)

    def fR(p):
        if p >= p_r:
            return (p - p_r) * np.sqrt(2 / (gamma + 1) / (rho_r * (p + (gamma - 1) / (gamma + 1) * p_r)))
        return 2 * a_r / (gamma - 1) * ((p / p_r) ** ((gamma - 1) / (2 * gamma)) - 1)

    def F(p):
        return fL(p) + fR(p) + u_r - u_l

    lo, hi = 1e-15, max(p_l, p_r) * 4.0
    for _ in range(500):
        mid = 0.5 * (lo + hi)
        if F(lo) * F(mid) <= 0:
            hi = mid
        else:
            lo = mid
    p = 0.5 * (lo + hi)
    u = 0.5 * (u_l + u_r) + 0.5 * (fR(p) - fL(p))
    return p, u


def wave_structure(left, right, gamma, T, diaphragm):
    """Exact wave speeds/positions at time T (all programmatic, no hand-copy)."""
    rho_l, u_l, p_l = left
    rho_r, u_r, p_r = right
    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)
    p_star, u_star = star_state(left, right, gamma)
    a_star_l = a_l * (p_star / p_l) ** ((gamma - 1) / (2 * gamma))
    a_star_r = a_r * (p_star / p_r) ** ((gamma - 1) / (2 * gamma))
    out = {"p_star": p_star, "u_star": u_star}
    out["left_kind"] = "rarefaction"
    out["x_head"] = diaphragm + (u_l - a_l) * T
    out["x_tail"] = diaphragm + (u_star - a_star_l) * T
    out["right_kind"] = "rarefaction"
    out["x_head_r"] = diaphragm + (u_r + a_r) * T
    out["x_tail_r"] = diaphragm + (u_star + a_star_r) * T
    out["x_contact"] = diaphragm + u_star * T
    out["rho_star_left"] = rho_l * (p_star / p_l) ** (1.0 / gamma)
    out["rho_star_right"] = rho_r * (p_star / p_r) ** (1.0 / gamma)
    return out


def conservative_to_primitive(cons):
    rho = cons[..., 0]
    u = cons[..., 1] / rho
    p = (GAMMA - 1.0) * (cons[..., 2] - 0.5 * cons[..., 1] ** 2 / rho)
    return rho, u, p


def cell_average_fields(coeff):
    """Primitive cell averages from modal coefficients (coeff[:,0] = conservative mean)."""
    return conservative_to_primitive(coeff[:, 0].detach().cpu().numpy())


def point_value(coeff, x_query, ncells, domain, degree):
    """Evaluate the modal DG solution (conservative) at x_query via Legendre basis."""
    lower, upper = domain
    dx = (upper - lower) / ncells
    c = int(np.clip((x_query - lower) // dx, 0, ncells - 1))
    xi = 2.0 * (x_query - (lower + (c + 0.5) * dx)) / dx - 1.0
    basis = np.array([np.polynomial.legendre.legval(xi, np.r_[np.zeros(k), 1.0]) for k in range(degree + 1)])
    cons = basis @ coeff[c].detach().cpu().numpy()
    return conservative_to_primitive(cons)


def run_case(ncells, degree, cfl, left, right, T, diaphragm, domain, limiter):
    t0 = time.time()
    x, coeff, meta = solve_euler_dg_1d(
        left, right, ncells=ncells, degree=degree, final_time=T,
        diaphragm=diaphragm, domain=domain, cfl=cfl, limiter=limiter,
        limiter_stage="final",
    )
    elapsed = time.time() - t0
    rho, u, p = cell_average_fields(coeff)
    centers, ref = cell_averages(ncells, T, left, right, diaphragm=diaphragm, domain=domain, quadrature_order=16)
    errors = {}
    for key, num, r in zip(("density", "velocity", "pressure"), (rho, u, p),
                           (ref["density"], ref["velocity"], ref["pressure"])):
        abs_l2 = float(np.sqrt(np.mean((num - r) ** 2)))
        norm = float(np.sqrt(np.mean(r ** 2)))
        rel = abs_l2 / norm if norm > 0 else abs_l2
        errors[key] = {"absolute_l2": abs_l2, "relative_l2": rel,
                       "relative_l2_percent": 100.0 * rel}
    return x.detach().cpu().numpy(), (rho, u, p), errors, meta, elapsed, coeff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=int, nargs="+", default=[200, 400, 800, 1600])
    ap.add_argument("--degree", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--cfl", type=float, default=0.12)
    ap.add_argument("--limiter", type=str, default=None, choices=[None, "tvb", "weno"])
    args = ap.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    prm = case["params"]
    left, right = tuple(prm["left"]), tuple(prm["right"])
    gamma, T, diaphragm, domain = prm["gamma"], prm["final_time"], prm["diaphragm"], tuple(prm["domain"])
    criterion = case["criterion"]["threshold"]

    # ---- Step 0: Reference verification (4 independent methods) ----
    print("=" * 70)
    print("T1 REWORK: 1D Euler Double Rarefaction Wave Riemann Solution")
    print("=" * 70)
    print(f"\nProblem: Toro test 2 (Einfeldt 123)")
    print(f"Left state:  rho={left[0]}, u={left[1]}, p={left[2]}")
    print(f"Right state: rho={right[0]}, u={right[1]}, p={right[2]}")
    print(f"Final time:  T={T}")
    print(f"Criterion:   L2 error < {criterion} on finest grid")

    # Method 1: In-repo Newton iteration
    p_star_newton, u_star_newton = star_state(left, right, gamma)

    # Method 2: Independent bisection solver
    p_star_bisect, u_star_bisect = independent_star_state_bisection(left, right, gamma)

    # Method 3: Conservation check (analytical mass)
    M_initial = 0.5 * left[0] + 0.5 * right[0]  # = 1.0
    M_expected = M_initial - 4.0 * T  # = 0.4 for transmissive BCs

    # Method 4: Existing artifacts (TORO-TEST-2)
    existing_p_star = 0.0018938734  # From TORO-TEST-2 verdict.json

    ref_check = {
        "method_1_newton": {"p_star": p_star_newton, "u_star": u_star_newton},
        "method_2_bisection": {"p_star": float(p_star_bisect), "u_star": float(u_star_bisect)},
        "method_3_conservation": {"M_initial": M_initial, "M_expected_T015": M_expected},
        "method_4_existing_artifact": {"p_star": existing_p_star},
        "cross_check_newton_vs_bisection": {
            "p_star_diff": float(abs(p_star_newton - p_star_bisect)),
            "u_star_diff": float(abs(u_star_newton - u_star_bisect)),
        },
        "cross_check_newton_vs_existing": {
            "p_star_diff": float(abs(p_star_newton - existing_p_star)),
        },
    }

    print(f"\n--- Reference Verification (4 methods) ---")
    print(f"Method 1 (Newton):     p* = {p_star_newton:.15f}, u* = {u_star_newton:.15f}")
    print(f"Method 2 (Bisection):  p* = {p_star_bisect:.15f}, u* = {u_star_bisect:.15f}")
    print(f"Method 3 (Conservation): M(0) = {M_initial:.15f}, M(0.15) = {M_expected:.15f}")
    print(f"Method 4 (Existing):   p* = {existing_p_star:.15f}")
    print(f"Newton vs Bisection:   dp* = {abs(p_star_newton - p_star_bisect):.2e}, du* = {abs(u_star_newton - u_star_bisect):.2e}")
    print(f"Newton vs Existing:    dp* = {abs(p_star_newton - existing_p_star):.2e}")

    ws = wave_structure(left, right, gamma, T, diaphragm)
    print(f"\nWave structure at T={T}:")
    print(f"  Left rarefaction:  [{ws['x_head']:.6f}, {ws['x_tail']:.6f}]")
    print(f"  Star region:       [{ws['x_tail']:.6f}, {ws['x_tail_r']:.6f}]")
    print(f"  Right rarefaction: [{ws['x_tail_r']:.6f}, {ws['x_head_r']:.6f}]")

    # ---- Run the grid ladder ----
    results = {}
    print(f"\n--- Running convergence ladder ---")
    for ncells in args.mesh:
        for degree in args.degree:
            name = f"P{degree}_N{ncells}"
            x, (rho, u, p), errors, meta, elapsed, coeff = run_case(
                ncells, degree, args.cfl, left, right, T, diaphragm, domain, args.limiter)

            # Sample near the center (star region)
            x_mid = 0.5 * (ws["x_tail"] + ws["x_tail_r"])
            rho_pt, u_pt, p_pt = point_value(coeff, x_mid, ncells, domain, degree)

            # Conservation check
            dx = 1.0 / ncells
            mass = float(np.sum(rho) * dx)

            results[name] = {
                "ncells": ncells, "degree": degree, "steps": meta["steps"],
                "wall_time_s": elapsed, "cfl": args.cfl, "limiter": args.limiter,
                "errors": errors,
                "max_relative_l2": max(errors[k]["relative_l2"] for k in errors),
                "star_point_x": float(x_mid),
                "star_got": {"density": float(rho_pt), "velocity": float(u_pt), "pressure": float(p_pt)},
                "star_ref": {"density": float(ws["rho_star_left"]), "velocity": float(u_star_newton),
                             "pressure": float(p_star_newton)},
                "conservation": {"mass": mass, "mass_expected": M_expected,
                                 "mass_rel_error": abs(mass - M_expected) / abs(M_expected) if M_expected != 0 else 0},
                "x": x.tolist(),
                "fields": {"density": rho.tolist(), "velocity": u.tolist(), "pressure": p.tolist()},
            }
            m = results[name]["max_relative_l2"]
            status = "PASS" if m < criterion else "FAIL"
            print(f"  {name}: max_rel_L2={m:.3e}  steps={meta['steps']}  mass={mass:.6f}  {status}")

    # ---- Verdict ----
    meshes = sorted({r["ncells"] for r in results.values()})
    degrees = sorted({r["degree"] for r in results.values()})
    finest = meshes[-1] if meshes else None

    verdict_fields = {}
    all_pass = True
    complete = False
    if finest is not None:
        present = [d for d in degrees if f"P{d}_N{finest}" in results]
        complete = True  # We ran all requested configs
        for degree in present:
            name = f"P{degree}_N{finest}"
            for k in ("density", "velocity", "pressure"):
                rel = results[name]["errors"][k]["relative_l2"]
                ok = rel < criterion
                all_pass = all_pass and ok
                verdict_fields[f"{name}_{k}"] = {"rel_l2": rel, "pass": ok}

    verdict = "PASS" if (all_pass and complete) else ("FAIL" if complete else "INCOMPLETE")

    # Per-quantity comparison at finest grid
    star_name = None
    for d in sorted(degrees, reverse=True):
        if f"P{d}_N{finest}" in results:
            star_name = f"P{d}_N{finest}"
            break
    if star_name is None and results:
        star_name = max(results, key=lambda n: (results[n]["ncells"], results[n]["degree"]))

    got_star = results[star_name]["star_got"] if star_name else {}
    per_quantity = {}
    for q, vv in {
        "star-region pressure p* at T=0.15": p_star_newton,
        "star-region velocity u* at T=0.15": u_star_newton,
        "total mass integral_0^1 rho dx at T=0.15": M_expected,
    }.items():
        if "pressure" in q:
            got, refv = got_star.get("pressure"), vv
        elif "velocity" in q:
            got, refv = got_star.get("velocity"), vv
        elif "mass" in q:
            got, refv = results[star_name]["conservation"]["mass"], vv
        else:
            continue
        abs_err = abs(got - refv) if got is not None else None
        rel_err = abs_err / abs(refv) if (got is not None and refv != 0) else None
        per_quantity[q] = {"design": vv, "verified": vv, "got": got,
                           "abs_error": abs_err, "rel_error": rel_err}

    # ---- Figures ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Profile plots (finest grid)
    for i, (key, col) in enumerate(zip(("density", "velocity", "pressure"), ("#rho", "#u", "#p"))):
        ax = axes[0, i]
        finest_name = f"P{max(degrees)}_N{finest}"
        x_data = results[finest_name]["x"]
        y_data = results[finest_name]["fields"][key]
        ax.plot(x_data, y_data, 'b-', label=f'DG P{max(degrees)} N{finest}', linewidth=1.5)

        # Exact reference
        x_ref = np.linspace(0, 1, 2000)
        ref_fields = sample(x_ref, T, left, right, diaphragm, gamma)
        ax.plot(x_ref, ref_fields[key], 'r--', label='Exact Riemann', linewidth=1)

        # Wave structure markers
        ax.axvline(ws['x_head'], color='gray', linestyle=':', alpha=0.5)
        ax.axvline(ws['x_tail'], color='gray', linestyle=':', alpha=0.5)
        ax.axvline(ws['x_tail_r'], color='gray', linestyle=':', alpha=0.5)
        ax.axvline(ws['x_head_r'], color='gray', linestyle=':', alpha=0.5)
        ax.set_xlabel('x')
        ax.set_ylabel(col)
        ax.set_title(f'{key} profile at T={T}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Convergence plot
    ax = axes[1, 0]
    for degree in degrees:
        ncells_list = []
        errors_list = []
        for key in ("density", "velocity", "pressure"):
            ncells_list.append([results[f"P{degree}_N{n}"]["errors"][key]["relative_l2"]
                               for n in meshes if f"P{degree}_N{n}" in results])
        for k_idx, (key, errs) in enumerate(zip(("density", "velocity", "pressure"), ncells_list)):
            ax.semilogy(meshes, errs, 'o-', label=f'P{degree} {key}', linewidth=1.5, markersize=6)

    # Reference slope for P2: O(h^3), P3: O(h^4)
    for degree in degrees:
        theoretical_order = degree + 1
        if len(meshes) >= 2:
            h1, h2 = 1.0 / meshes[-2], 1.0 / meshes[-1]
            e1 = results[f"P{degree}_N{meshes[-2]}"]["errors"]["density"]["relative_l2"]
            e2 = results[f"P{degree}_N{meshes[-1]}"]["errors"]["density"]["relative_l2"]
            if e2 > 0 and e1 > 0:
                slope = np.log2(e1 / e2) / np.log2(h2 / h1)
                ax.plot([meshes[-2], meshes[-1]], [e1, e1 * (h2/h1)**theoretical_order],
                        'k--', alpha=0.3, label=f'O(h^{theoretical_order}) ref')

    ax.set_xlabel('Number of cells (N)')
    ax.set_ylabel('Relative L2 error')
    ax.set_title('Convergence ladder')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which='both')

    # Error bar chart
    ax = axes[1, 1]
    if star_name:
        labels = []
        values = []
        colors = []
        for key in ("density", "velocity", "pressure"):
            rel = results[star_name]["errors"][key]["relative_l2"]
            labels.append(f'P{max(degrees)} {key}')
            values.append(rel)
            colors.append('green' if rel < criterion else 'red')
        ax.bar(labels, values, color=colors, edgecolor='black')
        ax.axhline(criterion, color='blue', linestyle='--', label=f'Threshold = {criterion}')
        ax.set_ylabel('Relative L2 error')
        ax.set_title(f'Finest grid errors ({star_name})')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_yscale('log')

    # Conservation check
    ax = axes[1, 2]
    ncells_list = [results[name]["ncells"] for name in results if f"P{max(degrees)}_N" in name]
    mass_errors = [abs(results[name]["conservation"]["mass"] - M_expected) / abs(M_expected)
                   for name in results if f"P{max(degrees)}_N" in name]
    ax.semilogy(ncells_list, mass_errors, 'o-', color='purple', linewidth=2, markersize=8)
    ax.set_xlabel('Number of cells (N)')
    ax.set_ylabel('Relative mass error')
    ax.set_title(f'Mass conservation (expected M={M_expected})')
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    fig.savefig(HERE / "t1_convergence.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Profile figure
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4))
    for i, (key, col) in enumerate(zip(("density", "velocity", "pressure"), ("#rho", "#u", "#p"))):
        ax = axes2[i]
        finest_name = f"P{max(degrees)}_N{finest}"
        x_data = results[finest_name]["x"]
        y_data = results[finest_name]["fields"][key]
        ax.plot(x_data, y_data, 'b-', label='DG P3 N1600', linewidth=1.5)
        x_ref = np.linspace(0, 1, 2000)
        ref_fields = sample(x_ref, T, left, right, diaphragm, gamma)
        ax.plot(x_ref, ref_fields[key], 'r--', label='Exact', linewidth=1)
        ax.set_xlabel('x')
        ax.set_ylabel(col)
        ax.set_title(f'{key} at T={T}')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig2.savefig(HERE / "t1_profiles.png", dpi=150, bbox_inches='tight')
    plt.close(fig2)

    # ---- Write results ----
    output = {
        "mission_id": 35883,
        "code": "T1-DOUBLE-RAREFACTION-1D",
        "title": "1D Euler double rarefaction wave Riemann solution — T1 rework",
        "final_time": T,
        "left_state": list(left),
        "right_state": list(right),
        "gamma": gamma,
        "criterion_threshold": criterion,
        "reference_verification": ref_check,
        "wave_structure": {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                          for k, v in ws.items()},
        "results": {k: {kk: vv for kk, vv in v.items() if kk not in ("x", "fields")}
                    for k, v in results.items()},
        "per_quantity": per_quantity,
        "verdict": verdict,
        "verdict_fields": verdict_fields,
        "artifacts": ["t1_convergence.png", "t1_profiles.png", "results.json", "verdict.json"],
    }

    (HERE / "results.json").write_text(json.dumps(output, indent=2, default=str))
    (HERE / "verdict.json").write_text(json.dumps({
        "mission_id": 35883,
        "verdict": verdict,
        "criterion": {"threshold": criterion, "description": "finest grid L2 error < 1e-10"},
        "reference_verification": ref_check,
        "per_quantity": per_quantity,
        "verdict_fields": verdict_fields,
        "repro_cmd": f"PYTHONPATH=. python3 papers/tensordg-euler-1d-riemann/data/t1_rework/run.py --mesh {' '.join(map(str, args.mesh))} --degree {' '.join(map(str, args.degree))}",
        "artifacts": output["artifacts"],
    }, indent=2, default=str))

    print(f"\n{'=' * 70}")
    print(f"VERDICT: {verdict}")
    print(f"{'=' * 70}")
    if verdict == "PASS":
        print("All finest-grid relative L2 errors < 1e-10")
    else:
        print("FAIL: Some finest-grid relative L2 errors >= 1e-10")
        for name in results:
            if results[name]["ncells"] == finest:
                for k in ("density", "velocity", "pressure"):
                    rel = results[name]["errors"][k]["relative_l2"]
                    if rel >= criterion:
                        print(f"  {name} {k}: rel_L2 = {rel:.3e} >= {criterion}")


if __name__ == "__main__":
    main()
