"""Toro test 1 (modified Sod, u_L=0.75) DG benchmark: P1/P2 vs exact Riemann solution.

One-click reproduction (full grid):
    python benchmarks/DG-EULER-1D-TORO-TEST-1/run.py --mesh 100 200 400 --degree 1 2

Incremental mode: results accumulate in results.json across invocations, so the
grid can be split across multiple runs (e.g. one config per call); verdict.json
and figures are regenerated from the accumulated set each time.  Verdict is
INCOMPLETE until P1 and P2 on the finest accumulated mesh are both present.

Reuses existing TensorDG capability (no new solver code):
  - tensordg.euler_dg_1d.solve_euler_dg_1d   (modal DG x HLLC x SSP-RK3, positivity filter)
  - benchmarks.riemann_exact                  (exact Riemann reference, 8-pt Gauss cell averages)

Outputs (in this directory):
  results.json   all errors + star-region measurements (zero hand-copy source)
  verdict.json   PASS/FAIL per the predeclared tolerance
  toro1_profiles.png / toro1_convergence.png
"""
from __future__ import annotations

import argparse
import json
import re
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

CONFIG_RE = re.compile(r"^P(\d)_N(\d+)$")


def independent_star_state(left, right, gamma):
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

    lo, hi = 1e-9, max(p_l, p_r) * 4.0
    for _ in range(300):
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
    if p_star < p_l:
        out["left_kind"] = "rarefaction"
        out["x_head"] = diaphragm + (u_l - a_l) * T
        out["x_tail"] = diaphragm + (u_star - a_star_l) * T
    else:
        out["left_kind"] = "shock"
        s = u_l - a_l * np.sqrt((gamma + 1) / (2 * gamma) * p_star / p_l + (gamma - 1) / (2 * gamma))
        out["x_head"] = out["x_tail"] = diaphragm + s * T
    out["x_contact"] = diaphragm + u_star * T
    if p_star > p_r:
        out["right_kind"] = "shock"
        s = u_r + a_r * np.sqrt((gamma + 1) / (2 * gamma) * p_star / p_r + (gamma - 1) / (2 * gamma))
        out["x_shock"] = diaphragm + s * T
        out["shock_speed"] = s
    else:
        out["right_kind"] = "rarefaction"
        out["x_shock"] = diaphragm + (u_star + a_star_r) * T
        out["shock_speed"] = None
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
    centers, ref = cell_averages(ncells, T, left, right, diaphragm=diaphragm, domain=domain)
    errors = {}
    for key, num, r in zip(("density", "velocity", "pressure"), (rho, u, p),
                           (ref["density"], ref["velocity"], ref["pressure"])):
        abs_l2 = float(np.sqrt(np.mean((num - r) ** 2)))
        rel = abs_l2 / float(np.sqrt(np.mean(r ** 2)))
        errors[key] = {"absolute_l2": abs_l2, "relative_l2": rel,
                       "relative_l2_percent": 100.0 * rel}
    return x.detach().cpu().numpy(), (rho, u, p), errors, meta, elapsed, coeff


def load_accumulated():
    path = HERE / "results.json"
    if not path.exists():
        return {}
    doc = json.loads(path.read_text())
    return {k: v for k, v in doc.items() if CONFIG_RE.match(k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=int, nargs="+", default=[100, 200, 400])
    ap.add_argument("--degree", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--cfl", type=float, default=0.12)
    ap.add_argument("--limiter", type=str, default=None, choices=[None, "tvb", "weno"])
    ap.add_argument("--force", action="store_true", help="re-run configs already in results.json")
    args = ap.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    prm = case["params"]
    left, right = tuple(prm["left"]), tuple(prm["right"])
    gamma, T, diaphragm, domain = prm["gamma"], prm["final_time"], prm["diaphragm"], tuple(prm["domain"])
    rel_tol = case["tolerance"]["rel_tol"]

    # ---- Step 0: reference verification (in-repo Newton vs independent bisection) ----
    p_star, u_star = star_state(left, right, gamma)
    p_bis, u_bis = independent_star_state(left, right, gamma)
    ws = wave_structure(left, right, gamma, T, diaphragm)
    ref_check = {
        "in_repo_newton": {"p_star": p_star, "u_star": u_star},
        "independent_bisection": {"p_star": float(p_bis), "u_star": float(u_bis)},
        "max_abs_diff": float(max(abs(p_star - p_bis), abs(u_star - u_bis))),
        "shock_position_T025": float(ws["x_shock"]),
        "shock_inside_domain": bool(domain[0] <= ws["x_shock"] <= domain[1]),
        "contact_position_T025": float(ws["x_contact"]),
        "rarefaction_head_T025": float(ws["x_head"]),
        "rarefaction_tail_T025": float(ws["x_tail"]),
    }
    print("Reference verification:")
    print(f"  p*  newton={p_star:.12f}  bisection={p_bis:.12f}")
    print(f"  u*  newton={u_star:.12f}  bisection={u_bis:.12f}")
    print(f"  shock pos @T=0.25 = {ws['x_shock']:.6f} (domain {domain}) -> "
          f"{'INSIDE' if ref_check['shock_inside_domain'] else 'OUTSIDE domain'}")

    ref_design = {r["quantity"]: r["value"] for r in case["ref"]}
    ref_verified = {
        "star-region pressure (T=0.25)": p_star,
        "star-region velocity (T=0.25)": u_star,
        "star-region density left of contact (T=0.25)": ws["rho_star_left"],
        "right shock front position (T=0.25)": ws["x_shock"],
    }
    ref_corrections = {}
    for q, dv in ref_design.items():
        vv = ref_verified[q]
        if abs(dv - vv) > 1e-4 * max(1.0, abs(vv)):
            ref_corrections[q] = {"design": dv, "verified": float(vv)}
    if ref_corrections:
        print("  REFERENCE CORRECTIONS (design -> verified):")
        for q, c in ref_corrections.items():
            print(f"    {q}: {c['design']} -> {c['verified']:.6f}")

    # ---- Run the requested grid (incremental) ----
    accumulated = load_accumulated()
    for ncells in args.mesh:
        for degree in args.degree:
            name = f"P{degree}_N{ncells}"
            if name in accumulated and not args.force:
                print(f"  {name}: already in results.json, skipping (use --force to re-run)")
                continue
            x, (rho, u, p), errors, meta, elapsed, coeff = run_case(
                ncells, degree, args.cfl, left, right, T, diaphragm, domain, args.limiter)
            x_mid = 0.5 * (ws["x_tail"] + ws["x_contact"])
            rho_pt, u_pt, p_pt = point_value(coeff, x_mid, ncells, domain, degree)
            accumulated[name] = {
                "ncells": ncells, "degree": degree, "steps": meta["steps"],
                "wall_time_s": elapsed, "cfl": args.cfl, "limiter": args.limiter,
                "errors": errors,
                "max_relative_l2": max(errors[k]["relative_l2"] for k in errors),
                "star_point_x": float(x_mid),
                "star_got": {"density": float(rho_pt), "velocity": float(u_pt), "pressure": float(p_pt)},
                "star_ref": {"density": float(ws["rho_star_left"]), "velocity": float(u_star),
                             "pressure": float(p_star)},
                "x": x.tolist(),
                "fields": {"density": rho.tolist(), "velocity": u.tolist(), "pressure": p.tolist()},
            }
            m = accumulated[name]["max_relative_l2"]
            print(f"  {name}: max_rel_L2={m*100:.4f}%  steps={meta['steps']}  "
                  f"{'PASS' if m <= rel_tol else 'FAIL'}")

    # ---- Verdict from the accumulated set ----
    meshes = sorted({r["ncells"] for r in accumulated.values()})
    degrees = sorted({r["degree"] for r in accumulated.values()})
    finest = meshes[-1] if meshes else None
    verdict_fields = {}
    all_pass = True
    complete = False
    if finest is not None:
        present = [d for d in degrees if f"P{d}_N{finest}" in accumulated]
        complete = set(present) == {1, 2}
        for degree in present:
            name = f"P{degree}_N{finest}"
            for k in ("density", "velocity", "pressure"):
                rel = accumulated[name]["errors"][k]["relative_l2"]
                ok = rel <= rel_tol
                all_pass = all_pass and ok
                verdict_fields[f"{name}_{k}"] = {"rel_l2": rel, "pass": ok}
    verdict = "INCOMPLETE" if not complete else ("PASS" if all_pass else "FAIL")

    # per-quantity comparison table (design ref vs got, finest available config)
    star_name = None
    for d in sorted(degrees, reverse=True):
        if f"P{d}_N{finest}" in accumulated:
            star_name = f"P{d}_N{finest}"
            break
    if star_name is None and accumulated:
        star_name = max(accumulated, key=lambda n: (accumulated[n]["ncells"], accumulated[n]["degree"]))
    got_star = accumulated[star_name]["star_got"] if star_name else {}
    per_quantity = {}
    for q, vv in ref_verified.items():
        if q.startswith("star-region pressure"):
            got, refv = got_star.get("pressure"), vv
        elif q.startswith("star-region velocity"):
            got, refv = got_star.get("velocity"), vv
        elif q.startswith("star-region density"):
            got, refv = got_star.get("density"), vv
        else:  # shock position: outside domain -> not measurable in-domain
            got, refv = None, vv
        if got is None:
            per_quantity[q] = {"ref_design": ref_design[q], "ref_verified": float(refv),
                               "got": None, "rel_error": None,
                               "note": "shock front exited domain [0,1] by T=0.25; not measurable in-domain"}
        else:
            per_quantity[q] = {"ref_design": ref_design[q], "ref_verified": float(refv),
                               "got": float(got), "rel_error": float(abs(got - refv) / abs(refv)),
                               "pass": bool(abs(got - refv) / abs(refv) <= rel_tol)}

    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "criterion": case["tolerance"]["quantity"],
        "ref": {q: {"design": ref_design[q], "verified": float(v)} for q, v in ref_verified.items()},
        "got": {
            "star_region_point": got_star,
            "shock_position": None,
            "shock_position_note": "exact shock front at x=1.038309 > 1.0 (outside domain at T=0.25)",
        },
        "rel_error": {
            "per_quantity": per_quantity,
            "l2_finest_mesh": verdict_fields,
        },
        "tolerance": case["tolerance"],
        "repro_cmd": "python benchmarks/DG-EULER-1D-TORO-TEST-1/run.py --mesh 100 200 400 --degree 1 2",
        "artifacts": ["results.json", "toro1_profiles.png", "toro1_convergence.png"],
        "notes": (
            "Reference verification: in-repo Newton (riemann_exact.py) vs independent bisection agree to "
            f"{ref_check['max_abs_diff']:.2e}. Design ref 'right shock front position (T=0.25)=0.9' is WRONG: "
            f"Rankine-Hugoniot shock speed S={ws['shock_speed']:.6f} puts the front at x={ws['x_shock']:.6f}, "
            "outside the domain [0,1] (contact at x=0.840226). Corrected value recorded; the quantity is not "
            "measurable in-domain, so the predeclared L2 criterion on (rho,u,p) governs the verdict. "
            "Solver: tensordg.euler_dg_1d.solve_euler_dg_1d (modal DG x HLLC x SSP-RK3, positivity filter, "
            f"limiter={args.limiter}, cfl={args.cfl})."
        ),
    }

    # ---- results.json (accumulate; keep arrays for local plotting) ----
    results_out = dict(accumulated)
    results_out["_reference_verification"] = ref_check
    results_out["_reference_corrections"] = ref_corrections
    results_out["_wave_structure_T025"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                            for k, v in ws.items()}
    (HERE / "results.json").write_text(json.dumps(results_out, indent=2))
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    # ---- figures ----
    dense_x = np.linspace(domain[0], domain[1], 2001)
    dense = sample(dense_x, T, left, right, diaphragm, gamma)
    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True, constrained_layout=True)
    for key, label, ax in zip(("density", "velocity", "pressure"),
                              (r"Density $\rho$", r"Velocity $u$", r"Pressure $p$"), axes):
        ax.plot(dense_x, dense[key], "k-", lw=2.0, label="Exact Riemann", zorder=10)
        for name in sorted(accumulated):
            r = accumulated[name]
            if r["ncells"] == finest:
                ax.plot(np.asarray(r["x"]), np.asarray(r["fields"][key]), "--", lw=1.2,
                        label=f"{name} ({r['errors'][key]['relative_l2_percent']:.2f}%)")
        ax.set_ylabel(label, fontsize=12)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    axes[-1].set_xlabel("x")
    fig.suptitle("Toro test 1 (modified Sod, u_L=0.75): DG vs exact Riemann, T=0.25", fontsize=13)
    fig.savefig(HERE / "toro1_profiles.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for degree in degrees:
        dofs, errs = [], []
        for ncells in meshes:
            name = f"P{degree}_N{ncells}"
            if name in accumulated:
                dofs.append(ncells * (degree + 1))
                errs.append(max(accumulated[name]["errors"][k]["relative_l2"] for k in
                                ("density", "velocity", "pressure")))
        if dofs:
            ax.loglog(dofs, errs, "o-", label=f"P{degree} (max over rho,u,p)")
    ax.axhline(rel_tol, color="r", ls=":", label=f"tolerance {rel_tol*100:.0f}%")
    ax.set_xlabel("DOF"); ax.set_ylabel("max relative L2 error")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.suptitle("Toro test 1: convergence", fontsize=13)
    fig.savefig(HERE / "toro1_convergence.png", dpi=150)
    plt.close(fig)

    print(f"\nVERDICT: {verdict} (criterion: {case['tolerance']['quantity']})")
    print(f"Artifacts in {HERE}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
