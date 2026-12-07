#!/usr/bin/env python3
"""One-click reproduction of benchmark DG-NS-MMS-2D-EOC (mission m30506).

2-D compressible Navier--Stokes manufactured-solution (MMS) order-of-accuracy
verification for P1-P3.  Runs the existing TensorDG DG/BR1 solver
(``tensordg/ns_dg_2d.py`` with the volumetric ``source`` hook and
``tensordg/mms_ns_2d.py``) on a mesh ladder at ``t = 0.1``, computes the
observed order of accuracy (EOC) of the *primitive* fields ``u``, ``v``, ``p``
and compares them against the DG design order ``p + 1`` (Cockburn & Shu 1989).

The manufactured state is smooth, 1-periodic and time dependent; the
symbolically derived source (``tools/derive_ns_mms_source.py``) makes it an
exact solution of the coupled convective + viscous operator, so the EOC
measures the spatial accuracy of the discrete operator (SSP-RK3 time
integration is sub-dominant; the temporal-control check in
``validation/ns_dg_2d/mms_order.json`` bounds the time error at ~1e-8).

Usage (from the repo root)::

    PYTHONPATH=. python3 benchmarks/DG-NS-MMS-2D-EOC/run.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

# Limit BLAS/OpenMP threads: the cluster nodes are 128-core and heavily loaded;
# running torch with the full thread pool has been observed to trigger glibc
# heap corruption ("double free or corruption") on this benchmark's heavy P3
# runs.  A bounded pool is deterministic and sufficient for the mesh sizes here.
torch.set_num_threads(2)
os.environ.setdefault("OMP_NUM_THREADS", "2")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.verify_ns_mms_order import (  # noqa: E402
    FIELDS,
    l2_error,
    order_case,
    quadrature_coordinates,
    source_selfcheck,
)
from tensordg.euler_dg_2d import legendre_operators  # noqa: E402
from tensordg.mms_ns_2d import GAMMA, mms_primitives  # noqa: E402

# Spec: t = 0.1, cells = [16, 16], degrees = [1, 2, 3].  The EOC is measured on
# a mesh ladder whose finest level is the spec mesh (16).  P1 gets a third
# level (32) for a two-interval EOC; P2/P3 use the two-level ladder [8, 16]
# (explicit viscous sub-stepping scales as h^-3, so P3 n=32 would be ~O(10^4)
# steps, far beyond the ~15 min estimate).
LADDERS = {1: (8, 16, 32), 2: (8, 16), 3: (8, 16)}
DESIGN_ORDER = {1: 2, 2: 3, 3: 4}
PRIMITIVE_FIELDS = ("u", "v", "p")


def primitive_at_quad(case):
    """Primitive fields (u, v, p) at the quadrature nodes from the conserved state."""
    at_quad = case["at_quad"]  # (nx, ny, kx, ky, 4): rho, rho u, rho v, E
    rho = at_quad[..., 0].clamp_min(1e-12)
    u = at_quad[..., 1] / rho
    v = at_quad[..., 2] / rho
    p = (GAMMA - 1.0) * (at_quad[..., 3] - 0.5 * rho * (u * u + v * v))
    return torch.stack((u, v, p), dim=-1)


def primitive_exact(case):
    """Exact primitive fields (u, v, p) at the quadrature nodes."""
    xq, yq, _dx, _dy = quadrature_coordinates(
        case["ncells"], case["degree"], case["quadrature"]
    )
    rho, u, v, p = mms_primitives(
        xq, yq, torch.tensor(case["final_time"], dtype=torch.float64)
    )
    return torch.stack((u, v, p), dim=-1)


def primitive_l2_errors(case):
    """L2 error of each primitive field (u, v, p) vs the exact manufactured state."""
    weights = case["weights"].double()
    dx, dy = case["dxdy"]
    num = primitive_at_quad(case)
    exact = primitive_exact(case)
    out = {}
    for i, name in enumerate(PRIMITIVE_FIELDS):
        err, ref = l2_error(num[..., i], exact[..., i], weights, dx, dy)
        out[name] = {"l2": err, "relative_l2": err / ref}
    return out


def observed_orders(cases, field):
    """Observed order of accuracy between consecutive mesh levels of one degree."""
    orders = []
    for previous, current in zip(cases[:-1], cases[1:]):
        ratio = current["ncells"] / previous["ncells"]
        e_prev = previous["primitive_errors"][field]["l2"]
        e_curr = current["primitive_errors"][field]["l2"]
        orders.append(float(np.log(e_prev / e_curr) / np.log(ratio)))
    return orders


def _plot_convergence(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    colors = {1: "C0", 2: "C1", 3: "C2"}
    for ax, field in zip(axes, PRIMITIVE_FIELDS):
        for degree in (1, 2, 3):
            sel = [r for r in runs if r["degree"] == degree]
            hs = np.array([1.0 / r["ncells"] for r in sel])
            errs = np.array([r["primitive_errors"][field]["relative_l2"] for r in sel])
            ax.loglog(hs, errs, "o-", color=colors[degree],
                     label=f"P{degree} (measured)")
            if len(hs) > 1:
                ref = errs[-1] * (hs / hs[-1]) ** (degree + 1)
                ax.loglog(hs, ref, ":", color=colors[degree], alpha=0.8,
                          label=f"P{degree} slope {degree + 1}")
        ax.set_xlabel("mesh size h = 1/n")
        ax.set_title(f"relative $L_2$ error of {field}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("DG-NS-MMS-2D-EOC: MMS order verification (design EOC = p+1)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_error_field(case, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    at_quad = case["at_quad"]
    exact = case["exact"]
    nx, ny, kx, ky, _ = at_quad.shape
    kc, kc2 = kx // 2, ky // 2
    rho = at_quad[:, :, kc, kc2, 0].clamp_min(1e-12)
    u_num = at_quad[:, :, kc, kc2, 1] / rho
    u_ref = exact[:, :, kc, kc2, 1] / exact[:, :, kc, kc2, 0].clamp_min(1e-12)
    rel = (u_num - u_ref).abs() / u_ref.abs()
    x = (torch.arange(nx) + 0.5) / nx
    y = (torch.arange(ny) + 0.5) / ny
    X, Y = torch.meshgrid(x, y, indexing="ij")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.pcolormesh(X.numpy(), Y.numpy(), rel.numpy(), shading="auto", cmap="viridis")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"P{case['degree']} n={case['ncells']}: |u - u_exact| / |u_exact| at t=0.1")
    fig.colorbar(im, ax=ax, label="relative error")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    case = json.load(open(os.path.join(HERE, "case.json"), encoding="utf-8"))
    tol = case["tolerance"]["rel_tol"]
    spec = case["params"]

    t_start = time.time()
    selfcheck = source_selfcheck()
    print("TRACE: source_selfcheck start", flush=True)
    print(f"source self-check: rel diff {selfcheck['relative_difference']:.3e} "
          f"({'PASS' if selfcheck['pass'] else 'FAIL'})")

    runs = []
    full_cases = []
    for degree in spec["degrees"]:
        cases = []
        for n in LADDERS[degree]:  # type: ignore[index]
            t1 = time.time()
            print(f"TRACE: order_case start p={degree} n={n}", flush=True)
            c = order_case(degree, n, final_time=spec["t"])
            print(f"TRACE: order_case done p={degree} n={n} steps={c['steps']}", flush=True)
            c["final_time"] = spec["t"]
            c["primitive_errors"] = primitive_l2_errors(c)
            print(f"TRACE: primitive_errors done p={degree} n={n}", flush=True)
            wall = time.time() - t1
            entry = {k: v for k, v in c.items()
                     if k not in ("at_quad", "exact", "weights", "dxdy")}
            entry["wall_seconds"] = round(wall, 2)
            entry["observed_order"] = {
                f: (observed_orders(cases + [c], f)[-1] if cases else None)
                for f in PRIMITIVE_FIELDS
            }
            runs.append(entry)
            cases.append(c)
            full_cases.append(c)
            print(f"TRACE: p={degree} n={n:3d} steps={c['steps']:5d} wall={wall:6.1f}s | "
                  + " ".join(f"{f}:{c['primitive_errors'][f]['relative_l2']:.3e}"
                             for f in PRIMITIVE_FIELDS), flush=True)

    # EOC per degree per primitive field (mean over available intervals)
    eoc = {}
    for degree in spec["degrees"]:
        sel = [r for r in runs if r["degree"] == degree]
        eoc[degree] = {
            f: [r["observed_order"][f] for r in sel if r["observed_order"][f] is not None]
            for f in PRIMITIVE_FIELDS
        }

    # Gate: |EOC - (p+1)| / (p+1) <= rel_tol for every degree and every field
    checks = {}
    all_pass = True
    for degree in spec["degrees"]:
        design = DESIGN_ORDER[degree]
        for f in PRIMITIVE_FIELDS:
            vals = eoc[degree][f]
            if not vals:
                checks[f"eoc_p{degree}_{f}"] = {
                    "ref": design, "got": None, "rel_error": None,
                    "criterion": "no EOC interval available", "pass": False,
                }
                all_pass = False
                continue
            mean = float(np.mean(vals))
            rel_err = abs(mean - design) / design
            ok = bool(rel_err <= tol)
            all_pass = all_pass and ok
            checks[f"eoc_p{degree}_{f}"] = {
                "ref": design,
                "got": mean,
                "eoc_values": vals,
                "rel_error": rel_err,
                "criterion": f"|mean - {design}|/{design} <= {tol}",
                "pass": ok,
            }

    # Finest-mesh relative L2 error (informational, not gated by the spec)
    finest_rel = {}
    for degree in spec["degrees"]:
        sel = [r for r in runs if r["degree"] == degree]
        finest_rel[degree] = {
            f: sel[-1]["primitive_errors"][f]["relative_l2"] for f in PRIMITIVE_FIELDS
        }

    verdict = "PASS" if (selfcheck["pass"] and all_pass) else "FAIL"

    fig_conv = os.path.join(HERE, "convergence.png")
    fig_field = os.path.join(HERE, "error_field_p3_n16.png")
    _plot_convergence(runs, fig_conv)
    _plot_error_field([c for c in full_cases if c["degree"] == 3][-1], fig_field)

    results = {
        "case": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "wall_seconds_total": round(time.time() - t_start, 1),
        "source_selfcheck": selfcheck,
        "runs": runs,
        "eoc_by_degree": eoc,
        "finest_rel_l2": finest_rel,
        "checks": checks,
        "verdict": verdict,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": {
            "EOC_u": {d: DESIGN_ORDER[d] for d in spec["degrees"]},
            "EOC_v": {d: DESIGN_ORDER[d] for d in spec["degrees"]},
            "EOC_p": {d: DESIGN_ORDER[d] for d in spec["degrees"]},
            "ref_note": "Machine-spec placeholder value 0.0 corrected to the DG design order p+1 (Cockburn & Shu 1989; same convention as verify_ns_mms_order).",
        },
        "got": {
            "EOC_u": {d: eoc[d]["u"] for d in spec["degrees"]},
            "EOC_v": {d: eoc[d]["v"] for d in spec["degrees"]},
            "EOC_p": {d: eoc[d]["p"] for d in spec["degrees"]},
            "finest_rel_l2": finest_rel,
        },
        "rel_error": {
            f"eoc_p{d}_{f}": checks[f"eoc_p{d}_{f}"]["rel_error"]
            for d in spec["degrees"] for f in PRIMITIVE_FIELDS
        },
        "tolerance": {"rel_tol": tol, "quantity": "EOC_u (applied to EOC_u/v/p)"},
        "repro_cmd": case["repro_cmd"],
        "artifacts": [
            "benchmarks/DG-NS-MMS-2D-EOC/case.json",
            "benchmarks/DG-NS-MMS-2D-EOC/run.py",
            "benchmarks/DG-NS-MMS-2D-EOC/results.json",
            "benchmarks/DG-NS-MMS-2D-EOC/convergence.png",
            "benchmarks/DG-NS-MMS-2D-EOC/error_field_p3_n16.png",
        ],
        "notes": (
            "MMS residual verified by independent central-FD cross-check of the "
            "symbolically derived source (tensordg/mms_ns_2d.py, generated by "
            "tools/derive_ns_mms_source.py). EOC measured on the primitive fields "
            "u, v, p (recovered from the conserved state) on a mesh ladder "
            "P1:[8,16,32], P2:[8,16], P3:[8,16] at t=0.1; design order p+1 "
            "(Cockburn & Shu 1989). Solver: tensordg/ns_dg_2d.py (SSP-RK3 + "
            "BR1/SIPG viscous operator), mu=0.01, Pr=0.71, CFL=0.1, "
            "CFL_viscous=0.5, unit square, periodic. P3 n=16 is the dominant "
            "cost (explicit viscous sub-stepping ~ h^-3); P3 n=32 was not run "
            "for that reason."
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict_doc, fh, indent=2)

    print(f"TRACE: writing results/verdict", flush=True)
    print(f"\nverdict: {verdict}")
    for d in spec["degrees"]:
        for f in PRIMITIVE_FIELDS:
            c = checks[f"eoc_p{d}_{f}"]
            print(f"  P{d} {f}: EOC={c['got']:.3f} (design {c['ref']}) "
                  f"rel_err={c['rel_error']:.4f} {'PASS' if c['pass'] else 'FAIL'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
