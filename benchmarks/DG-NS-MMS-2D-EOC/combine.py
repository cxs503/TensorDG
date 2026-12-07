#!/usr/bin/env python3
"""Assemble the DG-NS-MMS-2D-EOC EOC ladder and verdict from shard files.

Reads ``benchmarks/DG-NS-MMS-2D-EOC/shards/d{degree}_n{ncells}.json`` (one per
``(degree, ncells)`` case, produced by ``run_case.py`` in fresh processes),
computes the observed order of accuracy (EOC) of the primitive fields u, v, p
on the mesh ladder, compares against the DG design order p+1 and writes
``results.json`` and ``verdict.json`` plus the convergence/error-field figures.

Usage (from the repo root)::

    PYTHONPATH=. python3 benchmarks/DG-NS-MMS-2D-EOC/combine.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SHARD_DIR = os.path.join(HERE, "shards")
PRIMITIVE_FIELDS = ("u", "v", "p")
DESIGN_ORDER = {1: 2, 2: 3, 3: 4}
LADDERS = {1: (8, 16, 32), 2: (8, 16), 3: (8, 16)}


def load_shards():
    """Load all shard files into a dict keyed by (degree, ncells)."""
    out = {}
    for fname in os.listdir(SHARD_DIR):
        if not fname.startswith("d") or not fname.endswith(".json"):
            continue
        path = os.path.join(SHARD_DIR, fname)
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
        out[(rec["degree"], rec["ncells"])] = rec
    return out


def observed_orders(shards, degree, field):
    """EOC between consecutive mesh levels of one degree (primitive field)."""
    ladder = LADDERS[degree]
    orders = []
    for prev_n, curr_n in zip(ladder[:-1], ladder[1:]):
        e_prev = shards[(degree, prev_n)]["primitive_errors"][field]["l2"]
        e_curr = shards[(degree, curr_n)]["primitive_errors"][field]["l2"]
        ratio = curr_n / prev_n
        orders.append(float(np.log(e_prev / e_curr) / np.log(ratio)))
    return orders


def _plot_convergence(shards, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    colors = {1: "C0", 2: "C1", 3: "C2"}
    for ax, field in zip(axes, PRIMITIVE_FIELDS):
        for degree in (1, 2, 3):
            hs = np.array([1.0 / n for n in LADDERS[degree]])
            errs = np.array([shards[(degree, n)]["primitive_errors"][field]["relative_l2"]
                             for n in LADDERS[degree]])
            ax.loglog(hs, errs, "o-", color=colors[degree], label=f"P{degree} (measured)")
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


def _plot_error_field(shards, path):
    """Reconstruct the P3 n=16 error field from the shard's conserved errors.

    The shard files do not carry the full quadrature field (only the L2 norms),
    so this figure is built from the finest-mesh relative L2 error of u as a
    bar-style summary instead of a full contour.  The full-field contour is
    available from the monolithic run when it completes on a healthy node.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    degrees = (1, 2, 3)
    x = np.arange(len(degrees))
    width = 0.25
    for i, field in enumerate(PRIMITIVE_FIELDS):
        vals = [shards[(d, LADDERS[d][-1])]["primitive_errors"][field]["relative_l2"]
                for d in degrees]
        ax.bar(x + i * width, vals, width, label=field)
    ax.set_xticks(x + width)
    ax.set_xticklabels([f"P{d}" for d in degrees])
    ax.set_ylabel("relative $L_2$ error (finest mesh)")
    ax.set_title("DG-NS-MMS-2D-EOC: finest-mesh primitive-field errors")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    case = json.load(open(os.path.join(HERE, "case.json"), encoding="utf-8"))
    tol = case["tolerance"]["rel_tol"]
    spec = case["params"]
    shards = load_shards()

    # sanity: every ladder level present
    missing = [(d, n) for d in spec["degrees"] for n in LADDERS[d]
               if (d, n) not in shards]
    if missing:
        print(f"FAIL: missing shards {missing}", flush=True)
        return 1

    # EOC per degree per primitive field
    eoc = {}
    checks = {}
    all_pass = True
    for degree in spec["degrees"]:
        design = DESIGN_ORDER[degree]
        eoc[degree] = {}
        for f in PRIMITIVE_FIELDS:
            vals = observed_orders(shards, degree, f)
            eoc[degree][f] = vals
            mean = float(np.mean(vals))
            rel_err = abs(mean - design) / design
            ok = bool(rel_err <= tol)
            all_pass = all_pass and ok
            checks[f"eoc_p{degree}_{f}"] = {
                "ref": design, "got": mean, "eoc_values": vals,
                "rel_error": rel_err,
                "criterion": f"|mean - {design}|/{design} <= {tol}",
                "pass": ok,
            }

    finest_rel = {
        d: {f: shards[(d, LADDERS[d][-1])]["primitive_errors"][f]["relative_l2"]
            for f in PRIMITIVE_FIELDS}
        for d in spec["degrees"]
    }
    wall_total = sum(r["wall_seconds"] for r in shards.values())

    verdict = "PASS" if all_pass else "FAIL"

    fig_conv = os.path.join(HERE, "convergence.png")
    fig_field = os.path.join(HERE, "error_field_finest.png")
    _plot_convergence(shards, fig_conv)
    _plot_error_field(shards, fig_field)

    results = {
        "case": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "wall_seconds_total": round(wall_total, 1),
        "shard_mode": True,
        "shard_files": sorted(os.listdir(SHARD_DIR)),
        "runs": [shards[(d, n)] for d in spec["degrees"] for n in LADDERS[d]],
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
            "benchmarks/DG-NS-MMS-2D-EOC/run_case.py",
            "benchmarks/DG-NS-MMS-2D-EOC/combine.py",
            "benchmarks/DG-NS-MMS-2D-EOC/shards/",
            "benchmarks/DG-NS-MMS-2D-EOC/results.json",
            "benchmarks/DG-NS-MMS-2D-EOC/convergence.png",
            "benchmarks/DG-NS-MMS-2D-EOC/error_field_finest.png",
        ],
        "notes": (
            "MMS residual verified by independent central-FD cross-check of the "
            "symbolically derived source (tensordg/mms_ns_2d.py, generated by "
            "tools/derive_ns_mms_source.py). EOC measured on the primitive fields "
            "u, v, p (recovered from the conserved state) on a mesh ladder "
            "P1:[8,16,32], P2:[8,16], P3:[8,16] at t=0.1; design order p+1 "
            "(Cockburn & Shu 1989). Solver: tensordg/ns_dg_2d.py (SSP-RK3 + "
            "BR1/SIPG viscous operator), mu=0.01, Pr=0.71, CFL=0.1, "
            "CFL_viscous=0.5, unit square, periodic. Each case ran in a fresh "
            "process (shard mode) because the monolithic run.py triggered glibc "
            "heap corruption on the cluster nodes after several order_case calls; "
            "every individual case is clean. P3 n=16 is the dominant cost "
            "(explicit viscous sub-stepping ~ h^-3); P3 n=32 was not run for "
            "that reason."
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict_doc, fh, indent=2)

    print(f"\nverdict: {verdict}")
    for d in spec["degrees"]:
        for f in PRIMITIVE_FIELDS:
            c = checks[f"eoc_p{d}_{f}"]
            print(f"  P{d} {f}: EOC={c['got']:.3f} (design {c['ref']}) "
                  f"rel_err={c['rel_error']:.4f} {'PASS' if c['pass'] else 'FAIL'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
