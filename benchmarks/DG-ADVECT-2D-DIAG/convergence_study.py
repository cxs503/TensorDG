#!/usr/bin/env python3
"""Convergence / sensitivity study for DG-ADVECT-2D-DIAG (report support).

h-refinement: ncells 20 -> 40 at P2 (2 points, observed order).
p-sensitivity: degree 1 -> 2 at ncells=40 (2 points).
All reuse tensordg.solve_advection_2d / error_2d. Writes runs/convergence.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
from tensordg import error_2d, solve_advection_2d  # noqa: E402


def run_case(ncells, degree, velocity=(1.0, 1.0), final_time=1.0, cfl=0.08):
    x, y, coeff, meta = solve_advection_2d(
        ncells=ncells, degree=degree, final_time=final_time,
        velocity=velocity, cfl=cfl, device="cpu", lengths=(1.0, 1.0),
    )
    m = error_2d(x, y, coeff, final_time, velocity, lengths=(1.0, 1.0))
    return {
        "label": f"n={ncells} P{degree}",
        "ncells": ncells, "degree": degree,
        "relative_l2": m["relative_l2"],
        "absolute_l2": m["absolute_l2"],
        "steps": meta["steps"], "dt": meta["dt"],
    }


def main():
    arms = [
        (20, 2),  # h-refine low
        (40, 2),  # h-refine high  (== production case)
        (40, 1),  # p-sensitivity low
    ]
    out = [run_case(n, d) for n, d in arms]
    for r in out:
        print(f"{r['label']:12s} rel_l2={r['relative_l2']:.6e} steps={r['steps']}")

    h_lo, h_hi, p_lo = out[0], out[1], out[2]
    order_h = math.log(h_lo["relative_l2"] / h_hi["relative_l2"]) / math.log(2.0)
    conv = {
        "arms": out,
        "observed_order_h_P2_n20_to_n40": order_h,
        "theory_order_h": 3,  # p+1 for p=2
        "p_sensitivity_n40": {
            "P1_relative_l2": p_lo["relative_l2"],
            "P2_relative_l2": h_hi["relative_l2"],
            "ratio_P1_over_P2": p_lo["relative_l2"] / h_hi["relative_l2"],
        },
    }
    (CASE_DIR / "runs" / "convergence.json").write_text(
        json.dumps(conv, indent=2), encoding="utf-8")
    print(f"observed h-order (P2, n 20->40) = {order_h:.3f} (theory ~3)")
    print(f"P1/P2 error ratio at n=40 = "
          f"{conv['p_sensitivity_n40']['ratio_P1_over_P2']:.3f}")
    print("wrote runs/convergence.json")


if __name__ == "__main__":
    main()
