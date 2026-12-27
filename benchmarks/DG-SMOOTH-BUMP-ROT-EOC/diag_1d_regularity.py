#!/usr/bin/env python3
"""1-D regularity probe for the smooth-bump EOC ceiling (diagnostic only).

Advects the 1-D counterpart of the declared ``smooth_bump`` profile,
``u0(x) = (1-((x-1/2)/R)^2)^pwr`` for ``|x-1/2| <= R`` (``R = 0.15``),
for one unit of time with speed 1 (periodic, exact solution = u0) using
the 1-D modal DG solver ``tensordg.advection_1d.solve_advection`` and
reports the L1/L2 observed orders.

``pwr = 2`` is exactly the declared C1 profile (jump in u'' at r = R);
``pwr = 4`` is C3 (jump in u''''), included as a regularity control.
The purpose is to show the asymptotic exponents of a DG discretisation
for a C1 profile without 2-D cost: the 1-D ladder can be pushed to
n = 512 in seconds, whereas the 2-D ladder stops at n = 64.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/diag_1d_regularity.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))

from tensordg.advection_1d import l1_error, l2_error, solve_advection  # noqa: E402

R = 0.15


def prof(x, pwr: int = 2):
    xx = torch.remainder(x, 1.0)
    q = (xx - 0.5) / R
    return torch.where(q.abs() <= 1.0, (1.0 - q ** 2) ** pwr, torch.zeros_like(xx))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pwrs", default="2,4")
    ap.add_argument("--ns", default="32,64,128,256,512")
    ap.add_argument("--out", default=str(CASE_DIR / "artifacts" / "diag_1d.json"))
    args = ap.parse_args()
    ns = tuple(int(v) for v in args.ns.split(","))
    pwrs = [int(v) for v in args.pwrs.split(",")]
    out_path = Path(args.out)
    rows = list(json.loads(out_path.read_text())["rows"]) if out_path.exists() else []
    for pwr in pwrs:
        for p in (1, 2, 3):
            prev = None
            for n in ns:
                centers, coeff, _ = solve_advection(
                    ncells=n, degree=p, final_time=1.0, speed=1.0, cfl=0.5,
                    initial=lambda x, pw=pwr: prof(x, pw))
                e1 = l1_error(centers, coeff, 1.0, 1.0,
                              exact=lambda x, pw=pwr: prof(x, pw), nsub=8)
                e2 = l2_error(centers, coeff, 1.0, 1.0,
                              exact=lambda x, pw=pwr: prof(x, pw))
                o1 = math.log(prev[0] / e1) / math.log(2) if prev else None
                o2 = math.log(prev[1] / e2) / math.log(2) if prev else None
                rows.append({"pwr": pwr, "degree": p, "ncells": n,
                             "l1": e1, "l2": e2, "eoc_l1": o1, "eoc_l2": o2})
                print(f"pwr{pwr} P{p} n={n:4d} l1={e1:.4e} eoc1={o1 or float('nan'):5.2f} "
                      f"l2={e2:.4e} eoc2={o2 or float('nan'):5.2f}", flush=True)
                prev = (e1, e2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"description": "1-D regularity probe (pwr=2 is the declared C1 "
                                  "smooth_bump, pwr=4 is C3)", "rows": rows},
                  f, indent=2)
    print(f"[diag] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
