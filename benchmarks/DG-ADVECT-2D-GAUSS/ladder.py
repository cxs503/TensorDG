#!/usr/bin/env python3
"""Convergence/sensitivity ladders for benchmark DG-ADVECT-2D-GAUSS.

Feeds the report (not the verdict). Two subsets, each a short local run:

    PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-GAUSS/ladder.py mesh
        P2, ncells = 16 / 32 / 64  (mesh refinement, EOC vs h)
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-GAUSS/ladder.py degree
        ncells = 32, degree = 1 / 2 / 3  (polynomial order, EOC vs p)

Results are merged into runs/convergence.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root
sys.path.insert(0, str(CASE_DIR))

from run import make_exact, run_case  # noqa: E402


def main() -> int:
    subset = sys.argv[1] if len(sys.argv) > 1 else "mesh"
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    sigma0 = p["sigma0"]
    center0 = tuple(p["center"])
    velocity = tuple(p["velocity"])
    T = p["final_time"]
    centerT = (center0[0] + velocity[0] * T, center0[1] + velocity[1] * T)
    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = runs_dir / "convergence.json"
    out = {}
    if out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))

    rows = []
    if subset == "mesh":
        for n in (16, 32, 64):
            r = run_case(n, p["degree"], p, center0, centerT, sigma0)
            rows.append({k: v for k, v in r.items() if k != "coeff"})
            print(f"mesh  n={n:3d}  rel_l2={r['relative_l2']:.6e}  "
                  f"steps={r['steps']}  wall={r['wall_seconds']:.1f}s")
        e = [row["relative_l2"] for row in rows]
        out["mesh_P2"] = rows
        out["eoc_mesh"] = [math.log(e[0] / e[1]) / math.log(2.0),
                           math.log(e[1] / e[2]) / math.log(2.0)]
    elif subset == "degree":
        for d in (1, 2, 3):
            r = run_case(p["ncells"], d, p, center0, centerT, sigma0)
            rows.append({k: v for k, v in r.items() if k != "coeff"})
            print(f"deg   P{d}      rel_l2={r['relative_l2']:.6e}  "
                  f"steps={r['steps']}  wall={r['wall_seconds']:.1f}s")
        e = [row["relative_l2"] for row in rows]
        out["degree_n32"] = rows
        out["eoc_degree"] = math.log(e[0] / e[1]) / math.log(2.0)
    else:
        raise SystemExit(f"unknown subset {subset!r} (use mesh|degree)")

    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
