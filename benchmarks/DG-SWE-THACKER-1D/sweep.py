#!/usr/bin/env python3
"""Convergence + sensitivity sweep for DG-SWE-THACKER-1D (round 2, m31374).

Runs a grid of configurations of the certified Thacker case and writes
``results_sweep.json`` plus the convergence figure.  Every number in the
report is read back from that JSON (zero hand-copying).

Groups
------
* ``mesh``    : N in {16, 32, 64, 128} for P in {1, 2}  (spatial resolution)
* ``cfl``     : CFL in {0.5, 0.25, 0.125} at N=64, P=2   (temporal resolution)
* ``gravity`` : *not swept* -- ``solve_swe_1d`` has no gravity argument (the
                module constant ``GRAVITY = 9.81`` is used), so the design
                spec's dimensionless g = 1.0 cannot be exercised without
                changing the solver (out of scope for this mission).
* ``boundary``: transmissive rim closure instead of the exact rim flux
                (expected to fail the positivity guard - recorded, not hidden)

Usage:
    PYTHONPATH=. python3 benchmarks/DG-SWE-THACKER-1D/sweep.py --out-dir benchmarks/DG-SWE-THACKER-1D
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
import sys
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import run as runner  # noqa: E402
import reference as ref  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    case = json.loads((HERE / "case.json").read_text())
    p = runner._params(case)

    configs = []
    for deg in (1, 2):
        for n in (16, 32, 64, 128):
            configs.append(("mesh", dict(ncells=n, degree=deg)))
    for cfl in (0.25, 0.125):
        configs.append(("cfl", dict(ncells=64, degree=2, cfl=cfl)))
    # NOTE: the design spec's dimensionless g = 1.0 is *not* part of the sweep:
    # `solve_swe_1d` has no gravity argument (module constant GRAVITY = 9.81),
    # so g = 1.0 cannot be exercised without changing the solver.  `run_case`
    # raises a clear error in that case.
    configs.append(("boundary", dict(ncells=64, degree=2, boundary="transmissive")))

    rows = []
    failures = []
    t0 = time.perf_counter()
    for group, kw in configs:
        label = group + ":" + ",".join(f"{k}={v}" for k, v in kw.items())
        print(f"--- {label}", flush=True)
        try:
            res = runner.run_case(case, verbose=True, **kw)
            res["group"] = group
            res["label"] = label
            rows.append(res)
        except Exception as exc:                      # honest failure recording
            failures.append({"group": group, "label": label, "error": repr(exc),
                             "traceback": traceback.format_exc()[-1500:]})
            print(f"    FAILED: {exc}", flush=True)

    payload = {
        "mission_id": 31374,
        "benchmark": case["code"],
        "params": p.as_dict(),
        "wall_time_s": time.perf_counter() - t0,
        "rows": rows,
        "failures": failures,
    }
    (out_dir / "results_sweep.json").write_text(json.dumps(payload, indent=2, default=float))

    # convergence figure from the mesh group
    if rows:
        figs = runner.make_figures(
            {"fields": {"x": rows[0]["fields"]["x"],
                        "eta_num": rows[0]["fields"]["eta_num"],
                        "eta_exact": rows[0]["fields"]["eta_exact"],
                        "u_num": rows[0]["fields"]["u_num"],
                        "u_exact": rows[0]["fields"]["u_exact"]},
             "config": rows[0]["config"], "errors": rows[0]["errors"]},
            out_dir / "figures", sweep=payload)
        print("figures:", figs)

    print("\n=== sweep table ===")
    print(f"{'label':46s} {'eta%':>12s} {'u%':>12s} {'h%':>12s} "
          f"{'round1%':>10s} {'mass%':>10s} {'steps':>7s} {'sec':>7s}")
    for r in rows:
        e = r["errors"]
        print(f"{r['label']:46s} {e['eta_rel_l2']*100:12.3e} {e['u_rel_l2']*100:12.3e} "
              f"{e['h_rel_l2']*100:12.3e} {e['eta_rms_over_max_round1']*100:10.5f} "
              f"{r['mass']['volume_rel_err_pct']:10.2e} {r['solver']['steps']:7d} "
              f"{r['solver']['wall_time_s']:7.1f}")
    for f in failures:
        print(f"FAILED {f['label']}: {f['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
