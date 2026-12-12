#!/usr/bin/env python3
"""Checkpointed p/h convergence ladder for DG-ELASTIC-1D-LAYERED.

Runs the six ladder solves of the pre-registered driver
(benchmarks.elastic_1d_layered.convergence_spec) one at a time, appending to
ladder.json so the script can be re-invoked until complete (each invocation
must stay inside the local short-test window).  run.py --merge consumes
ladder.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.elastic_1d_layered import (  # noqa: E402
    CASES,
    scattering_case,
)

LADDER = HERE / "ladder.json"


def main() -> int:
    torch.set_num_threads(1)
    spec = CASES[0]
    plan = ([dict(axis="p", degree=d, ncells=400) for d in (1, 2, 3)]
            + [dict(axis="h", degree=2, ncells=n) for n in (200, 400, 800)])
    done = {}
    if LADDER.exists():
        done = {f"{r['axis']}_{r['degree']}_{r['ncells']}": r
                for r in json.loads(LADDER.read_text())}
    for rung in plan:
        key = f"{rung['axis']}_{rung['degree']}_{rung['ncells']}"
        if key in done:
            print(f"[ladder] {key} already done, skip")
            continue
        t0 = time.time()
        out = scattering_case(spec, ncells=rung["ncells"], degree=rung["degree"])
        rec = dict(rung, field_rel_l2=out["field_rel_l2"],
                   rel_error_R=out["rel_error_R"],
                   rel_error_T=out["rel_error_T"],
                   wall_s=round(time.time() - t0, 1))
        done[key] = rec
        LADDER.write_text(json.dumps(
            [done[f"{p['axis']}_{p['degree']}_{p['ncells']}"] for p in plan
             if f"{p['axis']}_{p['degree']}_{p['ncells']}" in done], indent=2))
        print(f"[ladder] {key} L2={rec['field_rel_l2']:.3e} "
              f"dR={rec['rel_error_R']:.3e} dT={rec['rel_error_T']:.3e} "
              f"[{rec['wall_s']}s]")
    print(f"[ladder] complete: {len(done)}/{len(plan)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
