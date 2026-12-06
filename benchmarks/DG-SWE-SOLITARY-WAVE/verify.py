#!/usr/bin/env python3
"""Machine-checkable verdict gate for DG-SWE-SOLITARY-WAVE (m30345).

Loads ``results.json`` (written by ``run.py``, zero hand transcription) and
checks every reference quantity against the 3 % rel_tol gate:

    peak height   |eta_max - (h0+a)| / (h0+a)   < 0.03
    wave speed    |x_peak/t - c| / c            < 0.03
    profile L2    l2_abs / l2_ref               < 0.03
    mass drift    |M(t)-M(0)| / M(0)            < 0.03

Exit code 0 = all gates PASS; 1 = any gate FAIL (matches verdict.json).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

GATE = 0.03


def main() -> int:
    here = Path(__file__).parent
    res = json.loads((here / "results.json").read_text())
    ver = json.loads((here / "verdict.json").read_text())

    print("== DG-SWE-SOLITARY-WAVE (m30345) verification gates ==")
    ok = True
    for c in res["cases"]:
        tag = f"P{c['degree']} N={c['ncells']}"
        pk = c["peak"]
        l2 = c["l2"]
        checks = [
            ("peak height", pk["peak_height_rel_err"]),
            ("wave speed", pk["speed_rel_err"]),
            ("profile L2", l2["l2_rel"]),
            ("mass drift", c["mass_rel_drift"]),
        ]
        for label, val in checks:
            good = val < GATE
            ok &= good
            print(f"  [{'PASS' if good else 'FAIL'}] {tag} {label}: "
                  f"{val*100:.4f}% (gate {GATE*100:.1f}%)")

    # verdict.json must agree
    v_ok = ver["verdict"] == ("PASS" if ok else "FAIL")
    print(f"  [{'PASS' if v_ok else 'FAIL'}] verdict.json says {ver['verdict']} "
          f"(gates {'PASS' if ok else 'FAIL'})")
    ok &= v_ok

    print("== " + ("ALL GATES PASS" if ok else "GATE FAILURE (see verdict.json)") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
