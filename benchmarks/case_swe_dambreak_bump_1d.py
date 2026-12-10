#!/usr/bin/env python3
"""Entry point named by the case specification of DG-SWE-DAMBRK-BUMP-1D.

The specification (``benchmarks/DG-SWE-DAMBRK-BUMP-1D/case.json``) advertises

    python benchmarks/case_swe_dambreak_bump_1d.py --ncells 200 --degree 2 \\
        --final-time 0.1 --cfl 0.12

This file makes that command work verbatim; the case itself lives in
``benchmarks/DG-SWE-DAMBRK-BUMP-1D/`` (case.json, run.py, convergence_study.py,
results.json, verdict.json).
"""
from __future__ import annotations

import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_RUN_PY = os.path.join(_HERE, "DG-SWE-DAMBRK-BUMP-1D", "run.py")

sys.path.insert(0, os.path.dirname(_HERE))

_spec = importlib.util.spec_from_file_location("dambreak_bump_run", _RUN_PY)
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)

if __name__ == "__main__":
    _run.main()
