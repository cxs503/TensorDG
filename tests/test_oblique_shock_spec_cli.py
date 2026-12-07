"""Regression test: the design-doc ``suggested_command`` must run end-to-end.

Benchmark DG-OBLIQUE-SHOCK-M2-T15 (2-D oblique shock, M=2, wedge theta=15 deg,
P2) declares the reproducible command::

    python -m benchmarks.oblique_shock --M 2.0 --theta 15.0 \
        --cells 100 50 --degree 2 --output-dir <dir>

Before the CLI fix (mission m30617) that command crashed immediately with
``error: unrecognized arguments: --M 2.0 --theta 15.0 --cells 100 50`` because
``benchmarks/oblique_shock.py`` only exposed ``--case/--ncells/--degree``.  This
test pins the spec interface (``--M/--theta/--cells/--degree/--output-dir``) and
the PASS verdict on a reduced mesh (40x20, same physics and the same code path:
CLI parse -> exact RH two-state IC -> HLLC DG + TVB march -> measurement ->
verdict.json).  The full 100x50 P2 run is exercised by the benchmark itself.

The test fails before the fix (argparse exit code 2) and passes after it.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_spec_suggested_command_runs_and_passes(tmp_path):
    out = tmp_path / "spec_out"
    cmd = [
        sys.executable, "-m", "benchmarks.oblique_shock",
        "--M", "2.0", "--theta", "15.0",
        "--cells", "40", "20",
        "--degree", "2",
        "--output-dir", str(out),
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                          timeout=900)
    assert proc.returncode == 0, (
        f"spec CLI failed (rc={proc.returncode}):\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )

    verdict_path = out / "verdict.json"
    assert verdict_path.exists(), "verdict.json was not written"
    payload = json.loads(verdict_path.read_text())

    # the three design-doc quantities must be measured and finite
    for key in ("shock_angle_error", "L2_error_rho", "L2_error_p"):
        value = payload["got"][key]
        assert value is not None, f"{key} was not measured"
        assert value == value, f"{key} is NaN"  # NaN check

    # all predeclared gates must hold (rel_tol = 0.05)
    assert payload["gates"] == {
        "shock_angle_error": True,
        "L2_error_rho": True,
        "L2_error_p": True,
    }, payload["gates"]
    assert payload["verdict"] == "PASS", payload

    # supporting artifacts must exist
    assert (out / "results.json").exists()
    assert (out / "fields.npz").exists()

    # physics sanity: recovered shock angle within 5% of the exact RH angle
    beta_exact = payload["ref"]["beta_deg"]
    assert beta_exact > 0.0
    rel_angle = abs(payload["got"]["beta_hat_deg"] - beta_exact) / beta_exact
    assert rel_angle <= 0.05, rel_angle
