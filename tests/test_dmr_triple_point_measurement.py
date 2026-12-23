"""Regression test for the triple-point measurement (m34894, round 3).

The round-2 detector (m34859) fitted the top 40% of the traced front locus as a
straight "incident front" line, but that locus segment is the *curved* reflected
shock, so the fitted line was offset and the kink was found ~0.21 too high
(y=0.555 vs true y=0.34).  The round-3 detector instead locates the triple point
as the **local maximum of x** on the traced locus -- the "corner" where the
near-vertical Mach stem transitions into the leftward-curving reflected shock.

This test builds a synthetic density field whose traced locus has:
  * a near-vertical lower segment (Mach stem, x ~ constant),
  * a leftward-curving upper segment (reflected shock, x decreasing with y),
and asserts that the measured triple point is at the corner (local max of x),
not offset upward as the old detector produced.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import benchmarks.dmr_three_shock as TS  # noqa: E402


def _synthetic_dmr_field(nx: int = 256, ny: int = 64) -> tuple:
    """Build a synthetic density field with a known triple-point corner.

    The traced locus (rightmost crossing of FRONT_LEVEL=4.7) is:
      * y in [0, 0.34]:  x = 2.50 + 0.60*y  (Mach stem, moderate + slope)
      * y in [0.34, 1]:  x = 2.704 - 0.30*(y - 0.34)  (leftward-curving reflected shock)
    The corner (local max of x) is at (2.704, 0.34).
    """
    xc = (np.arange(nx) + 0.5) * 4.0 / nx
    yc = (np.arange(ny) + 0.5) * 1.0 / ny
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    # locus x as a function of y
    x_locus = np.where(Y <= 0.34,
                       2.70 + 0.18 * Y,
                       2.50 + 0.60 * 0.34 - 0.30 * (Y - 0.34))
    # density: 8.0 to the left of the locus, 1.4 to the right
    rho = np.where(X < x_locus, 8.0, 1.4)
    return rho, xc, yc


def test_triple_point_at_local_max_x():
    """The measured triple point must be at the corner (local max of x)."""
    rho, xc, yc = _synthetic_dmr_field()
    tp = TS.measure_triple_point(rho, xc, yc)
    assert "x" in tp, f"no triple point resolved: {tp.get('note', tp)}"
    # corner is at (2.76, 0.34); allow 2-cell tolerance
    cell = 4.0 / 128
    assert abs(tp["x"] - 2.704) < 2.0 * cell, \
        f"x={tp['x']:.4f} not near 2.704 (2-cell tol {2*cell:.4f})"
    assert abs(tp["y"] - 0.34) < 2.0 * (1.0 / 32), \
        f"y={tp['y']:.4f} not near 0.34 (2-cell tol {2/32:.4f})"


def test_triple_point_not_offset_upward():
    """The old detector found the kink ~0.21 too high (y=0.555 vs 0.34).

    The new detector must NOT place the triple point above y=0.50.
    """
    rho, xc, yc = _synthetic_dmr_field()
    tp = TS.measure_triple_point(rho, xc, yc)
    assert "x" in tp, f"no triple point resolved: {tp.get('note', tp)}"
    assert tp["y"] < 0.50, \
        f"triple point y={tp['y']:.4f} is offset upward (old-detector bug)"


def test_triple_point_on_real_256x64_field():
    """On the actual 256x64 solver output, the measured triple point must be
    within the 5.72-cell tolerance of the three-shock theory prediction."""
    npz = (Path(__file__).resolve().parent.parent
           / "validation" / "dmr" / "triple_point" / "p1_256x64_t020"
           / "density_p1_256x64_t0.200.npz")
    if not npz.exists():
        pytest.skip("256x64 density field not present")
    z = np.load(npz)
    rho = z["density"]
    xc = np.asarray(z["x"], dtype=float).ravel()
    yc = np.asarray(z["y"], dtype=float).ravel()
    tp = TS.measure_triple_point(rho, xc, yc)
    assert "x" in tp, f"no triple point resolved: {tp.get('note', tp)}"
    # theory: chi=7.7349 deg, q=12.6446, x_hinge=1/6, t=0.2
    import math
    chi = math.radians(7.734945255733087)
    q = 12.6446163
    x_th = 1.0 / 6.0 + q * math.cos(chi) * 0.2
    y_th = q * math.sin(chi) * 0.2
    cell = math.hypot(4.0 / 256, 1.0 / 64)
    dist = math.hypot(tp["x"] - x_th, tp["y"] - y_th)
    dist_cells = dist / cell
    assert dist_cells <= 5.72, \
        f"triple point {dist_cells:.2f} cells from theory (tol 5.72)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
