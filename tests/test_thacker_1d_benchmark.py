"""Regression tests for the DG-SWE-THACKER-1D benchmark (round 2, mission 31374).

What is tested
--------------
1. the *reference* itself: the certified Thacker planar-surface solution must
   have identically zero analytic PDE residuals, must agree bitwise with the
   repo copy (``tensordg.swe_exact.thacker_planar_basin``), and the formula
   quoted by the original design spec must be *falsified* (it is not a
   solution of the nonlinear SWE; the spec's "still water" state is an
   equilibrium);
2. the DG solver against the certified reference: free surface, velocity and
   depth errors, the mass balance and the energy balance;
3. the round-1 post-processing artefact: with the trapezoidal bed cell
   average ``(zb_L + zb_R)/2`` the reported free-surface error is ~0.0122 % at
   N = 64 and scales like ``O(dx^2)`` -- *that* is what round 1's "EOC 2.01"
   measured.  With the exact bed cell average the free-surface error drops to
   round-off level (the solution is a polynomial of degree <= 2 and the DG
   space contains it exactly, so the semi-discrete residual vanishes).

Run:
    PYTHONPATH=. python -m pytest tests/test_thacker_1d_benchmark.py -q
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks" / "DG-SWE-THACKER-1D"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module          # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


thacker_ref = _load("dg_swe_thacker_reference", BENCH / "reference.py")
thacker_run = _load("dg_swe_thacker_run", BENCH / "run.py")

CASE = json.loads((BENCH / "case.json").read_text())
PARAMS = thacker_run._params(CASE)
REL_TOL = float(CASE["tolerance"]["rel_tol"])


@pytest.fixture(scope="module")
def main_run():
    """The benchmark configuration of ``case.json`` (N=64, P=2, t=0.5 s)."""
    return thacker_run.run_case(CASE, verbose=False)


@pytest.fixture(scope="module")
def certificate():
    return {
        "reference": thacker_ref.certify_reference(PARAMS),
        "spec_literal": thacker_ref.certify_spec_literal_formula(PARAMS),
        "still_water": thacker_ref.certify_still_water_equilibrium(PARAMS),
    }


# ---------------------------------------------------------------------------
# 1. the reference
# ---------------------------------------------------------------------------

class TestReferenceCertificate:
    def test_pde_residuals_vanish(self, certificate):
        r = certificate["reference"]
        assert r["mass_residual_max_abs"] == 0.0
        assert r["momentum_residual_max_abs"] == 0.0

    def test_scalar_identities_hold(self, certificate):
        r = certificate["reference"]
        for key in ("identity_I1_s_t_minus_2h0u_over_R2",
                    "identity_I2_eta_c_t_plus_us",
                    "identity_I3_u_t_plus_gs"):
            assert abs(r[key]) < 1e-14, f"{key} = {r[key]}"

    def test_matches_repo_reference(self, certificate):
        diffs = [v for k, v in certificate["reference"].items()
                 if k.startswith("repo_max_abs_diff")]
        assert diffs, "repo cross-check did not run"
        assert max(diffs) < 1e-14, f"reference differs from tensordg.swe_exact: {max(diffs)}"

    def test_mass_and_energy_balances_close(self, certificate):
        r = certificate["reference"]
        assert r["mass_balance_closure_rel"] < 1e-5
        assert r["energy_balance_closure_rel"] < 1e-5

    def test_spec_literal_formula_is_not_a_solution(self, certificate):
        """The design spec's quoted exact solution must be falsified."""
        s = certificate["spec_literal"]
        assert s["surface_mass_residual_max_abs"] > 1.0
        assert s["surface_momentum_residual_max_abs"] > 1.0
        assert s["depth_mass_residual_max_abs"] > 1.0

    def test_spec_still_water_is_an_equilibrium(self, certificate):
        """'Still water' on the parabolic bed cannot start the oscillation."""
        s = certificate["still_water"]
        assert s["surface_elevation_max_abs"] < 1e-14
        assert s["mass_residual_max_abs"] < 1e-14
        assert s["momentum_residual_max_abs"] < 1e-12


# ---------------------------------------------------------------------------
# 2. the DG solver against the certified reference
# ---------------------------------------------------------------------------

class TestBenchmarkAccuracy:
    def test_eta_error_within_tolerance(self, main_run):
        err = main_run["errors"]["eta_rel_l2"]
        assert err < REL_TOL, f"eta relative L2 error {err*100:.6f}% > {REL_TOL*100:.1f}%"

    def test_u_error_within_tolerance(self, main_run):
        err = main_run["errors"]["u_rel_l2"]
        assert err < REL_TOL, f"u relative L2 error {err*100:.6f}% > {REL_TOL*100:.1f}%"

    def test_h_error_within_tolerance(self, main_run):
        err = main_run["errors"]["h_rel_l2"]
        assert err < REL_TOL, f"h relative L2 error {err*100:.6f}% > {REL_TOL*100:.1f}%"

    def test_mass_balance_closure(self, main_run):
        m = main_run["mass"]
        assert m["volume_rel_err_pct"] < 1e-8
        assert m["volume_change_rel_err_pct"] < 1e-6

    def test_energy_balance_closure(self, main_run):
        e = main_run["energy"]
        assert e["energy_std_change_rel_err_pct"] < 1e-2

    def test_final_time_reached(self, main_run):
        assert main_run["solver"]["reached_final_time"]

    def test_depth_stays_wet(self, main_run):
        assert min(main_run["fields"]["eta_num"]) > 0.0


# ---------------------------------------------------------------------------
# 3. the round-1 post-processing artefact
# ---------------------------------------------------------------------------

class TestRound1PostprocessingArtifact:
    def test_round1_metric_reproduces_published_number(self, main_run):
        """Round 1 reported 0.012188 % with the trapezoidal bed cell average."""
        v = main_run["errors"]["eta_rms_over_max_round1"] * 100.0
        assert abs(v - 0.012188) < 5e-4, f"round-1 metric {v:.6f}% != 0.012188%"

    def test_artifact_scales_like_dx_squared(self):
        """The round-1 'EOC 2.01' is the artefact (O(dx^2)), not the solver."""
        errs = []
        for n in (16, 32):
            res = thacker_run.run_case(CASE, ncells=n, degree=2, verbose=False)
            errs.append((n, res["errors"]["eta_rms_over_max_round1"]))
        (n1, e1), (n2, e2) = errs
        eoc = math.log(e1 / e2) / math.log(n2 / n1)
        assert 1.8 < eoc < 2.2, f"artefact EOC {eoc:.3f} is not ~2"

    def test_corrected_metric_is_below_tolerance_on_every_mesh(self):
        for n in (16, 32):
            res = thacker_run.run_case(CASE, ncells=n, degree=2, verbose=False)
            assert res["errors"]["eta_rel_l2"] < REL_TOL
