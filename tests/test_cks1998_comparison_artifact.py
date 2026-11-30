"""Regression gate for the R69 RK-DG (CKS1998) comparison artifact.

Reads ``benchmarks/cks1998/comparison.json`` back (the single source of
truth -- no hand-copied digits) and asserts the two pre-declared gates:

  G1  observed L2 convergence order on smooth advection  >= 2 (P1)
  G2  worst relative cell-average mass drift              < 1 %

plus the structural requirements of the dispatch: >= 3 grids per sweep and
every row carrying its own measured numbers.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARTIFACT = REPO / "benchmarks" / "cks1998" / "comparison.json"


def test_artifact_exists_and_is_valid_json():
    assert ARTIFACT.is_file(), f"missing {ARTIFACT}"
    d = json.loads(ARTIFACT.read_text())
    assert d["anchor"] == "REPRO-DG-CKS1998"


def test_g1_convergence_order_meets_gate():
    d = json.loads(ARTIFACT.read_text())
    conv = d["convergence"]
    assert len(conv["rows"]) >= 3, "need >= 3 grids"
    assert conv["observed_order"] >= 2.0
    assert conv["pass"] is True


def test_g2_conservation_meets_gate():
    d = json.loads(ARTIFACT.read_text())
    cons = d["conservation"]
    assert len(cons["rows"]) >= 3, "need >= 3 grids"
    assert cons["worst_rel_drift"] < 0.01
    assert cons["pass"] is True


def test_every_row_has_measured_numbers():
    d = json.loads(ARTIFACT.read_text())
    for r in d["convergence"]["rows"] + d["conservation"]["rows"]:
        assert "ncells" in r and "h" in r
        assert "steps" in r and r["steps"] > 0
    # conservation rows must carry the drift pair
    for r in d["conservation"]["rows"]:
        assert "mass0" in r and "mass_final" in r and "rel_drift" in r
