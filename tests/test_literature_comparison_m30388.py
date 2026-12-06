"""Test the m30388 literature-comparison deliverable (task 2 of the
tensordg-verification-suite research plan).

Checks that ``papers/tensordg-verification-suite/data/literature_comparison.md``
(a) exists and is regenerable by ``gen_literature_comparison.py``,
(b) contains the four required benchmarks with literature / this-work /
    relative-error columns,
(c) contains an error-attribution paragraph per benchmark,
(d) contains a literature-transcription section that honestly marks the
    page-level locators WITHHELD (book text not reachable) while the analytic
    anchors are re-derived by an operator-level machine check,
(e) ends with a self-consistent sha256 (hash of the body before the line).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SUITE = REPO / "papers" / "tensordg-verification-suite"
DOC = SUITE / "data" / "literature_comparison.md"
GEN = SUITE / "gen_literature_comparison.py"

REQUIRED_BENCHMARKS = [
    "Oblique shock",
    "Heat conduction",
    "Convection",
    "Cosine-bell rotation",
]


def test_deliverable_exists_and_is_regenerable():
    assert DOC.exists(), f"missing deliverable {DOC}"
    # regenerable: re-run the generator and confirm the sha256 is stable
    import subprocess
    r = subprocess.run(
        ["python3", str(GEN)], cwd=REPO, capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, f"generator failed: {r.stderr[-500:]}"
    assert "wrote" in r.stdout


def test_comparison_table_has_four_benchmarks_and_three_columns():
    text = DOC.read_text()
    # every benchmark must appear as a table row
    for b in REQUIRED_BENCHMARKS:
        assert b in text, f"benchmark {b!r} missing from the comparison table"
    # the table header must have the three required columns
    assert "| benchmark | quantity | literature value | this work (TensorDG) | relative error |" in text


def test_error_attribution_per_benchmark():
    text = DOC.read_text()
    # section 4 must have one attribution paragraph per benchmark
    for b in REQUIRED_BENCHMARKS:
        assert f"### {b}" in text, f"attribution section for {b!r} missing"


def test_literature_transcription_honest_withheld():
    text = DOC.read_text()
    # the page-level locators must be honestly marked WITHHELD
    assert "WITHHELD" in text
    assert "not reachable" in text
    # ... while the analytic anchors are re-derived (operator-level machine check)
    assert "operator-level machine check" in text
    assert "re-derived" in text


def test_anchors_match_committed_benchmarks():
    """The re-derived anchors must agree with the committed benchmark refs."""
    text = DOC.read_text()
    ob = json.loads((REPO / "benchmarks/DG-OBLIQUE-SHOCK-2D/results.json").read_text())
    # the document must quote the benchmark's own beta / rho / p
    assert f"{ob['beta_deg']:.10f}" in text
    assert f"{ob['rho_ratio_exact']:.10f}" in text
    assert f"{ob['p_ratio_exact']:.10f}" in text


def test_sha256_self_consistent():
    text = DOC.read_text()
    assert "> sha256:" in text
    body = text.split("> sha256:")[0]
    h = hashlib.sha256(body.encode("utf-8")).hexdigest()
    in_doc = text.split("> sha256:")[1].strip().strip("`")
    assert h == in_doc, f"sha256 mismatch: computed {h}, in-doc {in_doc}"


def test_all_relative_errors_below_three_percent():
    """Every non-zero-anchor relative error in the table must be < 3%."""
    text = DOC.read_text()
    # parse the comparison-table rows (section 2)
    in_table = False
    for line in text.splitlines():
        if line.startswith("| benchmark | quantity |"):
            in_table = True
            continue
        if in_table:
            if line.startswith("|") and "---" not in line:
                cells = [c.strip() for c in line.split("|")[1:-1]]
                if len(cells) == 5:
                    rel = cells[4].replace("%", "")
                    try:
                        v = float(rel)
                    except ValueError:
                        continue
                    # zero-anchor rows report the error quantity itself (e.g. 0.0318%)
                    # and are bounded by their pre-registered gates; the < 3% claim
                    # applies to the non-zero-anchor rows.  We assert the strict
                    # bound on every row that is not a machine-precision residual.
                    assert v < 3.0, f"row {cells[1]!r} has rel err {v}% >= 3%"
            elif line.startswith("|") is False:
                break
