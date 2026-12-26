"""Generate verdict.json for DG-SLOTTED-CYL-ROT-64-P2 from results.json.

Gates (zero_ref_convention, same as the predecessor case DG-ZALESAK-SLOTTED-CYL):
  * G1_DECLARED: relative_l1_disk <= rel_tol (0.1).  ref=0 -> ratio undefined,
    the error quantity itself is the gate.
  * G2_MASS:     mass_drift_rel <= 1e-12 (conservation to machine precision).
verdict = PASS iff all gates pass.

Usage:
  python3 benchmarks/DG-SLOTTED-CYL-ROT-64-P2/make_verdict.py
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
MISSION_ID = 35346
ROUND = 1
REL_TOL = 0.1
MASS_TOL = 1e-12


def main():
    with open(os.path.join(HERE, "case.json")) as f:
        spec = json.load(f)
    with open(os.path.join(HERE, "results.json")) as f:
        r = json.load(f)

    rel_l1 = float(r["relative_l1_disk"])
    mass_drift = float(r["mass_drift_rel"])

    g1 = rel_l1 <= REL_TOL
    g2 = mass_drift <= MASS_TOL
    verdict = "PASS" if (g1 and g2) else "FAIL"

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "disk_relative_l1_error": 0.0,
            "global_mass_drift": 0.0,
        },
        "got": {
            "disk_relative_l1_error": rel_l1,
            "global_mass_drift": mass_drift,
            "peak_retention": float(r["peak_retention"]),
        },
        "rel_error": {
            "disk_relative_l1_error": None,
            "global_mass_drift": None,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "disk-relative L1 error after one revolution",
            "zero_ref_convention": ("ref=0 quantities: |got-ref|/|ref| undefined; "
                                    "the error quantity itself is gated "
                                    "(relative_l1_disk <= 0.1, mass_drift_rel <= 1e-12)"),
        },
        "gates": {
            "G1_DECLARED": g1,
            "G2_MASS": g2,
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-SLOTTED-CYL-ROT-64-P2/run.py",
        "artifacts": [
            "benchmarks/DG-SLOTTED-CYL-ROT-64-P2/case.json",
            "benchmarks/DG-SLOTTED-CYL-ROT-64-P2/run.py",
            "benchmarks/DG-SLOTTED-CYL-ROT-64-P2/results.json",
            "benchmarks/DG-SLOTTED-CYL-ROT-64-P2/verdict.json",
            "benchmarks/DG-SLOTTED-CYL-ROT-64-P2/fig_fields.png",
            "benchmarks/DG-SLOTTED-CYL-ROT-64-P2/fig_convergence.png",
        ],
        "notes": "",
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=2)
    print(json.dumps({"verdict": verdict, "gates": verdict_doc["gates"],
                      "relative_l1_disk": rel_l1, "mass_drift_rel": mass_drift},
                     indent=2))


if __name__ == "__main__":
    main()
