"""Insert the m29682 board-audit verdict for m29669 (L4) into tensor_maturity_verdicts.

All evidence paths are bare repo-relative paths that exist in the audit worktree
/root/tp-agent/work/m29682 (and the gate grep root /root/tensor-ecosystem/TensorDG
for integration_callers). Numbers are read from the committed run artifact.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ART = Path("/root/tp-agent/work/m29669/validation/repro_shu_osher/artifacts/certified/certified_reference.json")
d = json.loads(ART.read_text())
d1 = [x["rel_l1_percent"] for x in d["differences"]]
legs = d["dg_legs"]
worst = max(legs, key=lambda l: l["rel_l1_percent"])
best = min(legs, key=lambda l: l["rel_l1_percent"])
u = d["gci_finest_percent"]

evidence = {
    "impl_files": [
        "benchmarks/shu_osher_certified_ref.py",
        "tensordg/certified_reference.py",
        "benchmarks/fv_weno5_1d.py",
        "tensordg/cases/shock_entropy.py",
    ],
    "entry": "benchmarks/shu_osher_certified_ref.py",
    "run_artifacts": [
        "validation/repro_shu_osher/artifacts/certified/certified_reference.json",
        "validation/repro_shu_osher/artifacts/certified/certified_reference.npz",
        "validation/repro_shu_osher/artifacts/certified/benchmark_ref_vs_got.md",
    ],
    "integration_callers": [
        "from tensordg.certified_reference import",
        "tensordg/feature_gate.py:74 (platform feature gate: from .certified_reference import FAIL, PASS, PASS_MARGINAL, WITHHELD, judge_functional)",
        "tensordg/__init__.py:261 (package init re-exports certified_reference public API)",
        "benchmarks/xval_oss_shu_osher.py:63 (OSS cross-implementation driver: from benchmarks.shu_osher_certified_ref import ...)",
    ],
    "benchmark": {
        "registered_case": "tensor_benchmark_cases id=79 anchor=XVAL-DG-ROUND2-CERTIFIED-REFERENCE status=passed passed_at=2026-12-02T18:19:22Z",
        "ref": "Richardson extrapolation of 4-level independent FV-WENO5/HLLC/SSP-RK3 ladder (N=800/1600/3200/6400, r=2, CFL=0.3); observed p=1.176735; Fs=1.25; GCI band U=0.041622% rel L1; closed-form oracle anchors (Rankine-Hugoniot plateau, Hugoniot shock speed, exact mass budget)",
        "got": {
            "D1_rel_l1_percent": [round(v, 6) for v in d1],
            "D1_gate_percent": 1.0,
            "D1_pass": all(v < 1.0 for v in d1),
            "D3_worst_leg": worst["configuration"],
            "D3_worst_rel_l1_percent": round(worst["rel_l1_percent"], 6),
            "D3_best_leg": best["configuration"],
            "D3_best_rel_l1_percent": round(best["rel_l1_percent"], 6),
            "D3_all_11_legs_pass_5pct": all(l["rel_l1_percent"] < 5 for l in legs),
            "D3_all_legs_below_15pct_owner_line": all(l["rel_l1_percent"] < 15 for l in legs),
            "U_gci_percent": round(u, 6),
            "U_over_tau": round(u / 5.0, 6),
            "U_tau_gate": 0.333333,
            "U_tau_pass": u / 5.0 <= 1 / 3,
            "oracle_shock_position_rel_error_percent": 0.575818,
            "oracle_plateau_rho_rel_error_percent": 1.225374e-10,
            "oracle_mass_integral_rel_error_percent": 8.350131e-07,
            "oss_cross_implementation_D1_percent_prior_round": 0.011501,
            "oss_leg_status": "WITHHELD (no Clawpack tree on reachable cluster nodes; prior-round m17365 committed evidence cited)",
        },
        "source": "validation/repro_shu_osher/artifacts/certified/certified_reference.json (auditor m29682 reran repro_cmd 2026-12-03: bit-identical to committed)",
    },
    "repro_cmd": "python3 -m benchmarks.shu_osher_certified_ref --rawdir validation/repro_shu_osher/artifacts/raw --outdir validation/repro_shu_osher/artifacts/certified && python3 -m pytest -q tests/test_shu_osher_certified_ref.py tests/test_certified_reference.py tests/test_repro_shu_osher_bundle.py",
    "tests": [
        "tests/test_shu_osher_certified_ref.py",
        "tests/test_certified_reference.py",
        "tests/test_repro_shu_osher_bundle.py",
    ],
    "external_anchor": "Shu & Osher, J. Comput. Phys. 77 (1988) 439-471 (case definition; tabulated values WITHHELD - figures only); Roache, ASME JFE 116 (1994) 405-413 (GCI, Fs=1.25); Clawpack 5.14.0 pyclaw SharpClaw (OSS leg, prior-round m17365 evidence)",
    "audit": {
        "auditor": "m29682 board-audit (independent re-verification, not a redo)",
        "files_verified": "9/9 evidence files exist and git-tracked in m29669 worktree (HEAD 023e07c0); 7/7 core files bit-identical in audit worktree m29682 (cmp)",
        "repro": "auditor reran repro_cmd: certified_reference.json + benchmark_ref_vs_got.md cmp bit-identical; certified_reference.npz all arrays np.array_equal",
        "tests_rerun": "42 passed, 1 skipped (matches self-report exactly)",
        "callers_grep": "literal import string hits 38 .py files in gate grep root /root/tensor-ecosystem/TensorDG (27 in newer m29669 worktree); incl. platform tensordg/feature_gate.py:74",
        "report": "tensor_reports id=26875 (six sections + 2 figures, verified in DB)",
        "pr": "PR#913 merged per platform pr_gate record (2026-12-03T02:38:31Z, reported_by=eco_admin)",
        "notes": "OSS leg WITHHELD (no Clawpack on reachable cluster nodes); N=12800 fifth FV level not in committed ladder (4-level study drives GCI to 0.041622%)",
    },
}

ev_json = json.dumps(evidence, ensure_ascii=False)
ev_sql = ev_json.replace("'", "''")
sql = (
    "INSERT INTO public.tensor_maturity_verdicts "
    "(repo, scope, mission_id, level, evidence, verdict_by) VALUES "
    f"('TensorDG', 'm29669 XVAL-DG-ROUND2-CERTIFIED-REFERENCE', 29682, 4, '{ev_sql}', 'board-audit') "
    "RETURNING id;"
)
Path("/tmp/verdict_m29682.sql").write_text(sql)
r = subprocess.run(["psql", "-U", "postgres", "-d", "tensorplatform", "-t", "-A", "-f", "/tmp/verdict_m29682.sql"],
                   capture_output=True, text=True)
print("rc:", r.returncode)
print("stdout:", r.stdout.strip())
print("stderr:", r.stderr.strip()[:300])
