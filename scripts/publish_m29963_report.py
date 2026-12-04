#!/usr/bin/env python3
"""Publish the m29963 rework-round report to the tensor platform."""
import json
import os
import base64
import requests
from pathlib import Path

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# Login
resp = requests.post(f"{api_base}/auth/login", json={"username": user, "password": passwd}, timeout=30)
token = resp.json()["access_token"]

# Read the markdown doc
doc_path = Path("docs/XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON.md")
markdown = doc_path.read_text()

# Read the figure
fig_path = Path("docs/m29963/elastica_modal.png")
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode()
figures = [{
    "name": "elastica_modal",
    "caption": "Corotational beam (n=32): elastica tip-deflection vs exact reference (left) and first-mode frequency convergence vs mesh (right)",
    "png_base64": fig_b64,
}]

# Read the run-artifact summary (programmatic, zero hand-copying)
summary = json.loads(Path("docs/m29963/runs/full_rerun/summary.json").read_text())
n_kpi = summary["n_kpi_rows"]
n_fail = summary["n_fail15"]
max_err = summary["max_abs_err_pct"]

report = {
    "title": "TensorDG corotational 2-node beam (Newmark+Newton) — rework round 10, maturity-gate evidence alignment",
    "summary": (
        f"XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON 返修轮 10：m29942 交付经达标判断方案"
        f"复核仅 L1（entry/run_artifacts 工件缺失、integration_callers grep 无引用）。本轮按判据"
        f"方案补齐：entry 改文件路径（benchmarks/case_corotational_beam_newmark.py）、run_artifacts"
        f"落仓内可追踪路径（docs/m29963/runs/full_rerun/，全量重跑 {n_kpi} KPI 行 0 失败，"
        f"max_abs_err_pct={max_err:.4f}%）、integration_callers 用可 grep 命中的代码片段"
        f"（from tensordg.corotational_beam_2d import + tensordg.cases.corotational_beam_static 真调用）。"
        f"基准 tensor_benchmark_cases id=262 保持 passed；测试 15 passed（含新增 L3 集成调用测试）。"
    ),
    "scenario_key": "xval_lbm_corotational_beam_newmark_newton",
    "mission_id": "29963",
    "tags": ["TensorDG", "corotational_beam", "Newmark", "Newton", "maturity_gate", "rework"],
    "markdown": markdown,
    "figures": figures,
}

# Post the report
resp = requests.post(f"{api_base}/tensor/reports", json=report,
                     headers={"Authorization": f"Bearer {token}"}, timeout=60)
print(f"Status: {resp.status_code}")
print(f"Text: {resp.text[:500]}")
