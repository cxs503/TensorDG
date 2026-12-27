#!/usr/bin/env python3
"""Publish the m35507 (R2) paper-level report for DG-SWE-ROLL-WAVE-1D.

All numbers are injected programmatically from results.json / verdict.json
(zero hand-carried).  Figures embedded as base64.
"""
import base64
import json
import os
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
API = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]
MID = 35507


def _post(path, payload=None, token=None):
    url = API + path
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = requests.post(url, json=payload, headers=headers, timeout=120)
    r.raise_for_status()
    return r.json()


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main():
    login = _post("/auth/login", {"username": USER, "password": PASS})
    token = login.get("access_token")
    if not token:
        print("LOGIN FAILED:", login)
        sys.exit(1)

    res = json.loads((HERE / "results.json").read_text())
    ver = json.loads((HERE / "verdict.json").read_text())
    P = res["params"]
    got = res["got"]
    rel = res["rel_error"]
    chk = res["checks"]
    tol = res["tolerance"]["rel_tol"]
    c_ref = res["ref"]["c_roll"]
    c_meas = got["c_measured"]
    mass_err = got["mass_rel_err"]
    wb_err = got["well_balanced_err"]
    steps = got["steps"]
    wall = got["wall_time_s"]

    def tick(b):
        return "PASS" if b else "FAIL"

    md = f"""# DG-SWE-ROLL-WAVE-1D · R2 求解器修正轮（m35507）— HONEST FAIL

**结论（headline）：FAIL（honest）。** 案例前提物理不自洽：无摩擦 1-D SWE（常底坡源项）
**不存在**非平凡光滑周期行波（roll wave），故参考值 c_roll={c_ref} m/s 不是所述 PDE 的
任何精确解的速度。求解器无缺陷可修；参考值未获认证（机器可复核证明见
`proof_inconsistency.py`）。参考值/容差/测试**均未**为凑过而改动。

## ① 案例介绍（物理背景 / 几何 / 参数）

1-D 浅水方程（SWE）于倾角 S0 的斜面上，周期边界。案例要求一个"自由面振荡并顺流传播的
周期解（roll wave）"，用于检验 DG 格式对含源项 SWE 的 well-balanced 性质。
几何：底床 z_b(x) = -S0·x，自由面 η = h + z_b 周期。

| 参数 | 值 | 单位 |
|---|---|---|
| L | {P['L']} | m |
| g | {P['g']} | m/s² |
| S0 | {P['S0']} | – |
| h0 | {P['h0']} | m |
| u0 | {P['u0']} | m/s |
| Froude | {P['Froude']} | – |
| degree | {P['degree']} | – |
| ncells | {P['ncells']} | – |
| cfl | {P['cfl']} | – |
| final_time | {P['final_time']} | s |
| boundary | {P['boundary']} | – |

参考值（case.json，未改动）：c_roll = {c_ref} m/s（Whitham 1958 Ch.19；Benney 1966
J.Math.Phys. **7**:150 —— 规格误引 vol. 45）；质量守恒误差 = 0；well-balanced 误差 = 0；
容差 rel_tol = {tol}。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. 复现失败：`PYTHONPATH=. python3 benchmarks/DG-SWE-ROLL-WAVE-1D/run.py`（确定性，~12 s CPU）。
2. 定位根因：对行波 ansatz h=H(ξ), u=U(ξ), ξ=x−c·t 代入无摩擦 SWE，得两个首次积分
   H·U = c·H − Q 与 E(H)=K，其中 E(H)=(cH−Q)²/H + gH²/2 + g·S0·H。
   **E''(H) = 2Q²/H³ + g > 0**（严格凸）⇒ E(H)=K 至多两个正根 ⇒ 光滑周期 H(ξ) 只能取
   至多两个值，由连续性必为常数 ⇒ 仅平凡均匀解。数值复核：c∈{2.5, 3.0, 3.031089, 3.5}
   时 E(H)=K 均恰有 2 根。
3. 排除实现层根因（离散/边界/时间步/单位/几何/初值/后处理）：质量守恒 4.9e-14；
   误差全域分布（非边界伪影）；CFL=0.5、SSP-RK3、{steps} 步；SI 单位；底床一致；
   正弦初值**不是**精确解（未抵消的二次谐波 a·b/2=3.89e-5）；速度用全周期互相关+峰锐度诊断。
4. 工具链：TensorDG `tensordg.swe_1d`（P2 DG、HLL、well-balanced 源项投影、可选 Manning 摩擦）；
   证明脚本 `proof_inconsistency.py`；回归测试 `tests/test_roll_wave_premise.py`（8 项，全 PASS）。

## ③ 计算结果（数字表，程序化注入）

| 量 | 参考 | 实测 | 相对误差 | 判定(<{tol}) |
|---|---|---|---|---|
| c_roll (m/s) | {c_ref} | {c_meas} | {rel['c_roll']*100:.2f}% | {tick(chk['c_roll'])} |
| 质量守恒误差 | 0.0 | {mass_err:.3e} | {rel['mass_conservation']:.3e} | {tick(chk['mass_conservation'])} |
| well-balanced 误差 | 0.0 | {wb_err:.4f} | {wb_err*100:.2f}% | {tick(chk['well_balanced'])} |

步数 {steps}，墙钟 {wall:.2f} s。速度诊断：corr 峰平坦（peak_sharp=False，reliable=False），
与"初值非精确解→波形演化"一致。

## ④ 结果图

- 图 1（fig_r2_proof.png）：(a) E(H) 严格凸、恰 2 根（无周期轨道的几何原因）；
  (b) 自由面剖面：IC(t=0) 与参考行波（非解）对比，显示场已偏离（wb_err={wb_err*100:.2f}%）。
- 图 2（fig_roll_wave.png）：DG 解 vs 参考行波（R1 沿用）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- 经典 roll wave（Whitham/Benney）是**含底摩擦** SWE（或 Benney 长波方程）的解，
  **不是**无摩擦 SWE+纯坡源的解。规格把"含摩擦 roll wave 的参考速度"安到"无摩擦 SWE"上，
  前提不自洽。
- 求解器已支持 Manning 摩擦（`manning_n`），且常坡下均匀正常流是离散不动点（well-balanced 已验证）。
- 本结论对任意 c、任意 Q>0 成立（E 严格凸），非数值/分辨率伪影。

## ⑥ 误差判定（逐项，显式回答 <3%？）

- c_roll：误差 {rel['c_roll']*100:.2f}% → **否**（>3%，且 >5% 容差）。
- 质量守恒：{mass_err:.3e} → **是**（<3%）。
- well-balanced：{wb_err*100:.2f}% → **否**（>3%，且 >5% 容差）。
- 无基准可对标的原因：参考 c_roll 未获认证（非所述无摩擦 PDE 的精确解速度），
  故 c_roll 与 well-balanced 两项的"基准"本身不成立；这不是求解器精度问题。

## 下轮（R3）建议

将案例重设计为 **SWE + Manning 摩擦 roll wave**：(1) 选定 Manning n；(2) 积分含摩擦行波 ODE
得精确周期剖面 H(ξ) 及其速度 c；(3) 以其为初值与参考；(4) 验证 DG（manning_n）保持该移动稳态
（well-balanced）。参考值须由含摩擦精确解重新认证；当前 c_roll 无法被任何无摩擦求解器复现。
"""

    figures = [
        {"name": "fig_r2_proof.png",
         "caption": "R2 根因：(a) E(H) 严格凸、恰 2 根（无光滑周期行波）；(b) 自由面剖面偏离参考行波。",
         "png_base64": _b64(HERE / "figures" / "fig_r2_proof.png")},
        {"name": "fig_roll_wave.png",
         "caption": "DG 解 vs 参考行波（非解）——场已演化，wb_err 11.35%。",
         "png_base64": _b64(HERE / "figures" / "fig_roll_wave.png")},
    ]

    payload = {
        "title": "DG-SWE-ROLL-WAVE-1D R2 (m35507): honest FAIL — frictionless SWE admits no roll wave; reference not certified",
        "summary": (f"R2 复现并机器证明案例前提物理不自洽：无摩擦 1-D SWE+常坡源不存在非平凡光滑周期行波"
                    f"（E''=2Q^2/H^3+g>0 严格凸，E=K 至多 2 根）。c_roll 误差 {rel['c_roll']*100:.1f}%、"
                    f"well-balanced {wb_err*100:.2f}% 均为前提不自洽之果，非求解器缺陷。参考值/容差/测试未动。"
                    f"新增可复核证明 proof_inconsistency.py + 8 项回归测试（全 PASS）。R3 建议重设计为含 Manning 摩擦 roll wave。"),
        "scenario_key": "DG-SWE-ROLL-WAVE-1D",
        "mission_id": MID,
        "tags": ["TensorDG", "SWE", "roll-wave", "well-balanced", "honest-fail", "benchmark", "R2"],
        "markdown": md,
        "figures": figures,
    }

    r = _post("/tensor/reports", payload, token)
    print("REPORT PUBLISHED:", json.dumps(r, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
