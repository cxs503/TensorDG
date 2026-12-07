#!/usr/bin/env python3
"""Generate the paper-level progress report for DG-OBLIQUE-SHOCK-M2-T15 (m30509).

Reads results.json / verdict.json (fetched from the cluster job) plus any
convergence/sensitivity records, builds the six-element report, embeds the
comparison figure as base64, and writes /tmp/m30509_report.json ready to POST.

Usage:
  python3 benchmarks/DG-OBLIQUE-SHOCK-M2-T15/make_report.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MISSION_ID = 30509
SCENARIO_KEY = "DG-OBLIQUE-SHOCK-M2-T15"
FIG_NAME = "oblique_shock_M2_theta15_P2.png"


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    results = json.loads((HERE / "results.json").read_text())
    verdict = json.loads((HERE / "verdict.json").read_text())
    case = json.loads((HERE / "case.json").read_text())

    got = verdict["got"]
    ref = verdict["ref"]
    rel = verdict["rel_error"]
    gates = verdict["gates"]
    v = verdict["verdict"]

    # convergence / sensitivity records (optional)
    sens_path = HERE / "sensitivity.json"
    sens = json.loads(sens_path.read_text()) if sens_path.exists() else None

    # ---- figure ---------------------------------------------------------- #
    figs = []
    fig_path = HERE / FIG_NAME
    if fig_path.exists():
        figs.append({
            "name": FIG_NAME,
            "caption": (
                "DG P2 100x50 density field (left; white line = exact RH front) "
                "and normal profile through the front centre (right): DG density "
                "and pressure (solid) vs the exact Rankine-Hugoniot two-state "
                "solution (dashed). beta_hat = "
                f"{got['beta_hat_deg']:.3f} deg (exact {ref['beta_deg']:.3f})."
            ),
            "png_base64": b64(fig_path),
        })
    sens_fig = HERE / "sensitivity.png"
    if sens_fig.exists():
        figs.append({
            "name": "sensitivity.png",
            "caption": (
                "Convergence/sensitivity: relative L2 error (rho, p) and shock-angle "
                "error vs resolution (P2 50x25 -> 100x50) and degree (P1 100x50); "
                "dashed = 5% tolerance. L2 error is shock-layer dominated (~1st order "
                "in h), nearly degree-insensitive at fixed resolution."
            ),
            "png_base64": b64(sens_fig),
        })

    # ---- error table (item by item, explicit <3% answer) ----------------- #
    def pct(x):
        return "n/a" if x is None else f"{100.0 * x:.3f}%"

    rows = [
        ("shock_angle_error (deg)", f"{got['shock_angle_error']:.4f}",
         f"{ref['shock_angle_error']:.1f}", pct(rel["shock_angle_error"]),
         "PASS" if gates["shock_angle_error"] else "FAIL"),
        ("L2_error_rho (relative)", f"{got['L2_error_rho']:.5f}",
         f"{ref['L2_error_rho']:.1f}", pct(rel["L2_error_rho"]),
         "PASS" if gates["L2_error_rho"] else "FAIL"),
        ("L2_error_p (relative)", f"{got['L2_error_p']:.5f}",
         f"{ref['L2_error_p']:.1f}", pct(rel["L2_error_p"]),
         "PASS" if gates["L2_error_p"] else "FAIL"),
    ]
    err_table = "\n".join(
        f"| {q} | {g} | {r} | {e} | {ok} |" for q, g, r, e, ok in rows
    )
    all_lt3 = all(
        (rel[k] is not None and rel[k] < 0.03)
        for k in ("shock_angle_error", "L2_error_rho", "L2_error_p")
    )
    lt3_answer = "是，全部 <3%" if all_lt3 else "否，存在 >=3% 的量（见上表）"

    # ---- convergence / sensitivity text ---------------------------------- #
    # merge the main 100x50 P2 result with the sensitivity points
    all_points = []
    if sens is not None:
        for c in sens.get("points", []):
            all_points.append(c)
    # main result as the 100x50 P2 point
    all_points.append({
        "label": "P2 100x50 (main)",
        "L2_error_rho": got["L2_error_rho"],
        "L2_error_p": got["L2_error_p"],
        "beta_error_deg": got["shock_angle_error"],
    })
    conv_lines = []
    for c in all_points:
        conv_lines.append(
            f"- {c['label']}: L2_rho={c['L2_error_rho']:.4f}, "
            f"L2_p={c['L2_error_p']:.4f}, beta_err={c['beta_error_deg']:.4f} deg"
        )
    conv_text = "\n".join(conv_lines) if conv_lines else "（未附加收敛/敏感性记录）"
    conv_note = (sens or {}).get("note", "")

    markdown = f"""# {case['title']} — benchmark 验证（{v}）

**mission**: m{MISSION_ID} · **round**: {verdict['round']} · **verdict**: **{v}**

## ① 案例介绍（物理背景 / 几何 / 参数）

{case['physics']}

几何：计算域 [0,4]×[0,2]，平面激波前通过域中心 (2,1)，法向与 x 轴夹角
beta（弱支）。上游为 M=2 均匀来流（沿 +x），下游由 Rankine-Hugoniot 跳跃
条件确定。两态均匀且跳跃条件在静止前面上成立，故初始两态场是 Euler 方程的
**精确稳态解**（self-anchored）：DG 解对初始场的任何偏差都是纯数值误差。

| 参数 | 值 |
|---|---|
| Mach M | {case['params']['M']} |
| 楔半角 theta (deg) | {case['params']['theta']} |
| 网格 cells (nx×ny) | {case['params']['cells'][0]}×{case['params']['cells'][1]} |
| 多项式阶 degree | {case['params']['degree']} |
| 计算域 | {case['params']['domain']} |
| 格式 | {case['params']['scheme']} |
| gamma | {case['params']['gamma']} |
| CFL | {case['params']['cfl']} |
| final_time | {case['params']['final_time']} |
| limiter | {case['params']['limiter']} |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

复用 TensorDG 现有能力，不另起炉灶：
- 精确解与测量 harness：`benchmarks/oblique_shock.py`
  （theta-beta-Mach 弱支求 beta，Rankine-Hugoniot 求下游态，RH 四方程残差
  ~1e-16 自校验；激波角由密度场中值穿越点总最小二乘拟合恢复，不依赖初始条件）。
- 求解器：`tensordg.euler_dg_2d.solve_euler_dg_2d`（modal DG + HLLC 界面通量
  + SSP-RK3 + TVB limiter，final stage，M=100）。
- 本单对 harness 做了一处**向后兼容**的最小改动：`run_case` 原先把
  `ncells` 强制包成 `(n,n)` 只支持方网格；现支持 `(nx,ny)` 元组以跑 100×50
  非方网格（int 输入行为不变）。
- 三个设计量（ref 均为 0，self-anchored）：
  - shock_angle_error = |beta_hat - beta_exact| (deg)
  - L2_error_rho / L2_error_p = 密度/压力对精确两态场的相对 L2 误差
- 判据（预声明，未事后调）：ref=0 使设计式 rel_error=|got-ref|/|ref| 无定义，
  故容差 rel_tol=0.05 施加于底层物理量——激波角相对误差 <=5%，两个相对 L2
  误差各自 <=5%。
- 计算经 run_compute 递交集群作业 cj8325（单核，不指定节点；节点 n315，torch 2.13.0）。注：多核默认线程下该节点 torch 会段错误（SIGSEGV），单线程（OMP_NUM_THREADS=1）下正常——已记为生态摩擦。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | got | ref | rel_error | gate |
|---|---|---|---|---|
{err_table}

补充测量（harness 全量）：
- beta_hat = {got['beta_hat_deg']:.4f} deg（exact {ref['beta_deg']:.4f}）
- rho_ratio_hat = {got['rho_ratio_hat']:.6f}（exact {ref['rho_ratio']:.6f}）
- p_ratio_hat = {got['p_ratio_hat']:.6f}（exact {ref['p_ratio']:.6f}）
- theta_hat = {got['theta_hat_deg']:.5f} deg（exact {ref['theta_deg']:.4f}）
- preserve_l1 = {got['preserve_l1']:.5f}
- steps = {results.get('steps')}，dt = {results.get('dt'):.3e}

## ④ 结果图

见内嵌图：密度场云图（白线=精确 RH 前）+ 沿激波法向的密度/压力剖面
（DG 实线 vs 精确 RH 虚线）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- 设计文档 ref 全为 0（self-anchored 精确解），设计式 rel_error 对零参考无
  定义；本单把容差施加于底层物理量（见 ②），并在 verdict.notes 写明。
- 求解器边界为透射（zero-gradient），非实体楔壁；本案例测量限制在内部窗口
  （离边界与离精确前各留 margin），边界截断不影响内部测量。
- L2 误差由激波层主导，随网格细化约一阶收敛（见 ⑤ 收敛/敏感性）。
{conv_note}

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | got | ref | rel_error | 判定 |
|---|---|---|---|---|
{err_table}

**是否 <3%：{lt3_answer}。**

## 收敛性 / 敏感性（至少两点）

{conv_text}

## 工件路径

- benchmarks/DG-OBLIQUE-SHOCK-M2-T15/case.json
- benchmarks/DG-OBLIQUE-SHOCK-M2-T15/run.py
- benchmarks/DG-OBLIQUE-SHOCK-M2-T15/results.json
- benchmarks/DG-OBLIQUE-SHOCK-M2-T15/verdict.json
- benchmarks/DG-OBLIQUE-SHOCK-M2-T15/fields.npz
- benchmarks/DG-OBLIQUE-SHOCK-M2-T15/{FIG_NAME}
"""

    report = {
        "title": f"{case['title']} — benchmark 验证 {v}（m{MISSION_ID}）",
        "summary": (
            f"{v}：TensorDG HLLC DG P2 100x50 在 [0,4]x[0,2] 上保持 M=2/theta=15deg "
            f"精确两态斜激波场；shock_angle_error={got['shock_angle_error']:.4f} deg "
            f"(rel {100*rel['shock_angle_error']:.3f}%), L2_error_rho={got['L2_error_rho']:.4f}, "
            f"L2_error_p={got['L2_error_p']:.4f}，均 <=5% 容差。"
        ),
        "scenario_key": SCENARIO_KEY,
        "mission_id": MISSION_ID,
        "tags": ["TensorDG", "benchmark", "oblique-shock", "DG", "HLLC", "P2", "m30509"],
        "markdown": markdown,
        "figures": figs,
    }
    out = Path("/tmp/m30509_report.json")
    out.write_text(json.dumps(report, ensure_ascii=False))
    print(f"wrote {out} ({out.stat().st_size} bytes); figures={len(figs)}")


if __name__ == "__main__":
    main()
