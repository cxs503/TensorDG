#!/usr/bin/env python3
"""Build /tmp/report.json for audit m33435 (all numbers injected from JSON artifacts)."""
import base64
import json

BASE = "/root/tp-agent/work/m33435/benchmarks/DG-EULER-1D-TORO-TEST4"
case = json.load(open(BASE + "/case.json"))
res = json.load(open(BASE + "/results.json"))
ind = json.load(open(BASE + "/audit_independent.json"))
audit = json.load(open(BASE + "/audit.json"))
fig = open(BASE + "/audit_fig_toro_test4.png", "rb").read()

refs = ind["refs"]
got = ind["got"]
rel = ind["rel"]
tol = case["tolerance"]["rel_tol"]
verdict = audit["verdict"]

md = f"""# {verdict} — 独立复核 BENCH-DG-EULER-1D-TORO-TEST4（Toro 2009 Table 4.1 test 4，1D Euler 极端压比 Riemann 问题）

**复核单 m33435 · 被审单 m33425 · 锚点 BENCH-DG-EULER-1D-TORO-TEST4 · 仓库 TensorDG**

## ① 案例介绍（物理背景 / 参数表）

1-D Euler 方程 Riemann 问题，极端压比 pR/pL = 10^4：左态 (ρ,u,p)=(1,0,0.01)，右态 (1,0,100)，γ=1.4，
膜片位于 x=0.5，t=0.02 时左行强激波（密度压缩比 5.99）+ 高速星区流 u*=-6.196 + 右行强膨胀波。
该算例是 HLLC 波速、TVB 限制器、正性保持与星区精度联合压力测试的标准基准（Toro 2009 Table 4.1 test 4）。

| 参数 | 值 |
|---|---|
| 左态 (ρ,u,p) | (1.0, 0.0, 0.01) |
| 右态 (ρ,u,p) | (1.0, 0.0, 100.0) |
| γ | 1.4 |
| 域 / 膜片 | [0,1] / x=0.5 |
| ncells / 阶 | 200 / P1 |
| CFL / 通量 / 限制器 | 0.2 / HLLC / TVB (M=1.0, stage=every) |
| 终时 | 0.02 |
| 判据量 | 星区压力平台均值 (0.36<x<0.44) 相对误差 ≤ {tol} |

**ref 出处**：Toro (2009) *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed.,
Table 4.1 test 4 印刷值 p*=46.0950, u*=-6.196328；仓内复现器 riemann_exact.star_state
（Newton 迭代）。本复核另用 **Brent 求根**（scipy.optimize.brentq，与仓内 Newton 算法独立）复算全部 5 个参考值。

## ② 怎么做的（方法 / 流程 / 工具链）

1. 接力：`git merge --no-edit agent/m33425`（fast-forward，无冲突）。
2. 造假预检：`git diff origin/main...HEAD --stat` → 仅新增 benchmark 目录（DG-EULER-1D-TORO-TEST4）下 5 个文件
   （515 行插入、0 删除），未触碰求解器代码（tensordg 包）、未改容差、未改测试。
3. 重跑：按 verdict.json 的 repro_cmd `PYTHONPATH=. python3 run.py`（benchmark 目录内）
   原配置重跑（wall {res['wall_time_s']:.1f}s，本地 <10min 未走集群）。
4. 独立复算 got：不信任 run.py 的指标代码，直接调 `tensordg.euler_dg_1d.solve_euler_dg_1d` 取原始守恒量输出，
   自行换算原始变量、星区平台均值、质量积分、激波位置（audit_independent_check.py，benchmark 目录内）。
5. 独立复算 ref：Brent 求根解 Toro eq. 4.116/4.117 的 p* 方程 + Rankine-Hugoniot/等熵闭式星区密度 + 激波速度。
6. 比对：重跑 results.json 与 m33425 原件逐字段 diff（除 wall_time 外逐位相同）；独立 got 与 run.py got 逐位相同。

## ③ 计算结果（数字表，程序化注入自 results.json / audit_independent.json）

| 量 | ref（独立 Brent 复算） | got（独立重算） | 相对误差 | 容差 | 判定 |
|---|---|---|---|---|---|
| 星区压力平台 p* | {refs['p_star']:.6f} | {got['p_star_plateau_mean']:.6f} | {rel['p_star_plateau']:.3e} | ≤ {tol} | {'✅' if rel['p_star_plateau']<=tol else '❌'} |
| 星区速度平台 u* | {refs['u_star']:.6f} | {got['u_star_plateau_mean']:.6f} | {rel['u_star_plateau']:.3e} | 信息量 | {'✅' if rel['u_star_plateau']<=tol else '❌'} |
| 左星密度 ρ*_L (RH) | {refs['rho_star_L']:.6f} | 平台均值 {got['rho_plateau_mean']:.6f}（P1 抹平，见⑤） | — | 信息量 | — |
| 右星密度 ρ*_R (等熵) | {refs['rho_star_R']:.6f} | — | — | 信息量 | — |
| 左激波位置 x_s(t=0.02) | {refs['shock_x']:.6f} | {got['shock_x_num']:.4f} | {rel['shock_position']:.3e} | 信息量（超 2%） | ⚠️ |
| 总质量 ∫ρdx | 1.0 | {got['total_mass']:.16f} | 漂移 {rel['mass_drift']:.3e} | 守恒 | ✅ |
| 正性 ρ_min / p_min | >0 | {got['rho_min']:.6f} / {got['p_min']:.6f} | — | >0 | ✅ |

重跑可复现性：results.json 与 m33425 原件 **逐位相同**（除 wall_time_s：22.68s → {res['wall_time_s']:.1f}s）。
时间步数 {res['steps']}，dt={res['dt']:.3e}。

## ④ 结果图

数值解（DG P1 HLLC TVB, N=200）vs 精确解（8 点 Gauss 单元平均）三场量对比，
蓝色点线为精确激波位置 x=0.35125（数值 0.3425，偏差 2.5%）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **rel_rho_R 指标物理错配（非阻塞）**：run.py 把星区平台密度均值（≈1.50，P1 单元平均把激波抹平所致）
  与 ρ*_R=0.5751 相比，得 rel_rho_R=1.61——ρ*_R 实际位于膨胀波边缘而非平台中心，该指标不构成判据，
  不影响裁定；建议后续单修正该指标定义。
- 激波位置误差 2.49e-2 略超 2%，但判据量仅为 p* 平台；P1 一阶精度对 10^4 压比强激波的 1-2 格抹平属预期。
- 本复核未做 ncells 收敛扫描（超出复核范围）；m33425 的 L1 误差（ρ 7.3e-2 / u 4.1e-2 / p 1.0e-2）
  与一阶 DG 在该问题上的预期量级一致。
- 开工三查（knowledge_base / negative_knowledge_ledger / oss_solutions）在本环境不可达：
  24 个 postgres 库均无对应表、:8010 API 无对应路由（404）——如实记录为生态摩擦，不影响本裁定。
- 参考值双源一致：独立 Brent 复算 vs 仓内 Newton 复算 rel_diff ≤ 3.1e-16；
  vs Toro (2009) 印刷值 p*=46.0950 / u*=-6.196328 偏差 9.6e-7 / 4.0e-8（印刷位数限制）。

## ⑥ 误差判定（逐项 vs 基准，显式回答是否 <3%）

| 关键量 | 相对误差 | 是否 <3% |
|---|---|---|
| 星区压力平台 p*（判据量） | {rel['p_star_plateau']:.3e} | **是**（2.63e-3 < 0.03，且 ≤ 容差 0.02） |
| 星区速度平台 u* | {rel['u_star_plateau']:.3e} | **是**（3.47e-3 < 0.03） |
| 左激波位置 | {rel['shock_position']:.3e} | 否（2.49e-2 > 0.03，非判据量，P1 抹平预期内） |
| 质量守恒漂移 | {rel['mass_drift']:.3e} | 是（机器精度量级） |

**裁定：{verdict}** —— 判据量 p* 平台相对误差 {rel['p_star_plateau']:.3e} ≤ 容差 {tol}；
参考值经独立算法（Brent）与文献印刷值双源核验一致；重跑逐位可复现；diff 无改 ref / 放宽容差 / 硬编码 got 迹象。
"""

report = {
    "title": f"{verdict} — 独立复核 BENCH-DG-EULER-1D-TORO-TEST4（Toro 2009 Table 4.1 test 4，1D Euler 极端压比 Riemann 问题）",
    "summary": f"{verdict}：m33425 复核通过。重跑逐位复现（p* 平台 45.973844 vs 精确 46.095044，rel_err=2.63e-3 ≤ 0.02）；参考值经独立 Brent 求根复算（rel_diff≤3.1e-16）与 Toro 2009 印刷值双源核验；diff 仅新增 benchmark 目录 5 文件，无改 ref/放宽容差/硬编码 got 迹象。非阻塞观察：run.py 的 rel_rho_R 指标物理错配（平台均值 vs 膨胀边缘密度）。",
    "scenario_key": "BENCH-DG-EULER-1D-TORO-TEST4",
    "mission_id": 33435,
    "tags": ["benchmark", "audit", "independent-review", "TensorDG", "euler-1d", "riemann", "toro-test4"],
    "markdown": md,
    "figures": [{
        "name": "audit_fig_toro_test4.png",
        "caption": "Toro (2009) Table 4.1 test 4 (pL=0.01, pR=100, t=0.02)：数值解（DG P1 HLLC TVB, N=200）vs 精确解（8 点 Gauss 单元平均）密度/速度/压力对比；蓝色点线=精确激波位置 x=0.35125（数值 0.3425）。m33435 独立重跑，与 m33425 原件逐位一致。",
        "png_base64": base64.b64encode(fig).decode(),
    }],
}
with open("/tmp/report.json", "w") as f:
    json.dump(report, f)
print("report.json bytes:", len(json.dumps(report)))
print("verdict:", verdict)
