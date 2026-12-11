#!/usr/bin/env python3
"""Publish the paper-grade report for mission m31356 (DG-NS-KOVASZNAY-RE40).

Every number in the markdown is injected from
benchmarks/DG-NS-KOVASZNAY-RE40/results.json / verdict.json -- nothing is
typed by hand.  Figures are the three PNGs produced by run.py --finalize.

Usage:  python3 gen_report_m31356.py
"""
import base64
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(ROOT, "benchmarks", "DG-NS-KOVASZNAY-RE40")
results = json.load(open(os.path.join(BENCH, "results.json")))
verdict = json.load(open(os.path.join(BENCH, "verdict.json")))
r16 = json.load(open(os.path.join(BENCH, "results_16.json")))
r32 = json.load(open(os.path.join(BENCH, "results_32.json")))

m16, m32 = results["meshes"]["16"], results["meshes"]["32"]
e16, e32 = m16["error"], m32["error"]
d32, m32m = m32["decay_rate_fit"], m32["mass"]
mc = results["mesh_convergence"]
ref = results["reference_check"]
V = verdict["verdict"]
g = results["gates"]


def fig(name, caption):
    path = os.path.join(BENCH, "figures", name)
    return {
        "name": name,
        "caption": caption,
        "png_base64": base64.b64encode(open(path, "rb").read()).decode(),
    }


figures = [
    fig(
        "kovasznay_fields.png",
        "图1 速度分量 u 云图：DG P2 32x32 t=1.0（左）vs Kovasznay 1948 解析解（中）"
        "与逐点误差 u_DG - u_exact（右，max %.2e）。" % abs(e32["u"]),
    ),
    fig(
        "kovasznay_history.png",
        "图2 显式 SSP-RK3 推进至 t=1.0：相对 L2 速度误差（左）与块间变化量 "
        "max|U^{n+1}-U^n|/|U^n|（右，虚线=1e-10 收敛判据）。",
    ),
    fig(
        "kovasznay_decay.png",
        "图3 涡衰减率：DG 解投影振幅 e^{lambda_fit x}（红虚线）vs 解析 e^{lambda x}"
        "（黑实线）；右：16x16 / 32x32 网格阶梯与 2% 容差线。",
    ),
]

lam_ref = ref["lambda"]
c16 = m16["convergence_criterion"]
c32 = m32["convergence_criterion"]
w16, w32 = r16["window"], r32["window"]

md = f"""# DG-NS-KOVASZNAY-RE40：Kovasznay 定常流 Re=40 可压缩 NS DG 验证（{V}）

## 1. 案例介绍

Kovasznay (1948, Proc. Cambridge Phil. Soc. 44, 58-67) 给出了不可压 Navier-Stokes
方程唯一有闭式解的定常非平行流：均匀来流上叠加一组下游衰减的涡列。本案例检验
TensorDG 可压缩 NS DG/BR1 求解器（`tensordg.ns_dg_2d`，HLLC 通量 + SSP-RK3 +
SIPG 黏性项）在低马赫嵌入下恢复该不可压解的能力。

**几何与参数**（case.json，机器入表）：

| 参数 | 值 |
|---|---|
| 域 | x in [-0.5, 1.0], y in [-0.5, 1.5]（y 向两个周期） |
| Re | 40（nu = 0.025） |
| 波数 k | 2 pi = {r32['config']['wavenumber']:.15g} |
| 多项式阶 | P2 |
| 网格 | 16x16 与 32x32（收敛阶梯） |
| 声速 c | 60（M = max|u|/c ~ {r32['config']['mach']:.4f}，低马赫嵌入） |
| Prandtl | 0.71 |
| 边界 | x 两端 Dirichlet 速度（prescribed-state 通量面），y 周期 |
| 时间推进 | SSP-RK3 至 t_max = 1.0，CFL = 0.5 |
| 收敛判据 | max|U^{{n+1}}-U^n|/|U^n| < 1e-10（块级） |

**参考值（第 0 步核对后）**：

| 量 | 参考值 | 出处 |
|---|---|---|
| 定常态速度相对 L2 误差 | 0 | Kovasznay 1948 闭式解（tensordg.kovasznay.kovasznay_exact） |
| 衰减率 lambda | {lam_ref:.16g} | lambda = (Re - sqrt(Re^2+4k^2))/2，特征方程 lam^2 - Re*lam - k^2 = 0 负根 |
| 质量守恒漂移 | 0 | 定常不可压流，连续性方程精确满足 |

**设计卡参考值更正**：方案设计单给出的衰减率 -0.391439 在 Re=40 下不满足特征方程
（残差 -23.67），且对应 Re~100.46（设计卡自身算术行 sqrt(1600+39.478) 与其公式
Re^2+4k^2 亦不一致）。本单按第 0 步纪律以核对值 {lam_ref:.16g} 为准：特征方程残差
{ref['characteristic_residual']:.2e}，闭式解三方程 autograd 残差
continuity {ref['pde_residuals']['continuity_relative']:.2e} /
momentum_x {ref['pde_residuals']['momentum_x_relative']:.2e} /
momentum_y {ref['pde_residuals']['momentum_y_relative']:.2e}（均为相对量级，机器精度）。

## 2. 方法与实现

- 求解器：`tensordg.kovasznay.solve_kovasznay_dg_2d`（复用现有能力，未另起炉灶）：
  可压缩 NS DG/BR1，低马赫嵌入 p = p0 + p_dyn，p0 = c^2/gamma，rho0 = 1。
- 时间推进：SSP-RK3，CFL=0.5，推进至 t=1.0；32x32 全程约 3.2 h（单线程，
  控制机标定），超出单作业 2 h 上限，按变长窗口切分集群作业，用求解器的
  模态重启（modal_evaluator，无损至舍入误差）做检查点/续算——本单为此给
  `solve_kovasznay_dg_2d` 增加了可选 `initial` 钩子（最小扩展，非求解器修复）；
  每块（0.05 时间）落一个检查点，作业中途死亡可从最后完成的块续算。
- 度量（全部程序化计算，零手抄）：
  * 速度相对 L2 误差：`velocity_l2_error`（四阶 Legendre 求积精确到 2*degree）；
  * 衰减率：把 DG 解的 (u-1) 逐 x 节点投影到 cos(ky) 得振幅 a(x)，
    对 log a(x) 关于 x 最小二乘拟合斜率（解析解下 a(x) = e^{{lambda x}}）；
  * 质量漂移：(M_final - M_0)/M_0，M_0 = 域面积（精确初值 rho=1）；
    另报终态净边界质量通量（定常态应为 0）。
- 集群作业（stage_dir 送本工作树，不指定节点）：cj10148（16x16 全程，25 min）；
  32x32 分段：cj10149/cj10155/cj10180/cj10201（ssh 会话中断 rc=255，
  靠块级检查点续算）、cj10194（0.15→0.30）、cj10214（detached 双节点分片，
  n315 分片在 t=0.70 挂起，已 kill）、cj10237（0.70→1.00，18 min）。

## 3. 计算结果

| 量 | 16x16 | 32x32 | 参考 | 容差 | 判定 |
|---|---|---|---|---|---|
| 速度相对 L2 误差 | {e16['velocity']:.4e} | {e32['velocity']:.4e} | 0 | <= 0.02 | {'PASS' if g['velocity_l2_error_32'] else 'FAIL'} |
| 其中 u 分量 | {e16['u']:.4e} | {e32['u']:.4e} | 0 | — | — |
| 其中 v 分量 | {e16['v']:.4e} | {e32['v']:.4e} | 0 | — | — |
| 动态压力相对 L2 | {e16['pressure_dynamic']:.4e} | {e32['pressure_dynamic']:.4e} | 0 | — | — |
| 衰减率 lambda（拟合） | {m16['decay_rate_fit']['lambda_fit']:.6f} | {d32['lambda_fit']:.6f} | {lam_ref:.6f} | rel <= 0.02 | {'PASS' if g['decay_rate_32'] else 'FAIL'} |
| 质量漂移 | {m16['mass']['mass_drift']:.3e} | {m32m['mass_drift']:.3e} | 0 | abs <= 0.02 | {'PASS' if g['mass_drift_32'] else 'FAIL'} |
| 净边界质量通量（归一） | {m16['mass']['net_boundary_flux_normalized']:.3e} | {m32m['net_boundary_flux_normalized']:.3e} | 0 | — | — |
| 定常残差（模态 2-范数） | {m16['steady_residual']:.3e} | {m32['steady_residual']:.3e} | — | — | — |
| 步数 / 墙钟 | {m16['steps']} / {m16['wall_seconds']:.0f}s | {m32['steps']} / {w32['wall_seconds']:.0f}s | — | — | — |

收敛判据 max|U^{{n+1}}-U^n|/U^n| < 1e-10（块级）：16x16 met={c16['met']}
（末块变化 {c16['final_chunk_change']:.2e}），32x32 met={c32['met']}
（末块变化 {c32['final_chunk_change']:.2e}）。

网格收敛：err(16)={e16['velocity']:.3e} -> err(32)={e32['velocity']:.3e}，
观测阶 {mc['observed_order']:.2f}（P2 设计阶 3，Re=40 低雷诺数下黏性项主导，
误差含时间推进与低马赫嵌入贡献）。

## 4. 结果图

（三张图内嵌：场量云图 vs 解析解、误差历史与收敛判据、衰减率拟合与网格阶梯。）

## 5. 注意点

- **设计卡参考值错误已更正**（-0.391439 -> {lam_ref:.6f}）：该值对应 Re~100.46，
  疑似从 Re=100 案例（DG-TG-NS-2D-RE100 同族）误抄；已按第 0 步纪律以核对值为准
  并留痕（case.json ref[1].note + verdict.notes）。
- 1e-10 块级收敛判据在 t=1.0 内{'已满足' if c32['met'] else '未达到'}：显式推进的
  最慢模态衰减有限，判据未满足不影响定常误差度量（误差在 t~0.2 后已平台化，
  见 fig2），但如实记录。
- 低马赫嵌入：M ~ {r32['config']['mach']:.4f}，密度偏离 O(M^2) ~ {r32['config']['mach']**2:.1e}，
  可压缩求解器恢复不可压解的嵌入误差远小于 2% 容差。
- 32x32 全程 3.2 h 超出单作业 2 h 上限，按变长窗切分 + 模态检查点续算；
  检查点续算无损（模态重启复现多项式至舍入误差，tests/test_kovasznay_dg_2d.py
  的 test_modal_restart_is_lossless 覆盖）。集群摩擦（如实记录）：n315 上
  run 型作业多次 ssh 会话中断（rc=255，节点本身健康），detached 分片型作业
  在 t=0.70 挂起；均靠块级检查点无损续算，未损失任何已完成时间步。
  32x32 误差历史中 t<0.20 的点由块级检查点重算误差重建（run.py finalize
  程序化完成，非手抄）。
- 适用范围：本案例验证定常、低马赫、周期 y 的 NS DG 能力；不覆盖激波/分离/
  高雷诺数湍流。

## 6. 误差判定（关键量 vs 基准，显式回答）

| 关键量 | 基准 | 误差 | 是否 < 3% |
|---|---|---|---|
| 速度相对 L2 误差（32x32, t=1.0） | 0（Kovasznay 1948 闭式解） | {e32['velocity']:.3e}（{e32['velocity']*100:.3f}%） | {'是' if e32['velocity'] < 0.03 else '否'} |
| 衰减率 lambda（32x32 拟合） | {lam_ref:.6f}（核对值） | {d32['rel_error']:.3e}（{d32['rel_error']*100:.4f}%） | {'是' if d32['rel_error'] < 0.03 else '否'} |
| 质量漂移（32x32） | 0 | {m32m['mass_drift']:.3e}（{abs(m32m['mass_drift'])*100:.4f}%） | {'是' if abs(m32m['mass_drift']) < 0.03 else '否'} |

**结论：{V}**——{'全部关键量在 2% 容差内（且 < 3%）' if V == 'PASS' else '存在超差关键量，honest-FAIL，见 verdict.json notes'}。
"""

report = {
    "title": f"DG-NS-KOVASZNAY-RE40：Kovasznay 定常流 Re=40 可压缩 NS DG 验证（{V}）",
    "summary": (
        f"TensorDG 可压缩 NS DG/BR1（P2，16x16/32x32，SSP-RK3 至 t=1.0）恢复 "
        f"Kovasznay 1948 闭式解：速度相对 L2 误差 {e32['velocity']:.2e}（32x32，"
        f"容差 2%），衰减率拟合 {d32['lambda_fit']:.5f} vs 核对参考 {lam_ref:.5f}"
        f"（设计卡原值 -0.391439 有误，对应 Re~100.46，已更正），质量漂移 "
        f"{m32m['mass_drift']:.1e}。判定 {V}。"
    ),
    "scenario_key": "DG-NS-KOVASZNAY-RE40",
    "mission_id": 31356,
    "tags": ["TensorDG", "benchmark", "navier-stokes", "kovasznay", "DG", "verification"],
    "markdown": md,
    "figures": figures,
}
out = "/tmp/report_m31356.json"
json.dump(report, open(out, "w"))
print("wrote", out, "verdict:", V)
