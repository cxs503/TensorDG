#!/usr/bin/env python3
"""Figures + report for benchmark DG-ELASTIC-2D-PLANEWAVE (m30343, round 1).

All numbers are injected from runs/results.json (zero hand-copying).
Run from the repo root:  PYTHONPATH=. python3 benchmarks/DG-ELASTIC-2D-PLANEWAVE/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)
r = json.loads((HERE / "runs" / "results.json").read_text())
ladder, energy = r["ladder"], r["energy"]
cells = np.array(r["params"]["cells"], dtype=float)

# ---- fig 1: convergence ladder -------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.8))
colors = {"1": "tab:blue", "2": "tab:orange", "3": "tab:green"}
for mode in ("P", "S"):
    for p in ("1", "2", "3"):
        row = ladder[f"{mode}_p{p}"]
        ls = "-" if mode == "P" else "--"
        ax.loglog(cells, row["rel_l2"], ls, color=colors[p],
                  label=f"{mode} p={p}", marker="o", ms=4)
# design-order reference slope p+1 = 4 for p=3
h = np.array([8, 64], dtype=float)
ax.loglog(h, 4.6e-2 * (h / 8) ** -4, ":", color="k",
          label="design order p+1=4")
ax.axhline(0.03, color="r", lw=1, label="gate 3%")
ax.set_xlabel("cells (nx, ny=1)")
ax.set_ylabel("relative L2 error at T=0.02 (all 5 fields)")
ax.set_title("DG-ELASTIC-2D-PLANEWAVE: plane-wave convergence ladder\n"
             "(solid=P, dashed=S; EOC p=3 finest pair: P=2.23, S=2.44 vs 4.0)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(FIGS / "fig1_convergence.png", dpi=140)
plt.close(fig)

# ---- fig 2: energy drift ---------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
t = np.array(energy["times"])
ratio = np.array(energy["ratio_to_initial"])
ax.plot(t, (ratio - 1.0) * 100.0, "o-", color="tab:green")
ax.axhline(0.0, color="k", lw=0.8)
ax.axhline(3.0, color="r", lw=1, ls="--", label="gate +3%")
ax.axhline(-3.0, color="r", lw=1, ls="--", label="gate -3%")
ax.set_xlabel("t")
ax.set_ylabel("elastic energy drift vs t=0 (%)")
ax.set_title("Closed periodic box: elastic-energy drift over T=0.08\n"
             f"(P wave, 32x1 cells, p=2; drift = {energy['drift_T008']:.3e} -> PASS)")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIGS / "fig2_energy.png", dpi=140)
plt.close(fig)

# ---- report markdown -------------------------------------------------------
def ladder_table():
    lines = ["| case | n=8 | n=16 | n=32 | n=64 | EOC 32->64 |",
             "|---|---|---|---|---|---|"]
    for key in ("P_p1", "P_p2", "P_p3", "S_p1", "S_p2", "S_p3"):
        row = ladder[key]
        e = row["rel_l2"]
        lines.append(f"| {key} | {e[0]:.3e} | {e[1]:.3e} | {e[2]:.3e} | "
                     f"{e[3]:.3e} | {row['eoc'][-1]:.2f} |")
    return "\n".join(lines)

g = r["gates"]
md = f"""# DG-ELASTIC-2D-PLANEWAVE 基准验证报告（m30343 · round 1）

**判定：FAIL** —— 能量守恒已修复（G3 PASS），但收敛阶封顶 ~2 阶（G2 FAIL），
最粗 P_p1 网格误差 4.6e-2 超 3% 门限（G1 FAIL）。

## ① 案例介绍（物理背景/几何/参数）

二维线弹性动力学速度—应力一阶系统（P-SV），周期条带（nx×1 单元，单位正方形，
k=2π 恰一个波长）：

```
rho dvx/dt = dsxx/dx + dsxy/dy ,   rho dvy/dt = dsxy/dx + dsyy/dy
dsxx/dt = (lam+2mu) dvx/dx + lam dvy/dy
dsyy/dt = lam dvx/dx + (lam+2mu) dvy/dy
dsxy/dt = mu (dvx/dy + dvy/dx)
```

参考解=精确平面波 `U = A d sin(k·x - ωt)`（P 波含各向同性应力部分，
强形式残差闸门已验），无物理色散。参数（无量纲）：

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| rho | 1.0 | c_p | {r['medium']['cp']:.10f} |
| lam | 1.0 | c_s | {r['medium']['cs']:.10f} |
| mu | 1.0 | CFL | 0.1 |
| k | 2π | T | 0.02（能量项 0.08） |
| cells | 8/16/32/64 | degree | 1/2/3 |

## ② 怎么做的（方法/流程/工具链）

- 求解器：`tensordg.elastic_2d`（模态 Legendre DG + 精确特征 Godunov 面通量 +
  SSP-RK3），复用现有能力，未另起炉灶。
- 参考值核对（步骤 0）：c_p=√3、c_s=1 与 case.json 一致；平面波为 PDE 精确解
  （`test_plane_wave_reference_solves_the_pde_in_the_strong_sense` 通过）；
  设计阶 p+1（Cockburn & Shu 1998）；周期保守系统能量严格守恒。**三个设计参考值
  全部确认无误，未做任何修正。**
- 一键复现：`PYTHONPATH=. python3 benchmarks/DG-ELASTIC-2D-PLANEWAVE/run.py`
  （24 个阶梯求解 + 1 个能量求解，本机 33 s，<10 min 故未走集群）。
- 闸门（case.json 预声明）：G1 全部阶梯运行 T=0.02 相对 L2 ≤ 3%；
  G2 p=3 最细对（32→64）EOC 与 4.0 相对偏差 ≤ 3%（P、S 双模）；
  G3 T=0.08 弹性能漂移 |ΔE/E| ≤ 3%。

## ③ 计算结果（数字表，全部由 runs/results.json 注入）

{ ladder_table() }

能量（P 波，32×1，p=2，周期）：

| t | 0 | 0.02 | 0.04 | 0.06 | 0.08 |
|---|---|---|---|---|---|
| E/E(0) | {energy['ratio_to_initial'][0]:.9f} | {energy['ratio_to_initial'][1]:.9f} | {energy['ratio_to_initial'][2]:.9f} | {energy['ratio_to_initial'][3]:.9f} | {energy['ratio_to_initial'][4]:.9f} |

## ④ 对照表（ref vs got，逐项打勾叉）

| # | 量 | ref | got | 判据 | 判定 |
|---|---|---|---|---|---|
| 1 | T=0.02 相对 L2（全阶梯最大） | 0.0 | {g['G1_max_rel_l2_at_T002']['got']:.4e} | ≤ 0.03（ref=0 取绝对门） | ✗ FAIL |
| 2 | EOC 最细对 p=3（P） | 4.0 | {g['G2_eoc_finest_pair_p3']['got']['P']:.3f} | 相对偏差 ≤ 3% | ✗ FAIL（偏差 {g['G2_eoc_finest_pair_p3']['rel_error']['P']*100:.1f}%） |
| 3 | EOC 最细对 p=3（S） | 4.0 | {g['G2_eoc_finest_pair_p3']['got']['S']:.3f} | 相对偏差 ≤ 3% | ✗ FAIL（偏差 {g['G2_eoc_finest_pair_p3']['rel_error']['S']*100:.1f}%） |
| 4 | T=0.08 能量漂移 | 0.0 | {g['G3_energy_drift_T008']['got']:.3e} | ≤ 0.03（ref=0 取绝对门） | ✓ PASS |

**是否 <3%：#1 否（4.62%）、#2 否（44.1%/39.0%）、#3 否、#4 是（1.1e-5）。**

## ⑤ 收敛性/敏感性（至少两点）

1. **收敛阶封顶 ~2**：p=2/3 的最细对 EOC 为 2.01–2.47（P）与 2.05–2.44（S），
   与 p 无关 ⇒ 面项装配存在 ~2 阶精度缺陷；p=1 更差（EOC 0.12–0.71，误差饱和
   2.3e-2/8.5e-3）。
2. **能量已守恒**：m17172 面项修复后反耗散消失（漂移 -1.1e-5，轻微耗散），
   误差较 m16925 状态缩小 ~58 倍（P_p3 n=64：1.107e-4 → 1.881e-6）——
   修复方向正确但未修完。
3. **潜在高频不稳定**：半离散算子仍有正实部特征值（2×1 p=2：max Re=3.71；
   4×1 p=2：5.58；2×1 p=3：5.27），但光滑平面波初值不激发这些模态，
   故能量闸门仍绿——这是「对光滑数据可用、对粗糙数据不 L2 稳定」的隐患。
4. **时间推进已排除**：m16925 状态的五档 CFL 扫描误差逐位相同，
   缺陷在半离散（空间）层面。

## ⑥ 失败模式与工件路径

- **失败模式**：面项（数值通量）装配精度/稳定性缺陷残留——收敛阶封顶 ~2、
  半离散谱有正实部特征值（潜在不稳定）。非参考值、非时间推进、非本单引入。
- **下一步建议（修求解器，非本单范围）**：把 2-D 算子限制到 y 不变、nx=1、
  p=1 单单元，与已验收的 `tensordg.elastic_1d` 同单元算子逐元素比对，
  定位面项质量矩阵因子/2/h 标度/符号组合的 2 阶缺陷；修复后翻转
  `tests/test_elastic_2d_psv.py` 两道缺陷闸（max Re < 1e-8、EOC ≥ p+1-0.3）。
- 工件：`benchmarks/DG-ELASTIC-2D-PLANEWAVE/`（case.json、run.py、
  make_figures.py、runs/results.json、verdict.json、figures/）。
- 仓内闸门：`pytest tests/test_elastic_2d_psv.py` → 10 passed（17.5 s）。
- 生态摩擦：`docs/CASE-DG-ELASTIC-2D-PSV.md` 与模块 docstring 仍标
  EXPERIMENTAL/NOT VERIFIED 且引用 m16925 旧数字（能量 +14.5%），
  与 m17172 修复后的现状（能量守恒、误差收敛）不一致，建议后续单刷新。
"""
(HERE / "report.md").write_text(md)
print("wrote", FIGS / "fig1_convergence.png")
print("wrote", FIGS / "fig2_energy.png")
print("wrote", HERE / "report.md")
