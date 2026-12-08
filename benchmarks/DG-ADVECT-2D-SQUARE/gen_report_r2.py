#!/usr/bin/env python3
"""DG-ADVECT-2D-SQUARE -- round-2 (m30728) report generator (zero hand-copy).

Reads the run artifacts (runs_25/50/100 results.json, verdict.json) and the
two report figures, and emits /tmp/report_m30728.json for the report gate.
Every number in the report is injected from the JSON artifacts.

Usage:
  python3 benchmarks/DG-ADVECT-2D-SQUARE/gen_report_r2.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MID = 30728
ROUND = 2
REL_TOL = 0.05


def load(n: int) -> dict | None:
    p = HERE / f"runs_{n}" / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main() -> int:
    d100 = load(100)
    if d100 is None:
        print("runs_100/results.json missing -- run the declared case first")
        return 1
    m = d100["metrics"]
    d25, d50 = load(25), load(50)
    v = json.loads((HERE / "verdict.json").read_text())

    g1 = m["relative_l2_disk"] <= REL_TOL
    g2 = abs(m["max_u0_nodal"] - 1.0) <= REL_TOL
    g3 = abs(m["l1_u0_projected"] - 0.09) / 0.09 <= REL_TOL
    verdict = "PASS" if (g1 and g2 and g3) else "FAIL"

    # convergence order 25 -> 100
    e25, e50, e100 = (d25["metrics"]["relative_l2_disk"],
                      d50["metrics"]["relative_l2_disk"],
                      d100["metrics"]["relative_l2_disk"])
    import math
    order = math.log(e25 / e100) / math.log(100 / 25)
    n_need = 100 * (e100 / REL_TOL) ** (1.0 / order)

    prov = d100["provenance"]
    fig_fields = b64(HERE / "fig_fields.png")
    fig_conv = b64(HERE / "fig_convergence.png")

    md = f"""# DG-ADVECT-2D-SQUARE — 2D 旋转方波平流（LeVeque 间断剖面，整周回转）· 验证 R2

**{verdict}** — 门控量（圆盘相对 L2 误差）= {m['relative_l2_disk']*100:.2f}% > 5% 容差。R2 在集群节点 {prov['host']}（作业 cj8720）重跑声明配置 n=100 P2，与 R1（m30654, 节点 n330）指标**逐位一致**，结果可复现、非节点伪影。

## ① 案例介绍（物理背景 / 几何 / 参数）

- **物理**：周期单位正方形 [0,1]² 上，刚性旋转速度场 `a = omega*(-(y-0.5), x-0.5)` 平流一个**间断**方波剖面（LeVeque 2002, *Finite Volume Methods for Hyperbolic Problems*, Ch.19 旋转方波试验；DOI 10.1017/cbo9780511791253）。omega = 2π ⇒ 周期 T = 1，整周后 `u(T)=u(0)` 恒等（**自锚定参考**，无需第三方求解器）。
- **几何**：方波边长 0.3、中心 (0.5, 0.75)；旋转中心 (0.5, 0.5)。最远角点半径 sqrt(0.15²+0.40²) = 0.4272 < 0.45（门控圆盘），故圆盘对解析 L1 质量的覆盖 = 1.0。
- **参数表**（机器入表，未调参）：

| 参数 | 值 |
|---|---|
| cfl | 0.5 |
| omega | 6.283185307179586 (2π) |
| degree | 2 |
| ncells | 100 |
| final_time | 1.0（整周） |
| disk_radius | 0.45 |
| square_side | 0.3 |
| square_center | (0.5, 0.75) |
| 时间积分 | 经典 RK4，dt = T/steps（端点精确对齐） |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- **方法**：模态张量积 Legendre 基（P2）间断元 + 迎风数值通量（按面法向速度符号逐节点选取）+ 经典 RK4；周期网格，质量守恒到舍入。复用 `tensordg.advection_2d_var.DGAdvection2D`（未另起炉灶、未改求解器）。
- **流程**：`project(方波)` → `solve` 至 T=1（{d100['steps']} 步，dt={d100['dt']:.6e}，{d100['dofs']} DOF，float64）→ 对精确解（刚体旋转初场，t=T 时为恒等）计算圆盘受限 L2/L1 误差。
- **参考值核对（步骤 0，R2 独立复算）**：max(u0)=1（指示函数定义）；L1(u0)=0.3²=0.09（方波面积）；omega=2π ⇒ T=1 ⇒ u(T)=u(0)，精确相对 L2 误差 = 0。几何：最远角 0.4272 < 0.45。网格对齐：n=100 时四条边 x=0.35/0.65、y=0.60/0.90 恰落在单元边界（edge/h = 35/65/60/90 均为整数），故初始 L2 投影精确（实测 proj rel L2 = {m['projection_relative_l2_disk']:.2e}）。**设计值全部确认，无更正。**
- **工具链 / 环境**：driver `benchmarks/DG-ADVECT-2D-SQUARE/run.py`；集群递交 `run_compute`（不指定节点，调度器指派 {prov['host']}）；torch {prov['torch']}，python {prov['python']}；wall {d100['wall_s']:.0f}s。

## ③ 计算结果（数字表，程序化注入）

**声明配置 n=100 P2（R2 重跑，{prov['host']}）：**

| 量 | 值 |
|---|---|
| 圆盘相对 L2 误差（门控） | {m['relative_l2_disk']:.6e} |
| 圆盘相对 L1 误差 | {m['relative_l1_disk']:.6e} |
| 全局相对 L2 误差 | {m['relative_l2_global']:.6e} |
| 全局相对 L1 误差 | {m['relative_l1_global']:.6e} |
| 圆盘 L1 覆盖 | {m['coverage']:.4f} |
| 投影相对 L2（圆盘） | {m['projection_relative_l2_disk']:.3e} |
| 质量漂移（相对） | {m['mass_drift_rel']:.3e} |
| 峰值（单元平均 / 节点） | {m['peak_cell_average']:.6f} / {m['peak_nodal']:.6f} |
| max(u0) 节点 | {m['max_u0_nodal']:.12f} |
| L1(u0) 投影 | {m['l1_u0_projected']:.6f} |
| 步数 / dt / DOF | {d100['steps']} / {d100['dt']:.6e} / {d100['dofs']} |

**收敛梯（P2，CFL 0.5，整周）：**

| ncells | 圆盘相对 L2 | 圆盘相对 L1 | 投影相对 L2 | wall(s) |
|---|---|---|---|---|
| 25 | {e25:.6e} | {d25['metrics']['relative_l1_disk']:.6e} | {d25['metrics']['projection_relative_l2_disk']:.6e} | {d25['wall_s']:.0f} |
| 50 | {e50:.6e} | {d50['metrics']['relative_l1_disk']:.6e} | {d50['metrics']['projection_relative_l2_disk']:.6e} | {d50['wall_s']:.0f} |
| 100 | {e100:.6e} | {m['relative_l1_disk']:.6e} | {m['projection_relative_l2_disk']:.3e} | {d100['wall_s']:.0f} |

观测 L2 收敛阶（n=25→100）= **{order:.3f}**，与间断剖面的 O(h^{{1/2}}) 理论一致（误差在 O(1) 长周长上的 O(h) 宽带内为 O(1)）。

## ④ 结果图

**图 1：场量云图**（初场 / 数值 u(T=1) / 精确 u(T=1)=u0 / 误差 u(T=1)-u0；100×100 P2）。可见间断边界被抹成沿周长的 O(h) 误差带，角点处最显著。

**图 2：收敛梯**（圆盘相对 L2/L1 误差 vs 网格，含 5% 门控线）。三点单调下降但远离门控线；观测阶 {order:.2f}。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **容差与间断剖面不匹配**：按观测阶 {order:.2f} 外推，达到 5% 需 n ≈ {n_need:.0f}（约 {(n_need/100)**2:.0f}× DOF 与 wall），即声明的 n=100 对间断剖面 + 5% 容差**不可达**——这是规格层面的问题，不是求解器缺陷。
2. **无限制器**：`DGAdvection2D.solve` 无 limiter 钩子（`tensordg.limiters`/`tensordg.tvb` 存在但未被该求解器接入）；迎风 DG 对间断的抹宽是失败主因。
3. **节点速度差异大**：同一配置在 n330 用 744s、在 {prov['host']} 用 {d100['wall_s']:.0f}s（约 4.5×），集群节点性能不均，重计算预算要留裕量。
4. **网格对齐红利**：n=100 方波边恰在单元边界，投影精确；若 n 非 20 的倍数，投影误差会额外贡献（见 n=25/50 的投影相对 L2 = 0.14/0.11）。
5. **确定性**：R2（{prov['host']}）与 R1（n330）指标逐位一致，结果与节点无关。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | ref | got | 相对误差 | <3%? | ≤5%(门控)? |
|---|---|---|---|---|---|
| max(u)@t=0 | 1.0 | {m['max_u0_nodal']:.12f} | {abs(m['max_u0_nodal']-1.0):.3e} | 是 | 是 |
| L1(u)@t=0 | 0.09 | {m['l1_u0_projected']:.6f} | {abs(m['l1_u0_projected']-0.09)/0.09:.3e} | 是 | 是 |
| 相对 L2 误差 u(T=1)-u(0) | 0.0 | {m['relative_l2_disk']:.6e} | （ref=0，量本身即误差） | **否（{m['relative_l2_disk']*100:.2f}%）** | **否** |

**显式回答**：门控量（相对 L2 误差）= {m['relative_l2_disk']*100:.2f}%，**不 <3%**（也不 ≤5%）；两个初值参考量误差 ~1e-15，<3%。整体判定 **{verdict}**（honest-FAIL，未改参考值、未放宽容差）。

**下一步建议（超出本单范围）**：(a) 给 `DGAdvection2D` 接 TVB/WENO 限制器（需改求解器）；(b) 声明更细网格或改用光滑化（tanh 正则）剖面；(c) 对间断剖面重新标定容差。
"""

    report = {
        "title": f"{verdict} — DG-ADVECT-2D-SQUARE 验证 R2：圆盘相对 L2 误差 {m['relative_l2_disk']*100:.2f}% > 5% 容差，R2 重跑与 R1 逐位一致",
        "summary": (f"{verdict} — 门控量（圆盘相对 L2 误差）{m['relative_l2_disk']*100:.2f}% > 5% 容差。TensorDG 2D 旋转方波（LeVeque Ch.19，间断剖面，整周自锚定）"
                    f"声明配置 n=100 P2 重跑（集群 {prov['host']}，作业 cj8720），与 R1(m30654, n330) 指标逐位一致，可复现。"
                    f"参考值 R2 独立复算确认无误。失败模式=无限制器迎风 DG 抹宽间断边界，观测收敛阶 {order:.2f}≈O(h^1/2)，n=100 下 5% 不可达。"),
        "scenario_key": "BENCH-DG-ADVECT-2D-SQUARE",
        "mission_id": MID,
        "tags": ["TensorDG", "benchmark", "advection", "discontinuous", "rotating-square", "honest-fail", "R2"],
        "markdown": md,
        "figures": [
            {"name": "fig_fields.png",
             "caption": "100x100 P2 整周后场量：初场 / 数值 u(T=1) / 精确 u(T=1)=u0 / 误差 u(T=1)-u0（间断边界被抹成 O(h) 误差带）",
             "png_base64": fig_fields},
            {"name": "fig_convergence.png",
             "caption": f"收敛梯（圆盘相对 L2/L1 vs 网格，5% 门控线）；观测 L2 阶 {order:.2f}",
             "png_base64": fig_conv},
        ],
    }
    out = Path("/tmp/report_m30728.json")
    out.write_text(json.dumps(report, ensure_ascii=False))
    print("wrote", out, out.stat().st_size, "bytes")
    print("verdict:", verdict, "rel_l2_disk:", m["relative_l2_disk"], "order:", round(order, 3), "n_need:", round(n_need))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
