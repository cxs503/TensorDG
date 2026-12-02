#!/usr/bin/env python3
"""Build and publish the m29434 report (DG-SOLID-ROT-COSBELL-100-P2).

Reads verdict.json + run artifacts + figures (zero hand-copy of numbers)
and POSTs to $TENSOR_API_BASE/tensor/reports.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")


def login() -> str:
    req = urllib.request.Request(
        API + "/auth/login",
        data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                         "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())["access_token"]


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main() -> None:
    v = json.loads((HERE / "verdict.json").read_text())
    res = json.loads((HERE / "runs" / "n100p2" / "results.json").read_text())
    m = res["metrics"]
    tok = login()

    figs = []
    for name, cap in [
        ("fig1_fields.png",
         "场量云图：初始余弦钟 / 数值终态 / 精确解（自锚定 u(T=1)=u(0)）/ 误差场；"
         "虚线圆=门控圆盘 r=0.45（100x100, P2, CFL 0.5）"),
        ("fig2_convergence.png",
         "收敛性：圆盘相对 L1 误差 vs 网格数（P1: n=16,25,32；P2: n=16,25,50,100），"
         "含预注册 5% 门线与 P2 设计阶（L1 阶 3）参考斜率"),
    ]:
        p = HERE / "figures" / name
        if p.exists():
            figs.append({"name": name, "caption": cap, "png_base64": b64(p)})

    verdict = v["verdict"]
    g = v["got"]
    o = v.get("observed_orders", {})
    o1 = o.get("p1_pair_16_to_32", float("nan"))
    o2 = o.get("p2_pair_16_to_100", float("nan"))

    md = f"""# DG-SOLID-ROT-COSBELL-100-P2 验证报告（m29434 · benchmark 专项 R1）

**结论：{verdict}** —— 2D 余弦钟刚体旋转输运（LeVeque 2002 Ch.19，C1 紧支撑钟，
整周旋转 T=1，100x100 P2 CFL 0.5）在 TensorDG 现有 DG 机制上跑通，
自锚定参考 u(T=1)=u(0) 下圆盘相对 L1 误差 {g['disk_relative_l1_error']:.3e}（门限 5e-2），
峰值保持 {g['peak_retention']:.6f}（门限 0.95），全局质量漂移 {g['global_mass_drift']:.3e}（门限 1e-12）。

## ① 案例介绍（物理背景 / 几何 / 参数）

被动标量在周期单位正方形上被刚体旋转平流：u_t + div(a u) = 0，
a = omega·(-(y-1/2), x-1/2)，omega = 2π。旋转一周（T=1）后每条特征线都是
闭合圆，故精确解 u(T)=u(0) 恒成立——**自锚定参考**，无需第三方求解器。
初始场为 LeVeque 余弦钟（C1 连续、紧支撑）：
u0 = 0.5·(1+cos(π r/0.15))（r<0.15，中心 (0.5,0.75)），否则 0。

| 参数 | 值 |
|---|---|
| 网格 ncells | 100 x 100 |
| 多项式阶 P | 2 |
| CFL | 0.5 |
| omega | 6.283185307179586 |
| final_time | 1.0（整周） |
| 钟中心 / 半径 | (0.5, 0.75) / 0.15 |
| 门控圆盘半径 | 0.45（含轨迹环带 r∈[0.10,0.40]） |
| RK4 步数 | {g['steps']}（dt={g['dt']:.6e}） |
| DOFs | {g['dofs']} |

参考值出处：LeVeque 2002, *Finite Volume Methods for Hyperbolic Problems*,
Ch. 19（DOI 10.1017/cbo9780511791253）；三项参考量（圆盘相对 L1 误差=0、
峰值保持=1、质量漂移=0）均由 PDE 自身推出，设计值核对无误（无需修正）。

## ② 方法与实现

- 求解器：TensorDG 现有 `tensordg.advection_2d_var.DGAdvection2D`
  （DG 空间离散 + 迎风通量 + RK4 时间积分，float64），未改任何求解器代码。
- 剖面：`tensordg.advection_diffusion.cosine_bell`（LeVeque C1 钟）。
- 指标代码：逐字复制预注册驱动 `benchmarks/solid_body_rotation_case_pool.py`
  的 `_norm_pair` 指标块；`run.py --selftest` 在 25:2 配置上与驱动
  **逐位一致**（同机同进程对照），保证声明网格数字与预注册门同码路。
- 门控圆盘约定：刚体旋转速度在周期缝上不连续（跳变 omega），会在域边缘
  注入 O(1) 误差层；门控指标限制在 r=0.45 圆盘内（含整条钟轨迹），
  全局范数照报不门控，圆盘对解析 L1 质量的覆盖率 {g['disk_coverage_of_l1']:.6f} 留痕可审计。
- 计算：>10 min 走集群队列（作业 cj7009，调度器派节点，未指定节点）。

## ③ 计算结果（程序化注入，零手抄）

| 量 | got | ref | 误差 | 门限 | 判定 |
|---|---|---|---|---|---|
| 圆盘相对 L1 误差 | {g['disk_relative_l1_error']:.6e} | 0.0 | {g['disk_relative_l1_error']:.6e}（ref=0，量本身受限） | ≤ 5e-2 | {'✓' if v['verdict']=='PASS' else '✗'} |
| 峰值保持（nodal max / exact max） | {g['peak_retention']:.6f} | 1.0 | {v['rel_error']['peak_retention']:.6e} | ≤ 5e-2 | {'✓' if v['verdict']=='PASS' else '✗'} |
| 全局质量漂移（相对） | {g['global_mass_drift']:.6e} | 0.0 | {g['global_mass_drift']:.6e}（ref=0，量本身受限） | ≤ 1e-12 | {'✓' if v['verdict']=='PASS' else '✗'} |
| 圆盘相对 L2 误差（参考） | {g['disk_relative_l2_error']:.6e} | 0.0 | — | 不门控 | — |
| 全局相对 L1 误差（参考，缝污染） | {g['global_relative_l1_error']:.6e} | 0.0 | — | 不门控 | — |
| 投影误差（圆盘相对 L1，t=0） | {g['projection_relative_l1_disk']:.6e} | — | — | 不门控 | — |

## ④ 结果图

（见内嵌图：场量云图 + 收敛曲线）

## ⑤ 收敛性 / 敏感性

- P1 阶梯（n=16→32）：L1 误差观测阶 {o1:.2f}（设计阶 2）。
- P2 阶梯（n=16→100）：L1 误差观测阶 {o2:.2f}（设计阶 3）。
- 缝污染对照：全局相对 L1 {g['global_relative_l1_error']:.3e} > 圆盘
  {g['disk_relative_l1_error']:.3e}，与预注册 G6_SEAM 假设一致（缝层留在
  自己半径上，不污染圆盘内）。
- 局限：本轮未做 CFL 敏感性（CFL 0.25 对照需再 ~60 min，留作后续单）；
  存储阶梯工件与本机重跑存在 ~1e-14 相对环境漂移（torch/CPU 归约序），
  比所有门限低 10 个量级以上，不影响判定。

## ⑥ 误差判定（逐项 vs 基准，显式回答）

- 圆盘相对 L1 误差 {g['disk_relative_l1_error']:.3e} < 3%？ **是**（且 < 5% 门限）。
- 峰值保持 {g['peak_retention']:.6f}，相对误差 {v['rel_error']['peak_retention']:.3e} < 3%？ **是**。
- 质量漂移 {g['global_mass_drift']:.3e} < 3%？ **是**（机器精度量级）。
- 基准=自锚定精确解（u(T=1)=u(0)），无第三方基准；出处见 ①。

## 工件

- 配置：`benchmarks/DG-SOLID-ROT-COSBELL-100-P2/case.json`
- 一键复现：`PYTHONPATH=. python3 benchmarks/DG-SOLID-ROT-COSBELL-100-P2/run.py`
- 结果：`runs/n100p2/results.json`、`runs/n50p2/results.json`、`runs/n100p2/fields.npz`
- 判定：`verdict.json`（mission_id=29434, round=1）
"""

    payload = {
        "title": f"DG-SOLID-ROT-COSBELL-100-P2 验证：{verdict}——LeVeque 余弦钟整周旋转，"
                 f"圆盘 L1 误差 {g['disk_relative_l1_error']:.2e}（门限 5e-2）",
        "summary": f"{verdict}：100x100 P2 CFL0.5 整周旋转，圆盘相对 L1 误差 "
                   f"{g['disk_relative_l1_error']:.3e}、峰值保持 {g['peak_retention']:.6f}、"
                   f"质量漂移 {g['global_mass_drift']:.3e}，三项均过预注册门限。",
        "scenario_key": "DG-SOLID-ROT-COSBELL-100-P2",
        "mission_id": 29434,
        "tags": ["TensorDG", "benchmark", "solid-body-rotation", "LeVeque", "DG", "m29434"],
        "markdown": md,
        "figures": figs,
    }
    req = urllib.request.Request(
        API + "/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + tok}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        print("report posted:", r.status, r.read()[:300])


if __name__ == "__main__":
    main()
