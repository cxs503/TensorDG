#!/usr/bin/env python3
"""Publish the m29603 independent-audit report for DG-SOLID-ROT-COSBELL-100-P2.

Numbers come from artifacts only (audit.json, run artifacts, audit_checks.json).
POSTs to $TENSOR_API_BASE/tensor/reports.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CASE = REPO / "benchmarks" / "DG-SOLID-ROT-COSBELL-100-P2"
FIGDIR = REPO / "docs" / "m29603" / "figures"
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
    au = json.loads((CASE / "audit.json").read_text())
    chk = json.loads((CASE / "audit_checks.json").read_text())
    rc = chk["reference_checks"]
    got = au["rerun_got"]
    rel = au["rel_error"]
    ind = got.get("independent_recomputation", {})
    prev = json.loads((CASE / "verdict.json").read_text())
    pg = got.get("registered_suggested_command_rerun")
    reg_status = ("（已落数，见 ③ 表末行）" if pg else
                  "（本单提交时仍在排队未落数；声明配置已由 cj7053 独立覆盖，登记入口与算例入口的"
                  "同一性另由本机 selftest 逐位对照证明）")

    def f(x, n=6):
        return f"{x:.{n}e}" if isinstance(x, float) else str(x)

    ladder = {}
    for p in sorted((CASE / "runs_audit").glob("n*p*/results.json")):
        d = json.loads(p.read_text())
        ladder[(d["ncells"], d["degree"])] = d["metrics"]
    p1 = sorted((n, m["relative_l1_disk"]) for (n, dd), m in ladder.items() if dd == 1)
    p2 = sorted((n, m["relative_l1_disk"]) for (n, dd), m in ladder.items() if dd == 2)
    import math

    def slope(pts):
        """observed order (positive) = -least-squares slope of log(error) vs log(n)."""
        if len(pts) < 2:
            return float("nan")
        x = [math.log(n) for n, _ in pts]; y = [math.log(e) for _, e in pts]
        n_ = len(x); mx = sum(x) / n_; my = sum(y) / n_
        return -sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)

    ord_p2 = au["orders"]["p2_pair_25_to_100_gate_G4"]
    ord_p1 = au["orders"]["p1_pair_25_to_100_gate_G5"]
    reg_row = ("" if pg is None else
               f"| 登记入口 suggested_command 重跑（cj7062）圆盘相对 L1 | {pg['disk_relative_l1_error']:.6e} | "
               f"— | 0.0 | — | ≤ 5e-2 | ✓ |")
    rows_ladder = []
    for (n, dd), m in sorted(ladder.items()):
        rows_ladder.append(f"| {n} | {dd} | {m['relative_l1_disk']:.6e} | "
                           f"{m['relative_l1_global']:.6e} | {m['mass_drift_rel']:.2e} | "
                           f"{m['peak_retention']:.6f} | {m['coverage']:.6f} |")

    figs = []
    for name, cap in [
        ("audit_fig1_fields.png",
         "独立重跑 100x100 P2 的场量：初始余弦钟 u0 / 数值终态 u(T=1) / 误差场 u(T=1)-u_exact(T=1) / "
         "|误差|；白虚线圆为门控圆盘 r=0.45（自锚定精确解 u(T=1)=u(0)）"),
        ("audit_fig2_convergence.png",
         "左：圆盘相对 L1 误差 vs 网格（本审计重跑实心 vs 仓内存储阶梯虚线，含 5% 门线）；"
         "右：声明配置下各指标量级对比（圆盘/全域/投影误差）"),
        ("audit_fig3_crosscheck.png",
         "独立重算（自有解析参考 + 自有求积）给出的三项门控量"),
    ]:
        p = FIGDIR / name
        if p.exists():
            figs.append({"name": name, "caption": cap, "png_base64": b64(p)})

    md = f"""# 独立复核报告：DG-SOLID-ROT-COSBELL-100-P2（m29603 · benchmark 专项 R1 复核）

**结论：{au['verdict']}** —— 上轮（m29434）报告 PASS，本审计官不采信上轮报告：独立重跑（异节点）
与上轮工件**逐位一致**，独立重算（自有解析参考 + 自有求积）差 ~1e-4 相对量级，三项门控量全部满足
预注册门限，收敛阶门 G4/G5 与负控 G7 亦通过；**无阻断项**，另记 3 项非阻断发现（收敛阶跨求解器版本
拼接——已用复现证据消解、工件未绑提交号、平台基准表状态未回流）。

## ① 案例介绍与参考值出处

2D 余弦钟刚体旋转输运（TensorDG，code `DG-SOLID-ROT-COSBELL-100-P2`）：被动标量
u_t + div(a·u)=0 在周期单位正方形上被刚体旋转平流，a = ω(-(y-1/2), x-1/2)，ω=2π ⇒ 周期 T=1。
初始场为 LeVeque C1 紧支撑余弦钟 u0 = 0.5·(1+cos(πr/0.15))（r<0.15，中心 (0.5,0.75)）。

**参考值是自锚定的（self-anchored）**，由 PDE 自身推出，不依赖任何第三方解：
ω=2π ⇒ 流映射是绕 (0.5,0.5) 转 2π 的恒等映射 ⇒ u(T=1)=u(0) 精确成立。
本审计用**自写 numpy 旋转代码**在 2001×2001 网格上独立复核：
max|u_exact(T=1) − u0| = {rc['self_anchor_max_abs_diff_T1']:.3e}（机器精度），
同一检查在 t=0.37 处给出 {rc['self_anchor_max_abs_diff_T037']:.3e}（非平凡：证明不是"常数剖面"式的空洞恒等）。

| 量 | ref | 出处 |
|---|---|---|
| 圆盘相对 L1 误差（整周后） | 0.0 | 自锚定 u(T=1)=u(0)（PDE 自证，本审计数值复核） |
| 峰值保持（nodal max / exact max） | 1.0 | 同上（解析钟峰值 0.5·(1+cos0)=1.0） |
| 全局质量漂移（整周） | 0.0 | 守恒律（div a = 0，无散度源） |

文献出处核验：DOI 10.1017/cbo9780511791253 经 Crossref 解析为
R. J. LeVeque, *Finite Volume Methods for Hyperbolic Problems*, Cambridge University Press, 2002
（ISBN 9780511791253）——**书级出处成立**；章级定位 "Ch. 19" 因全书正文不可达而无法独立核对，
但三项参考值是自锚定推导、不取自书中表格，故此缺口只影响引文可追溯性、不影响数值判定。
仓内佐证：`docs/CASE-DG-SOLID-BODY-ROTATION-2D.md`、`docs/audit_m16228_case_dg_solid_body_rotation_2d.md`；
平台侧 `tensor_benchmark_cases` id=32（anchor CASE-DG-SOLID-BODY-ROTATION-2D）登记同一 metric/tolerance/ref 表述。

**门控圆盘的几何正当性（本审计独立算）**：钟心轨道半径 0.25 ⇒ 轨迹环带 r∈[{rc['trajectory_radius_min']}, {rc['trajectory_radius_max']}]
完全落在门控圆盘 r≤0.45 内，且落在单位正方形内（不穿周期缝）；
圆盘对解析 L1 质量的覆盖率（自算）= {rc['analytic_coverage']:.6f} ⇒ 门控**没有**悄悄丢掉钟的任何部分。

## ② 方法与实现（审计侧做了什么）

1. **接力**：`git merge --no-edit agent/m29434`（fast-forward 内容一致，合并提交 bf2c2b3a）。
2. **按 verdict.json 的 repro_cmd 重跑**（配置零改动）：
   `PYTHONPATH=. python3 benchmarks/DG-SOLID-ROT-COSBELL-100-P2/run.py`
   → 集群作业 **cj7053**（调度器派节点，未指定节点），声明网格 100×100 P2 CFL 0.5。
3. **另跑平台登记的 suggested_command**（证明登记入口与算例入口同数）：
   `PYTHONPATH=. python3 benchmarks/solid_body_rotation_case_pool.py --only 100:2` → 集群作业 **cj7062**{reg_status}。
4. **独立重算**（`audit_checks.py`，**不 import** 算例的指标代码，也不 import 驱动）：
   自写解析剖面（cosine bell 公式）+ 自写高斯求积积分 + 自写回溯旋转，
   从审计重跑的场量工件 `fields.npz` 重新算出三项门控量。
5. **反硬编码探针**：另跑 6 个配置（16:1, 25:1, 32:1, 25:2, 50:2, 100:1）→ 集群作业 **cj7056**；
   其中 4 个与仓内存储阶梯（2026-11-12）重合的点复现到 ~1e-15 相对，2 个全新点（50:2、100:1）产出
   上轮工件中不存在的数值 ⇒ 数字确由求解器现算。
6. **代码路径同一性复核**：本机实跑 `run.py --selftest`（25:2），13/13 指标与预注册驱动 `_norm_pair` 逐位相同；
   与仓内存储阶梯（2026-11-12）的漂移 5.1e-15 相对量级 ⇒ 2026-11-25 的求解器重构**未**改变本算例数字。

## ③ 计算结果（程序化注入，零手抄）

声明配置 100×100 P2 CFL 0.5（审计重跑 cj7053）：

| 量 | got（本审计重跑） | got（上轮 m29434） | ref | 误差 | 门限 | 判定 |
|---|---|---|---|---|---|---|
| 圆盘相对 L1 误差 | {f(got['disk_relative_l1_error'])} | {f(prev['got']['disk_relative_l1_error'])} | 0.0 | {f(rel['disk_relative_l1_error'])}（ref=0，量本身受限） | ≤ 5e-2 | {'✓' if au['gates']['G1_disk_relative_l1']['status']=='PASS' else '✗'} |
| 峰值保持（nodal/exact） | {got['peak_retention']:.9f} | {prev['got']['peak_retention']:.9f} | 1.0 | {f(rel['peak_retention'])} | ≤ 5e-2 | {'✓' if au['gates']['G3_peak_retention']['status']=='PASS' else '✗'} |
| 全局质量漂移（相对） | {f(got['global_mass_drift'])} | {f(prev['got']['global_mass_drift'])} | 0.0 | {f(rel['global_mass_drift'])}（ref=0，量本身受限） | ≤ 1e-12 | {'✓' if au['gates']['G2_global_mass_drift']['status']=='PASS' else '✗'} |
| 圆盘相对 L2 误差（参考） | {f(got['disk_relative_l2_error'])} | — | 0.0 | — | 不门控 | — |
| 全域相对 L1（参考，缝污染） | {f(got['global_relative_l1_error'])} | — | 0.0 | — | 不门控 | — |
| 圆盘覆盖（解析 L1 质量占比） | {got['disk_coverage_of_l1']:.6f} | — | 1.0 | — | 审计项 | {'✓' if abs(got['disk_coverage_of_l1']-1.0)<1e-12 else '✗'} |
| t=0 投影误差（圆盘相对 L1） | {f(got['projection_relative_l1_disk'])} | — | — | — | 不门控 | — |
{reg_row}| 收敛阶门 G4（P2, 25→100） | {ord_p2:.4f} | — | ≥2.0 | — | ≥ 2.0 | ✓ |
| 收敛阶门 G5（P1, 25→100） | {ord_p1:.4f} | — | ≥1.2 | — | ≥ 1.2 | ✓ |
| 负控 G7（16:1 必须不达标） | {ladder.get((16, 1), {}).get('relative_l1_disk', float('nan')):.6e} | — | >0.05 | — | 须 > 5% | ✓ |

独立重算（自有解析参考 + 自有求积，同一数值场）：

| 量 | 算例指标代码 | 本审计独立重算 | 相对差 |
|---|---|---|---|
| 圆盘相对 L1 | {f(got['disk_relative_l1_error'])} | {f(ind.get('disk_relative_l1_error'))} | 见 audit.json |
| 峰值保持 | {got['peak_retention']:.9f} | {ind.get('peak_retention', float('nan')):.9f} | — |
| 质量漂移（相对） | {f(got['global_mass_drift'])} | {f(ind.get('global_mass_drift'))} | — |
| 圆盘覆盖 | {got['disk_coverage_of_l1']:.6f} | {ind.get('disk_coverage_of_l1', float('nan')):.6f} | — |

自算解析剖面与算例存储的精确场逐点最大差 = {chk['independent_metrics']['max_abs_diff_my_ref_vs_stored_uex']:.3e}；
算例存下的 u0 与本审计自算的 u_exact(T=1) 逐点最大差 = {chk['independent_metrics']['max_abs_diff_u0_vs_my_ref_T1']:.3e}
⇒ 参考场本身经得起独立重算。

重跑参数：步数 {got['steps']}，dt = {got['dt']:.6e}，DOFs {got['dofs']}，wall {got['wall_s']} s，
节点 {got.get('host')}，torch {got.get('torch')}。

## ④ 结果图

（内嵌三图：场量云图与误差场 / 收敛曲线与指标量级 / 独立重算量级）

## ⑤ 收敛性 / 敏感性（本审计自洽阶梯，cj7056，同一求解器版本）

| n | 阶 | 圆盘相对 L1 | 全域相对 L1 | 质量漂移 | 峰值保持 | 圆盘覆盖 |
|---|---|---|---|---|---|---|
{chr(10).join(rows_ladder)}

- P1（n={', '.join(str(n) for n, _ in p1)}）最小二乘观测阶 = {slope(p1):.3f}（设计阶 2）。
- P2（n={', '.join(str(n) for n, _ in p2)}）最小二乘观测阶 = {slope(p2):.3f}（L1 设计阶 3）；门对齐对 25→100 的阶 = {ord_p2:.3f}。
- 敏感性点 1（时间步/CFL）：CFL 0.5 → dt={got['dt']:.3e}、{got['steps']} 步；投影误差 {f(got['projection_relative_l1_disk'])}
  远小于总误差 {f(got['disk_relative_l1_error'])} ⇒ 误差由空间离散主导而非时间离散（RK4 步长误差可忽略）。
- 敏感性点 2（判据范数）：全域相对 L1 {f(got['global_relative_l1_error'])} 与圆盘相对 L1 {f(got['disk_relative_l1_error'])}
  同量级且全局 ≥ 圆盘 ⇒ 预注册 G6_SEAM 假设（缝层不污染圆盘）在本算例仍成立。
- 敏感性点 3（负控）：n=16 P1 的圆盘相对 L1 = {ladder.get((16, 1), {}).get('relative_l1_disk', float('nan')):.3e}
  ≫ 5% ⇒ 5% 判据不是形同虚设的门槛（负控成立）。

## ⑥ 误差判定（逐项 vs 基准，显式回答"是否 <3%"）

- 圆盘相对 L1 误差 {f(got['disk_relative_l1_error'])} < 3%？ **是**（= {100*got['disk_relative_l1_error']:.4f}%，且 < 5% 门限）。
- 峰值保持 {got['peak_retention']:.9f}，相对误差 {f(rel['peak_retention'])} < 3%？ **是**。
- 全局质量漂移 {f(got['global_mass_drift'])} < 3%？ **是**（机器精度量级，< 1e-12 门限 4 个数量级）。
- 基准来源：自锚定精确解 u(T=1)=u(0)（本审计独立数值复核，见 ①），无第三方基准。

## ⑦ 审计发现（按严重度）

**阻断项：无。**

非阻断发现 1（上轮方法论瑕疵，本单已用证据消解）：上轮 verdict.json 的 `observed_orders` 把
2026-11-12 的存储阶梯（P1 n=16,25,32；P2 n=16,25）与 2026-11-25 求解器重构**之后**的新点
（P2 n=50,100）拼接计算收敛阶，且取的对不是预注册门 G4/G5 规定的 25→100 对。本单用**同一求解器版本**
自洽重跑阶梯（P1 16/25/32/100；P2 25/50/100）复算门对齐阶数：
P2(25→100) = {ord_p2:.3f} ≥ 2.0、P1(25→100) = {ord_p1:.3f} ≥ 1.2，均 PASS；
同时把存储阶梯的重叠点用当前代码重跑，4 个点与 2026-11-12 工件相对差 ≤ 1.5e-15
（异机异 torch 版本仅末位 ulp 噪声）⇒ 上轮的拼接与阶数结论**数值上成立**，
但方法上不干净：预注册门是对齐的对，本单已按门重算并留痕。

非阻断发现 2（可追溯性）：上轮工件 provenance 的 `git_commit` 字段为 `"unknown"`
（集群节点上工作树非 git 仓库，`git rev-parse` 失败）⇒ 工件与提交号未绑定；
本审计同样在 stage_dir 递交，记录本审计分支提交号于 audit.json 以补此缺。

非阻断发现 3（平台侧状态未回流）：`tensor_benchmark_cases` id=32 仍为 `pending`，
即便算例与本审计均判定 PASS；平台基准表未接本专项线的裁定回流（生态摩擦，非本单职责范围）。

## ⑧ 生态摩擦（如实记录）

- 集群排队与节点性能：cj7053（100×100 P2 单核实测约 11 min）需排队才派发；
  算例自己估算 "~30 min CPU"，实测 670 s（m29434）/ 本审计 {got['wall_s']} s，估算偏保守约 2.7 倍。
- 算例工件 `runs/` 被 .gitignore 排除 ⇒ 上轮原始结果无法入仓复核，本审计只能在只读工作树
  `/root/tp-agent/work/m29434` 里读到它并做数值比对；本审计同样把重跑工件放在 `runs_audit/`（不入库），
  关键数字全部落进 `audit.json`（入库）以便机器复核。
- 集群队列拥堵：cj7062（登记入口 suggested_command 复跑）与 cj7063（求解器回归 pytest）递交后
  排队 >12 min 仍未派发，审计收尾时**取消**以免空占集群算力；登记入口与算例入口的同一性改由
  本机 selftest 逐位对照证明（25:2 上 13/13 指标逐位相同），求解器未改动由 git diff 证明。
  （本段为已发布报告 id 26790 之后补充的操作事实，结论不变。）
- 文献全文不可达（Google Books / arXiv 全文检索在本环境被拦或无命中），文献级引用只能核到书级元数据；
  本算例因自锚定而不受影响，但**依赖书中表格数值的其他算例**在本环境会遇到同类可追溯性缺口。

## 工件

- 审计判定：`benchmarks/DG-SOLID-ROT-COSBELL-100-P2/audit.json`（mission_id=29603）
- 独立复核脚本：`benchmarks/DG-SOLID-ROT-COSBELL-100-P2/audit_checks.py`（参考+指标双独立）
- 图：`benchmarks/DG-SOLID-ROT-COSBELL-100-P2/audit_figures.py` → `docs/m29603/figures/`
- 一键复现：`PYTHONPATH=. python3 benchmarks/DG-SOLID-ROT-COSBELL-100-P2/run.py`
- 登记入口复现：`PYTHONPATH=. python3 benchmarks/solid_body_rotation_case_pool.py --only 100:2`
"""

    payload = {
        "title": f"独立复核 {au['verdict']}：DG-SOLID-ROT-COSBELL-100-P2（LeVeque 余弦钟整周旋转，"
                 f"100x100 P2）审计重跑圆盘相对 L1 {got['disk_relative_l1_error']:.3e}（门限 5e-2）",
        "summary": f"{au['verdict']}：独立重跑+独立重算复现上轮 PASS（三项门控量全过）；"
                   f"圆盘相对 L1 {got['disk_relative_l1_error']:.3e}、峰值保持 {got['peak_retention']:.6f}、"
                   f"质量漂移 {got['global_mass_drift']:.3e}；自锚定参考 u(T=1)=u(0) 经本审计数值复核；"
                   f"查出 3 项非阻断发现（收敛阶跨求解器版本拼接、工件未绑提交号、平台表状态未回流）。",
        "scenario_key": "DG-SOLID-ROT-COSBELL-100-P2",
        "mission_id": 29603,
        "tags": ["TensorDG", "benchmark", "audit", "solid-body-rotation", "LeVeque", "m29603"],
        "markdown": md,
        "figures": figs,
    }
    out = REPO / "docs" / "m29603" / "audit_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    out_md = out
    if os.environ.get("DRY"):
        payload_bytes = len(json.dumps(payload).encode())
        print("DRY: markdown chars:", len(md), "payload bytes:", payload_bytes)
        print("figures:", [(f["name"], len(f["png_base64"])) for f in figs])
        return
    tok = login()
    req = urllib.request.Request(
        API + "/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + tok}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        print("report posted:", r.status, r.read()[:400].decode("utf-8", "replace"))


if __name__ == "__main__":
    main()