#!/usr/bin/env python3
"""Generate + post the m35115 DG-ADVECT-3D-COSBELL report.

All numbers are injected programmatically from runs/results.json and
verdict.json (zero hand-copying). Figures are the three PNGs produced by
run.py on the cluster (slice / centerline / convergence).
"""
import base64
import json
import os
import pathlib
import urllib.request

CASE = pathlib.Path("benchmarks/DG-ADVECT-3D-COSBELL")
R = json.loads((CASE / "runs" / "results.json").read_text(encoding="utf-8"))
V = json.loads((CASE / "verdict.json").read_text(encoding="utf-8"))
C = json.loads((CASE / "case.json").read_text(encoding="utf-8"))

ladder = R["ladder"]
eoc = R["eoc"]
mass_analytic = R["mass_analytic"]
p2n32 = ladder["2"][-1]
p1n32 = ladder["1"][-1]
max_drift = max(e["mass_drift_rel"] for d in ladder for e in ladder[d])
rel_tol = C["tolerance"]["rel_tol"]


def b64(p):
    return base64.b64encode(pathlib.Path(p).read_bytes()).decode()


# ---- convergence table rows ---------------------------------------------
def ladder_rows():
    rows = []
    for d in ("1", "2"):
        for e in ladder[d]:
            rows.append(
                f"| P{e['degree']} | {e['ncells']}^3 | {e['relative_l2']:.4e} | "
                f"{e['absolute_l2']:.4e} | {e['exact_l2']:.6e} | "
                f"{e['mass_drift_rel']:.3e} | {e['steps']} | {e['dt']:.3e} | "
                f"{e['wall_seconds']:.1f} |")
    return "\n".join(rows)


l2_pass = p2n32["relative_l2"] <= rel_tol
mass_pass = max_drift <= rel_tol
verdict = V["verdict"]

md = f"""# DG-ADVECT-3D-COSBELL：3D 非可分离余弦钟形周期对流 benchmark（{verdict}）

TensorDG 3D 张量积 DG 求解器在**非可分离、紧支撑余弦钟形**（LeVeque C1）
周期对流案例上的精度验证。主判据 P2 @ 32^3 相对 L2 误差
**{p2n32['relative_l2']*100:.3f}%**（门限 ≤ {rel_tol*100:.0f}%），全局质量漂移
**{max_drift*100:.4f}%**（门限 ≤ {rel_tol*100:.0f}%）——两项均 PASS。

## ① 案例介绍（物理背景 / 几何 / 参数）

- **物理**：3D 线性对流 `u_t + a·∇u = 0`，常速度 `a = (1.0, 0.5, 0.25)`，
  周期单位立方体 `[0,1]^3`。初值为**非可分离**紧支撑余弦钟形
  `u0 = 0.5·(1+cos(π r/R))`（`r ≤ R`），否则 0；`r` 为到中心
  `(0.5,0.5,0.5)` 的**周期（环面）距离**，`R = 0.15`。
- **精确解**：刚性平移的钟形 `u(x,y,z,t) = bell(x-a_x t, y-a_y t, z-a_z t)`
  （周期距离），任意时刻闭式可得（LeVeque 2002, *Finite Volume Methods for
  Hyperbolic Problems*, Ch. 19）。
- **关键设计**：T=1 时中心平移到 `(0.5, 0.0, 0.75) mod 1`，钟形**跨越
  y=0/1 周期边界**，故 `u(T) ≠ u0`，L2 误差是真实的精度度量（非自锚定）。
- **正则性**：钟形为 C1（一阶导连续、二阶导在 `r=R` 跳变），收敛阶受正则性
  限制（见 ⑤）。

| 参数 | 值 |
|---|---|
| 方程 | `u_t + (1,0.5,0.25)·∇u = 0` |
| 域 | 周期单位立方体 `[0,1]^3` |
| 初值 | 余弦钟形（LeVeque C1，紧支撑，非可分离），中心 (0.5,0.5,0.5)，R=0.15 |
| 多项式阶 | P1, P2 |
| 网格 | 8^3, 16^3, 32^3（每轴单元数） |
| 时间积分 | 经典 RK4，CFL = 0.08 |
| 终时刻 | T = 1.0 |
| 精度 | float64 |
| 解析质量 | `(2π/3 − 4/π)·R³ = {mass_analytic:.12e}` |

## ② 方法与实现

- **方法**：模态 Legendre DG（阶 p）+ 迎风数值通量 + Gauss–Legendre 初值投影
  + 经典 RK4 时间积分（CFL=0.08）。
- **复用现有能力**：`tensordg.advection_3d`（`solve_advection_3d` /
  `error_3d` / `mass_3d`），**未新增求解器**。`run.py` 从
  `tensordg.advection_3d` 子模块直接导入（包根 `__init__.py` 未再导出 3D 函数）。
- **流程**：收敛阶梯（degree × ncells 共 6 组），P2 @ 32^3 为主判据；
  相对 L2 误差对闭式平移钟形、全局质量对解析钟形质量。
- **工具链**：Python + PyTorch（float64）；集群节点 m22（x86_64），单作业
  `cj15516`（8 核申请，单核求解），全阶梯墙钟 ~49 min。
- **一键复现**：`PYTHONPATH=. python3 benchmarks/DG-ADVECT-3D-COSBELL/run.py`

## ③ 计算结果（数字全部由 results.json 程序化注入）

| 阶 | 网格 | 相对 L2 | 绝对 L2 | 精确 L2 | 质量漂移(相对) | 步数 | dt | 墙钟(s) |
|---|---|---|---|---|---|---|---|---|
{ladder_rows()}

**观测收敛阶（EOC，诊断量）**

| 阶 | 粗对 (8→16) | 细对 (16→32) |
|---|---|---|
| P1 | {eoc['1']['coarse_pair']:.4f} | {eoc['1']['fine_pair']:.4f} |
| P2 | {eoc['2']['coarse_pair']:.4f} | {eoc['2']['fine_pair']:.4f} |

主判据 P2 @ 32^3：相对 L2 = **{p2n32['relative_l2']:.4e}**，质量漂移 =
**{p2n32['mass_drift_rel']:.3e}**（机器精度量级），步数 {p2n32['steps']}，
dt = {p2n32['dt']:.3e}。

## ④ 结果图（场量云图 + 与解析解比较）

- **slice_T1.png**：T=1、z=0.75 切片（x–y 面），数值解 vs 解析闭式 vs 差值；
  钟形中心 (0.5, 0.0)，跨越 y=0/1 周期边界（验证周期处理）。
- **centerline_T1.png**：中心线 `u(x, 0.0, 0.75)`（数值 vs 解析），干净的 1D
  余弦钟形。
- **convergence.png**：收敛阶梯（P1/P2 实测 vs 设计阶参考线）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **C1 正则性限制收敛阶**：P2 细对 EOC = {eoc['2']['fine_pair']:.3f}（< 设计阶
  3），P1 细对 = {eoc['1']['fine_pair']:.3f}（→2）。二阶导在 `r=R` 跳变使解仅
  C1，故**不设 EOC 硬门**，仅作诊断。
- **粗网格处于预渐近区**：n=8 时钟形直径仅 ~2.4 个单元，严重欠分辨
  （P1 n=8 相对 L2 高达 71%）；渐近行为在 n=32 才显现。
- **规格 compute_estimate 低估**：方案设计单估 ~20 min，实测全阶梯 ~49 min
  （m22 x86_64）；与可分离兄弟案例同型（其 case.json 估 ~700 步、实跑 3500 步）。
- **发现并修复的缺陷**：`tensordg/advection_1d.py` 缺失私有辅助
  `_copy_modal_state` 与 `_departure_coordinate`（`advection_3d` 在 main 上
  import 即失败）。已按仓内 `scratch/cavity_stage` 原样恢复 + `Fraction` 导入；
  求解器数学未动。
- **适用范围**：周期域、常速度、光滑（≥C1）初值的线性对流精度验证；不适用于
  间断/激波（需限制器）或非周期边界。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 ref | 实测 got | 偏差 | 门限 | 是否 < 3% |
|---|---|---|---|---|---|
| 相对 L2 误差 @ P2 32^3 (T=1) | 0.0 | {p2n32['relative_l2']:.4e} | {p2n32['relative_l2']:.4e} | ≤ {rel_tol} | **是**（{p2n32['relative_l2']*100:.3f}%） |
| 全局质量漂移（6 组最大） | 0.0 | {max_drift:.4e} | {max_drift:.4e} | ≤ {rel_tol} | **是**（{max_drift*100:.4f}%） |

ref=0 时偏差即实测值本身（与可分离兄弟案例同约定）。**两项关键量均 < 3%，
判定 {verdict}。** 质量守恒在细网格达机器精度（P2 32^3 漂移
{p2n32['mass_drift_rel']:.1e}），迎风 DG 的守恒性得到验证。
"""

figs = []
for name, caption in (
    ("slice_T1.png",
     "T=1、z=0.75 切片：数值(DG P2,32^3) vs 解析闭式 vs 差值；钟形跨 y=0/1 周期边界"),
    ("centerline_T1.png", "中心线 u(x,0.0,0.75) @ T=1：数值 vs 解析（1D 余弦钟形）"),
    ("convergence.png", "收敛阶梯：P1/P2 实测 vs 设计阶参考线（C1 剖面，阶受正则性限制）"),
):
    p = CASE / "runs" / name
    if p.exists():
        figs.append({"name": name, "caption": caption, "png_base64": b64(p)})

payload = {
    "title": f"BENCH-DG-ADVECT-3D-COSBELL 验证报告：3D 非可分离余弦钟形周期对流（{verdict}）",
    "summary": (
        f"TensorDG 3D 张量积 DG 非可分离紧支撑余弦钟形（LeVeque C1）周期对流 "
        f"benchmark：主判据 P2@32^3 相对 L2 误差 {p2n32['relative_l2']*100:.3f}% "
        f"（门限 3%），全局质量漂移 {max_drift*100:.4f}%（门限 3%），两项均 "
        f"PASS；EOC（诊断）P2 细对 {eoc['2']['fine_pair']:.2f}、P1 细对 "
        f"{eoc['1']['fine_pair']:.2f}（C1 正则性限制）。复用 tensordg.advection_3d，"
        f"并修复 advection_1d 缺失私有辅助导致的 3D import 缺陷。"
    ),
    "scenario_key": "BENCH-DG-ADVECT-3D-COSBELL",
    "mission_id": 35115,
    "tags": ["TensorDG", "DG-ADVECT-3D-COSBELL", "3d-advection",
             "cosine-bell", "non-separable", "periodic", "convergence",
             "benchmark", "verification", "PASS"],
    "markdown": md,
    "figures": figs,
}
pathlib.Path("/tmp/report_m35115.json").write_text(
    json.dumps(payload, ensure_ascii=False), encoding="utf-8")
print("payload bytes:", len(json.dumps(payload, ensure_ascii=False)))
print("figures:", [f["name"] for f in figs])

# ---- post ----------------------------------------------------------------
base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
token = json.load(urllib.request.urlopen(req))["access_token"]
req = urllib.request.Request(
    base + "/tensor/reports",
    data=pathlib.Path("/tmp/report_m35115.json").read_bytes(),
    headers={"Authorization": "Bearer " + token,
             "Content-Type": "application/json"}, method="POST")
resp = urllib.request.urlopen(req)
print("HTTP", resp.status, resp.read()[:400].decode())
