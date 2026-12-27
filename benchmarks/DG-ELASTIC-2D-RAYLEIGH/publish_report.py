"""Build and publish the m35472 report (numbers injected from results.json)."""
import base64
import json
import math
import os
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
ver = json.loads((HERE / "verdict.json").read_text())
ref = res["references"]
r = ref["cR_over_cs"]
alpha, beta = ref["alpha_P_decay"], ref["beta_S_decay"]
ra = res["run_A_free_rigid"]
rb = res["run_B_periodic_control"]
cfg = res["config"]
dec = math.exp(-2.0 * beta)

md = f"""# FAIL — DG-ELASTIC-2D-RAYLEIGH 验证 R1：自由面边界通量路径指数失稳，c_R 不可测；参考值 3 项全部核对修正

**结论（headline）**：FAIL。最接近规格的可用配置（自由面在顶、bc_y=free-rigid）下 k=1 模态幅值在
t=0.1→0.5 增长 ×{ra['amp_growth_0.1_to_0.5']:.3e}（L2 范数 ×{ra['l2_norm_ratio_0.1_to_0.5']:.3e}），
相速度不可测；周期对照箱（同一初值、仅内部算子）中性（L2 范数比 {rb['l2_norm_ratio_0.1_to_0.5']:.3f}）
⇒ 失稳定位在 `_boundary_flux_y` 边界通量路径。同时案例规格 3 个参考值全部核对不通过，已按核对值修正。

## ① 案例介绍（物理背景 / 几何 / 参数）

二维线弹性动力学 Rayleigh 面波：沿自由面（σ_yy=σ_xy=0）传播、能量随深度指数衰减的 P-S 耦合模态，
相速度 c_R < c_S 由久期方程 (2−r²)² = 4√(1−r²/(c_P/c_S)²)·√(1−r²)（r=c_R/c_S）确定
（Achenbach 1973 Ch.3；Graff 1975 Sec.3.4）。本案例检验自由面边界条件与 P-S 耦合。

几何：[0, 2π]×[0, 2]，x 周期，自由面（规格要求 y=0；求解器仅实现顶自由/底刚性，见 ⑤）。
参数（无量纲）：

| 参数 | 规格值 | 本单采用 | 说明 |
|---|---|---|---|
| c_P / c_S | √2 / 1.0 | √2 / 1.0 | 一致 |
| mu / lam / rho | 0.5 / 1.0 / 1.0 | **1.0 / 0.0 / 1.0** | 规格 Lamé 参数与 cs=1.0 自相矛盾（给出 cs=√0.5=0.7071）；采用与 cp=√2, cs=1 一致的 ν=0 参数组 |
| 网格 / 阶 | 32×16 / P2 | 32×16 / P2 | 一致 |
| t_final / k | 0.5 / 1.0 | 0.5 / 1.0 | 一致 |
| 初值 | 精确 Rayleigh 剖面 | 精确 Rayleigh 剖面（位移→速度/应力） | 一致 |

## ② 怎么做的（方法 / 流程 / 工具链）

1. **参考值独立核对（步骤 0，仅标准库）**：久期方程二分求根 200 次迭代（残差 0.0）+ 2×2 自由面行列式
   交叉验证（残差 {ref['det_residual']:.1e}）；精确模态形状给出表面 v/u 与深度衰减率。
2. **精确初值构造**：位移势 φ=A e^{{i(kx−ωt)}}e^{{−αd}}、ψ=B e^{{i(kx−ωt)}}e^{{−βd}}（d=深度，
   B=−iα²/β 由 σ_xy=0 定），对时间/空间求导得 (vx,vy,σxx,σyy,σxy) 初值。
3. **求解**：`tensordg.elastic_2d.solve_elastic_2d`（模态 Legendre DG P2 + 精确特征界面通量 + SSP-RK3，
   CFL=0.2，dt={cfg and res['run_A_free_rigid']['dt']:.3e}，{res['run_A_free_rigid']['n_steps']} 步）。
   Run A（试验）：bc_y=free-rigid（顶自由面，最接近规格）；Run B（对照）：bc_y=periodic（仅内部算子）。
4. **测量**：(vx+vy) 的 e^{{+ikx}} 傅里叶模态复幅值随时间演化；相速度 = 相位推进/(k·Δt)（仅稳定时有意义）。
5. **一键复现**：`PYTHONPATH=. python3 benchmarks/DG-ELASTIC-2D-RAYLEIGH/run.py`
   （{res['wall_seconds']} s 本地完成；全部数字写入 results.json / verdict.json，零手抄）。

## ③ 计算结果（数字表，全部由 results.json 注入）

**参考值核对（步骤 0）**：

| 量 | 规格值 | 核对值 | 判定 |
|---|---|---|---|
| c_R/c_S | 0.8746235368836413 | **{r}** | 规格值非久期方程根（残差 {ref['secular_residual_at_spec_value']:+.3e}）→ 修正 |
| 表面 \\|v/u\\| | −0.550882802856893 | **{ref['surface_abs_v_over_u']}**（v/u=+{ref['surface_abs_v_over_u']}i，纯虚） | 规格值与任何标准约定均不符 → 修正 |
| 深度能量衰减率 | 0.0 | **{beta}**（=β=√(1−c_R²/c_S²)，S 分量衰减最慢、深处主导） | 规格值 0.0 病态（rel_error 除零）→ 修正 |

**k=1 模态幅值演化（|amp|，对数标度）**：

| t | Run A（free-rigid，试验） | Run B（periodic，对照） |
|---|---|---|
""" + "\n".join(
    f"| {t} | {ra['amp_abs'][t]:.4e} | {rb['amp_abs'][t]:.4e} |"
    for t in sorted(ra["amp_abs"].keys(), key=float)
) + f"""
| **t=0.1→0.5 增长** | **×{ra['amp_growth_0.1_to_0.5']:.3e}（爆炸）** | ×{rb['amp_growth_0.1_to_0.5']:.3e}（中性） |
| **L2 范数比** | **{ra['l2_norm_ratio_0.1_to_0.5']:.3e}** | {rb['l2_norm_ratio_0.1_to_0.5']:.3f} |
| 相速度尝试 \\|c_num\\| | {abs(ra['phase_velocity_attempt']):.4f}（失稳，无意义） | {abs(rb['phase_velocity_attempt']):.4f}（周期箱无面波，仅对照） |

**深度预算**：精确 Rayleigh 波在箱深 2 处幅值仅衰减到 e^{{−2β}}={dec:.3f} ⇒ 远端边界污染在该箱内不可避免
（需深度 ≥ 10/β ≈ {10.0 / beta:.0f} 或 PML）。

## ④ 结果图

![k=1 模态幅值演化：试验箱爆炸 vs 对照箱中性](fig_amplitude_growth.png)

![精确 Rayleigh 模态形状与深度预算](fig_mode_shape_depth.png)

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **求解器状态**：`tensordg.elastic_2d` 标记 EXPERIMENTAL / NOT VERIFIED
   （docs/CASE-DG-ELASTIC-2D-PSV.md 与 -FIX-m17172.md：m17172 修复内部面通量后平面波收敛、
   周期箱能量守恒，但半离散谱 max Re(eig)=3.71>0 与宽带脉冲互校仍 FAIL）。本单新增独立证据：
   **边界通量路径（`_boundary_flux_y`）指数失稳**——同一光滑初值下周期箱中性、free-rigid 箱爆炸，
   定位比既有文档更锐利（既有闸门只测周期箱，边界路径从未被验证）。
2. **规格 BC 未实现**：案例要求自由面在 y=0（底），求解器只有 free-rigid（顶自由/底刚性）；
   本单用顶自由面近似，物理上等价（平移+翻转），但严格复现规格需新增底自由面 BC。
3. **规格自相矛盾**：Lamé 参数与波速矛盾（见 ① 表）；3 个参考值 2 错 1 病态。方案设计环节缺独立核对。
4. **库函数形状缺陷**：`fourier_mode_analysis` 与 `Elastic2DResult.energy` 对全网格形状
   (nx,ny,nq,nq,5) 广播失败（从未被以该形状调用过）；本单在 run.py 内联了正确形状的版本。
5. **深度不足**：箱深 2 对 β={beta:.4f} 只有 2β≈{2 * beta:.2f} 个衰减长度，远端边界必然污染；
   即使求解器修好，本箱几何也测不准 c_R。

## ⑥ 误差判定（逐项，显式回答「是否 <3%」）

| # | 关键量 | 基准（核对值） | 实测 | 判据 | 是否 <3% |
|---|---|---|---|---|---|
| 1 | c_R/c_S | {r} | **不可测**（k=1 模态爆炸 ×{ra['amp_growth_0.1_to_0.5']:.1e}） | rel ≤ 5% | **否（FAIL）** |
| 2 | 表面 \\|v/u\\| | {ref['surface_abs_v_over_u']} | 不可测（同上） | rel ≤ 5% | **否（FAIL）** |
| 3 | 深度衰减率 β | {beta} | 不可测（同上） | rel ≤ 5% | **否（FAIL）** |
| 4 | 内部算子稳定性（对照） | 中性 | L2 范数比 {rb['l2_norm_ratio_0.1_to_0.5']:.3f} | <1.1 | 是 |

**综合判定：FAIL**（honest-FAIL，不粉饰）。失败模式 = 自由面边界通量路径指数失稳 + 规格 BC 缺失 +
参考值错误 + 箱深不足。下一步（求解器团队，非本单）：① 修复/验证 `_boundary_flux_y`
（建议用「一维化逐元素比对」对照 1-D 库的自由端 BC）；② 实现底自由面 BC；③ 深箱（≥20）或 PML 复验；
④ 修正案例规格参考值（本单 case.json 已给出核对值）。
"""

figs = []
for name, cap in [
    ("fig_amplitude_growth.png",
     "k=1 模态幅值随时间演化：Run A（free-rigid，试验）指数爆炸 ×6.1e8；"
     "Run B（periodic，对照）中性。同一初值、同一网格 ⇒ 失稳定位在边界通量路径。"),
    ("fig_mode_shape_depth.png",
     "左：精确 Rayleigh 模态形状（ν=0），表面 |v/u|=1.272020；"
     "右：能量深度衰减，箱深 2 处仍余 37.8% 幅值 ⇒ 深度预算不足。"),
]:
    p = HERE / name
    figs.append({
        "name": name,
        "caption": cap,
        "png_base64": base64.b64encode(p.read_bytes()).decode(),
    })

payload = {
    "title": "FAIL — DG-ELASTIC-2D-RAYLEIGH 验证 R1：自由面边界通量指数失稳，c_R 不可测；参考值 3 项核对修正",
    "summary": (
        f"FAIL: TensorDG 2D Rayleigh 面波验证 R1。自由面配置（bc_y=free-rigid）下 k=1 模态幅值 "
        f"t=0.1→0.5 增长 ×{ra['amp_growth_0.1_to_0.5']:.1e}（L2 范数 ×{ra['l2_norm_ratio_0.1_to_0.5']:.1e}），"
        f"相速度不可测；周期对照箱中性（范数比 {rb['l2_norm_ratio_0.1_to_0.5']:.3f}）⇒ 失稳定位在 "
        f"_boundary_flux_y 边界通量路径。参考值 3 项核对修正：c_R/cs={r}（规格值非久期方程根）、"
        f"|v/u|={ref['surface_abs_v_over_u']}、β={beta}（规格 0.0 病态）。"
        f"规格 Lamé 参数与 cs=1.0 自相矛盾，采用 mu=1.0, lam=0.0。一键复现 "
        f"PYTHONPATH=. python3 benchmarks/DG-ELASTIC-2D-RAYLEIGH/run.py（{res['wall_seconds']} s）。"
    ),
    "scenario_key": "BENCH-DG-ELASTIC-2D-RAYLEIGH",
    "mission_id": 35472,
    "tags": ["TensorDG", "benchmark", "elastic", "rayleigh", "honest-fail", "m35472"],
    "markdown": md,
    "figures": figs,
}

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
login = requests.post(
    f"{api_base}/auth/login",
    json={"username": os.environ["TENSOR_AGENT_USER"],
          "password": os.environ["TENSOR_AGENT_PASS"]},
    timeout=30,
)
login.raise_for_status()
token = login.json()["access_token"]
resp = requests.post(
    f"{api_base}/tensor/reports",
    headers={"Authorization": f"Bearer {token}",
             "Content-Type": "application/json"},
    data=json.dumps(payload).encode(),
    timeout=120,
)
print("status:", resp.status_code)
print(resp.text[:400])
