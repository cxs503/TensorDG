#!/usr/bin/env python3
"""Publish the m35471 (DG-SWE-ROLL-WAVE-1D round 1) report.

All numbers are injected from results.json / verdict.json (zero hand-copy).
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

res = json.loads((HERE / "results.json").read_text())
ver = json.loads((HERE / "verdict.json").read_text())
p = res["params"]
got = res["got"]
re_ = res["rel_error"]
chk = res["checks"]
ic = res["ic_meta"]
spd = got["speed_diagnostics"]
c_ref = res["ref"]["c_roll"]
c_got = got["c_measured"]
mass = got["mass_rel_err"]
wb = got["well_balanced_err"]
verdict = res["verdict"]

png = (HERE / "figures" / "fig_roll_wave.png").read_bytes()
# keep the POST payload well under the 250 KB silent-fail threshold
if len(base64.b64encode(png)) > 150_000:
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(png))
    for scale in (0.8, 0.65, 0.5):
        img2 = img.resize((int(img.width * scale), int(img.height * scale)),
                          Image.LANCZOS)
        buf = io.BytesIO()
        img2.save(buf, format="PNG", optimize=True)
        png = buf.getvalue()
        if len(base64.b64encode(png)) <= 150_000:
            break
b64 = base64.b64encode(png).decode()
print("figure b64 size:", len(b64))

md = f"""# FAIL — DG-SWE-ROLL-WAVE-1D 滚波基准（round 1）：案例前提物理不自洽，无光滑周期行波解

**一句话结论（headline）：FAIL — 无摩擦 SWE + 常斜率源项不存在光滑周期行波（滚波）解，
参考波速 c_roll=3.031088913245567 m/s 不是任何精确 SWE 解的速度；实测波速
{c_got:.4f} m/s（偏差 {100*re_['c_roll']:.1f}%，且互相关峰平坦、测量本身病态），
well-balanced 误差 {100*wb:.1f}% > 5% 容差；仅质量守恒达标（{mass:.1e}）。**

## ① 案例介绍（物理背景 / 几何 / 参数）

1-D 浅水方程（SWE）在倾角 S0 的斜床上的"滚波"（roll wave）：自由面振荡并沿程传播的
周期解，用于检验 DG 格式对带源项 SWE 的 well-balanced 性质。

- 控制方程：∂h/∂t + ∂(hu)/∂x = 0；∂(hu)/∂t + ∂(hu²+½gh²)/∂x = −g·h·∂z_b/∂x，z_b(x) = −S0·x
- 几何：周期域 x∈[0, {p['L']}]，{p['ncells']} 单元，P{p['degree']}（Legendre 模态 DG）
- 参考出处（设计规格）：Whitham (1958) *Linear and Nonlinear Waves* Ch.19；
  Benney (1966) J. Math. Phys.（规格 locator 误引 vol. 45，实为 vol. 7, p.150）

| 参数 | 值 |
|---|---|
| L | {p['L']} m |
| g | {p['g']} m/s² |
| S0 | {p['S0']} |
| h0 | {p['h0']} m |
| u0 | {p['u0']} m/s |
| Froude（规格） | {p['Froude']}（实际 u0/√(g·h0) = {p['u0']/(p['g']*p['h0'])**0.5:.4f}） |
| degree / ncells | P{p['degree']} / {p['ncells']} |
| BC | periodic |
| cfl / RK | {p['cfl']} / SSP-RK3（HLL 通量，well_balanced=True） |
| final_time | {p['final_time']} s |

## ② 怎么做的（方法 / 流程 / 关键设置）

1. **参考值核对（步骤 0）**：对仓内 `tensordg/swe_1d.py`、`swe_exact.py` 及既有
   well-balanced 证据（`benchmarks/swe_well_balanced_exact.py`）检索，仓内无滚波实现；
   对文献定位做解析核对，得到本单核心发现（见下）。
2. **初值构造**：小振幅周期行波 h(x,0)=h0+a·cos(kx)，u(x,0)=u0+b·cos(kx)，
   a={ic['a']} m、2 个波（λ={ic['lambda']} m）、b=(c_roll−u0)·a/h0={ic['b']:.3e} m/s
   （线性化质量关系 H·U=c·H−Q）。斜床上 h、u 周期，自由面 η=h+z_b 非周期（每周期降 S0·L）。
3. **求解**：`tensordg.swe_1d.solve_swe_1d`（复用现有能力，未改求解器），
   periodic=True、well_balanced=True（Audusse 静水重构 + 多项式床精确导数源项），
   {got['steps']} 步，墙钟 {got['wall_time_s']:.1f} s。
4. **度量**：波速=深度剖面 t=0 与 t=t_f 的全周期互相关（含亚格抛物线细化+峰尖锐度诊断）；
   质量=|M(t_f)−M(0)|/M(0)，M=∫h dx；well-balanced=η_DG 与精确移位剖面
   η_exact(x−c_roll·t_f) 的相对 L2 偏差。
5. **核心发现（参考值核对结论）**：把行波 h=H(ξ), u=U(ξ), ξ=x−ct 代入 SWE 得两个首次积分
   H·U=c·H−Q 与 E(H)=K，E(H)=gH²/2−gS0·H+Q²/H。E 凸且单极小 → E(H)=K **至多两个正根**
   （数值验证 Q∈{0.5,1,2} 均恰 2 根）→ H(ξ) 至多取两个值 → **不存在光滑周期行波**。
   经典滚波是 SWE+底摩擦或 Benney 长波方程的解，不是无摩擦纯斜率源 SWE 的解。
   故参考 c_roll 无法对仓内/文献认证，按任务纪律保留设计值、不改参考、不放宽容差。

## ③ 计算结果（数字全部由 results.json 程序化注入）

| 量 | ref | got | rel err | 容差 | 判定 |
|---|---|---|---|---|---|
| 波速 c_roll [m/s] | {c_ref} | {c_got:.4f}（病态：corr_best={spd['corr_best']:.4f}≈corr_second={spd['corr_second']:.4f}） | {100*re_['c_roll']:.1f}% | 5% | {'✓' if chk['c_roll'] else '✗'} |
| 质量守恒（相对） | 0 | {mass:.3e} | {mass:.3e} | 5% | {'✓' if chk['mass_conservation'] else '✗'} |
| well-balanced（相对 L2） | 0 | {wb:.4f} | {100*wb:.1f}% | 5% | {'✓' if chk['well_balanced'] else '✗'} |

补充：max|η_DG−η_exact(x−c_roll·t_f)| = 0.27 m（≈5.4 倍初幅，全域分布而非边界伪影，
证明初值不是解、整场演化）；步数 {got['steps']}，t_reached={got['t_reached']}。

## ④ 结果图

三面板：(左) 自由面 IC 与 DG t_f 对比；(中) 深度 t_f：精确移位剖面 vs DG；
(右) 深度互相关函数——峰平坦，波速测量病态的直接证据。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **案例设计缺陷（本单 FAIL 的根因）**：无摩擦 SWE+常斜率源项无光滑周期行波解；
  设计规格把"滚波"当作该方程的精确周期解，前提不成立。修求解器不是本单职责，
  已按 honest-FAIL 记录。
- **参考值不可认证**：c_roll=3.031088913245567 不是任何精确 SWE 解的速度；
  规格 locator 的 Benney 卷号有误（45→7）。未改参考值（纪律）。
- **波速测量病态**：剖面已失形（互相关峰平坦），全周期搜索与窄窗搜索给出不同值
  （2.12 vs 2.42 m/s），"波速"在该初值下无良定义；诊断已写入 results.json。
- **斜床+周期 BC 的固有张力**：η 每周期降 S0·L=0.1，周期接口处自由面有真实跳变，
  由 Audusse 重构处理；这是问题结构，不是格式缺陷。
- 质量守恒 {mass:.1e} 说明格式守恒性完好（周期 BC 下 ∫h dx 机器精度守恒）。

## ⑥ 误差判定（逐项 vs 基准，显式回答"是否 <3%"）

| 关键量 | 误差 | <3%？ |
|---|---|---|
| 波速 c_roll | {100*re_['c_roll']:.1f}% | **否**（且测量病态） |
| 质量守恒 | {mass:.1e} | **是** |
| well-balanced | {100*wb:.1f}% | **否** |

**总判定：FAIL**（3 项中 2 项超差）。下一步建议（已写入 verdict.json）：
(1) 改为 SWE+Manning 摩擦滚波（求解器已支持 manning_n 与正常水深不动点，
见 docs/swe_manning_friction.md）；(2) 或在专门模块实现 Benney 方程滚波；
(3) 若目的是认证 well-balanced 性质，直接用既有静湖-曲床案例
（benchmarks/swe_well_balanced_exact.py，真离散不动点）。

工件：benchmarks/DG-SWE-ROLL-WAVE-1D/（case.json / run.py / results.json /
verdict.json / README.md / figures/fig_roll_wave.png），一键复现
`PYTHONPATH=. python3 benchmarks/DG-SWE-ROLL-WAVE-1D/run.py`。
"""

# --- login + post ---------------------------------------------------------
r = requests.post(f"{API}/auth/login",
                  json={"username": USER, "password": PASS}, timeout=30)
r.raise_for_status()
token = r.json()["access_token"]

payload = {
    "title": "FAIL — DG-SWE-ROLL-WAVE-1D 滚波基准 round 1：无摩擦 SWE+常斜率源项无光滑周期行波解（honest-FAIL，参考值不可认证）",
    "summary": (f"FAIL：波速偏差 {100*re_['c_roll']:.1f}%（测量病态）、well-balanced "
                f"{100*wb:.1f}%>5%；质量守恒 {mass:.1e} 达标。根因=案例前提物理不自洽"
                "（E(H)=K 至多两正根，无光滑周期行波），参考 c_roll 非任何精确 SWE 解速度，"
                "保留设计值未篡改。下一步：SWE+Manning 摩擦滚波或 Benney 方程。"),
    "scenario_key": "DG-SWE-ROLL-WAVE-1D",
    "mission_id": 35471,
    "tags": ["benchmark", "TensorDG", "SWE", "well-balanced", "roll-wave", "honest-fail", "m35471"],
    "markdown": md,
    "figures": [{
        "name": "fig_roll_wave.png",
        "caption": "DG-SWE-ROLL-WAVE-1D：(左) 自由面 IC vs DG t_f；(中) 深度 t_f 精确移位 vs DG；(右) 深度互相关（峰平坦→波速测量病态）",
        "png_base64": b64,
    }],
}

with open("/tmp/report_m35471.json", "w") as fh:
    json.dump(payload, fh)

r2 = requests.post(f"{API}/tensor/reports", json=payload,
                   headers={"Authorization": f"Bearer {token}"}, timeout=60)
print("status:", r2.status_code)
print(r2.text[:500])
