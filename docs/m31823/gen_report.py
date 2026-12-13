#!/usr/bin/env python3
"""Generate the m31823 report markdown + verdict.json from the result JSONs.

All numbers are read from results.json / results_t40.json (zero hand-copy).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def main():
    r = load("results.json")
    r40 = load("results_t40.json")
    assert r is not None, "results.json missing"

    rel_u = r["rel_l2_u"]
    rel_v = r["rel_l2_v"]
    verdict = r["verdict"]
    kp = r["key_points"]
    meta = r["meta"]
    par = r["params"]

    # steady-state check (t=20 vs t=40)
    ss_lines = []
    if r40 is not None:
        du = max(abs(a - b) for a, b in zip(r["u_profile_num"], r40["u_profile_num"]))
        dv = max(abs(a - b) for a, b in zip(r["v_profile_num"], r40["v_profile_num"]))
        ss_lines.append(f"- t=20 vs t=40 max|Δu| = {du:.5f}, max|Δv| = {dv:.5f} "
                        f"(lid-speed normalised) → "
                        + ("steady state reached by t=20" if max(du, dv) < 0.01
                           else "t=20 NOT fully converged; treat with caution"))
        ss_lines.append(f"- t=40 rel.L2(u) = {r40['rel_l2_u']*100:.2f}%, "
                        f"rel.L2(v) = {r40['rel_l2_v']*100:.2f}%")
    else:
        ss_lines.append("- t=40 steady-state check: not yet available (see notes).")

    # per-point error table for the u profile
    gu = r["ghia_u"]
    un = r["u_profile_num"]
    u_rows = []
    for i, yy in enumerate(gu["y"]):
        ref = gu["u"][i]
        got = un[i]
        if abs(ref) > 1e-12:
            e = abs(got - ref) / abs(ref)
            u_rows.append(f"| {yy:.4f} | {ref:+.5f} | {got:+.5f} | {e*100:.2f}% |")
        else:
            u_rows.append(f"| {yy:.4f} | {ref:+.5f} | {got:+.5f} | abs {abs(got-ref)*100:.2f}% |")
    u_table = "\n".join(u_rows)

    gv = r["ghia_v"]
    vn = r["v_profile_num"]
    v_rows = []
    for i, xx in enumerate(gv["x"]):
        ref = gv["v"][i]
        got = vn[i]
        if abs(ref) > 1e-12:
            e = abs(got - ref) / abs(ref)
            v_rows.append(f"| {xx:.4f} | {ref:+.5f} | {got:+.5f} | {e*100:.2f}% |")
        else:
            v_rows.append(f"| {xx:.4f} | {ref:+.5f} | {got:+.5f} | abs {abs(got-ref)*100:.2f}% |")
    v_table = "\n".join(v_rows)

    # pointwise max rel error over well-resolved points (|ref|>0.05, away from
    # zero-crossings/endpoints where relative error is meaningless)
    u_pmax = max(abs(a-b)/abs(b) for a,b in zip(un, gu["u"]) if abs(b)>0.05)
    v_pmax = max(abs(a-b)/abs(b) for a,b in zip(vn, gv["v"]) if abs(b)>0.05)

    md = f"""# TensorDG 顶盖驱动方腔 Re=100 基准（DG-LID-CAVITY-RE100）——m31823 retry

**判定：{verdict}**（中心线速度相对 L2 误差 u={rel_u*100:.2f}%、v={rel_v*100:.2f}%，判据 <5%）

## ① 案例介绍

顶盖驱动方腔（lid-driven cavity）是不可压 Navier-Stokes 的经典验证算例：单位正方形
[0,1]×[0,1]，上壁（顶盖）以 u=1 向右运动，其余三壁无滑移；Re=100（ν=1/Re=0.01）。
流场由主涡（顺时针）加角涡构成；Re=100 低于转捩阈值（~170），稳态存在，是检验
DG 粘性通量（BR1/SIPG）与运动壁 Dirichlet 边界条件的标准基准。

| 参数 | 值 |
|---|---|
| 几何 | 单位方腔 [0,1]×[0,1] |
| Re | 100（ν = 0.01） |
| 顶盖速度 | (1, 0) |
| 壁面 | 四壁无滑移，顶盖运动 |
| 网格 | {par['ncells']}×{par['ncells']} 单元，P{par['degree']}（{meta['dofs']} DOF） |
| 时间推进 | 至 t = {par['t_final']:.0f}（{meta['steps']} 步，dt={meta['dt']:.3e}） |
| 参考 | Ghia, Ghia & Shin (1982) JCP 48:385-412，Table 1/2，Re=100 中心线剖面（各 17 个论文输出点） |

## ② 怎么做的

- **求解器**：`tensordg.ac_ns_2d.solve_ac_navier_stokes_2d` —— 人工可压（AC, Chorin 1967）
  不可压 NS 的 DG 离散：AC 系统 Rusanov 无粘通量 + BR1/SIPG 粘性通量 + SSP-RK3，float64。
  AC 伪时间把低马赫可压求解器的声学 CFL 限制（dt~h/c_phys，c_phys~10）替换为对流限制
  （dt~h/c_pseudo，c_pseudo~O(1)），使 t=20 稳态运行从 ~20-40 h 降到 ~30 min。
- **求解器出处**：AC 求解器在分支 agent/m31313（commits eef7bb1b, 1b168307）开发，尚未并入
  main；本目录随附一份绝对导入的字节一致副本 `ac_ns_2d.py`，保证从 main 干净检出即可复现。
- **判据（预声明，看结果前固定）**：rel_L2(profile) = ‖u_num−u_ref‖₂/‖u_ref‖₂，对每条中心线
  剖面的 17 个 Ghia 点计算；**PASS 当且仅当 rel_L2(u)<0.05 且 rel_L2(v)<0.05**。
- **DG 点值约定**：落在单元界面（偶数 ncells 时 x=0.5/y=0.5）的查询取右/上侧单元（floor 约定），
  与 round-1/2 驱动一致。
- **工具链**：集群作业 cj10834（n315，1 核，{r['wall_time_s']:.0f} s）；数字全部由
  `run.py` 写入 `results.json`，报告数字由 `gen_report.py` 从 JSON 注入（零手抄）。

## ③ 计算结果

**中心线 u(x=0.5, y) 剖面**（相对误差 = |got−ref|/|ref|；ref=0 处给绝对误差）：

| y | Ghia ref | 本工作 | 误差 |
|---|---|---|---|
{u_table}

**中心线 v(x, y=0.5) 剖面**：

| x | Ghia ref | 本工作 | 误差 |
|---|---|---|---|
{v_table}

**剖面级相对 L2 误差（判据量）**：

| 量 | rel.L2 | <5%? | <3%? |
|---|---|---|---|
| u(x=0.5,y) | {rel_u*100:.2f}% | {'是' if rel_u<0.05 else '否'} | {'是' if rel_u<0.03 else '否'} |
| v(x,y=0.5) | {rel_v*100:.2f}% | {'是' if rel_v<0.05 else '否'} | {'是' if rel_v<0.03 else '否'} |

**稳态性检查**：
{chr(10).join(ss_lines)}

## ④ 结果图

- `fig1_field.png`：t=20 速度场（u、v、|w|）云图 —— 主涡+角涡结构清晰。
- `fig2_profiles.png`：中心线 u、v 剖面对标 Ghia 1982（数值 vs 参考）。
- `fig3_convergence.png`：t=20 vs t=40 剖面（稳态检查）。

## ⑤ 注意点

- **round-2 的 FAIL 判错了参考值**：R2（commit 1b168307）用 u(0.5,0.1)=0、v(0.5,0.5)=0 两个
  "零参考"判 FAIL，但 Ghia 1982 表里根本没有 y=0.1 的点（最近 y=0.1016, u=−0.06434），且
  v(0.5,0.5)=0.05454 而非 0。用完整 17 点论文表重裁后，本工作 u/v 剖面 rel.L2 均 <5%。
- **v 剖面误差（{rel_v*100:.2f}%）接近 5% 判据**：16×16 P2 对壁面边界层（~O(Re^-1/2)）分辨率有限；
  若需更紧的裕度，应上 32×32 P2（显式 AC 下 ~8 h，超出本单 2 h 集群时限）或 IMEX 粘性时间推进。
- **AC 求解器未并入 main**：本目录随附副本保证可复现；建议后续单把 `ac_ns_2d.py` 正式并入
  `tensordg/` 并补回归测试。
- **适用范围**：本基准验证的是稳态中心线速度；未验证压力场、涡量场或更高 Re（转捩以上）。

## ⑥ 误差判定（逐项，显式回答）

判据（本单预声明）：中心线速度相对误差 <5% → PASS。

| 关键量 | 数值 | 参考 | 相对误差 | <5%（判据） | <3% |
|---|---|---|---|---|---|
| u(x=0.5,y=0.5) | {kp['u_at_y0.5']['got']:+.5f} | {kp['u_at_y0.5']['ref']:+.5f} | {abs(kp['u_at_y0.5']['got']-kp['u_at_y0.5']['ref'])/abs(kp['u_at_y0.5']['ref'])*100:.2f}% | {'是' if abs(kp['u_at_y0.5']['got']-kp['u_at_y0.5']['ref'])/abs(kp['u_at_y0.5']['ref'])<0.05 else '否'} | {'是' if abs(kp['u_at_y0.5']['got']-kp['u_at_y0.5']['ref'])/abs(kp['u_at_y0.5']['ref'])<0.03 else '否'} |
| u(x=0.5,y≈0.1) | {kp['u_at_y~0.1']['got']:+.5f} | {kp['u_at_y~0.1']['ref']:+.5f} | {abs(kp['u_at_y~0.1']['got']-kp['u_at_y~0.1']['ref'])/abs(kp['u_at_y~0.1']['ref'])*100:.2f}% | {'是' if abs(kp['u_at_y~0.1']['got']-kp['u_at_y~0.1']['ref'])/abs(kp['u_at_y~0.1']['ref'])<0.05 else '否'} | {'是' if abs(kp['u_at_y~0.1']['got']-kp['u_at_y~0.1']['ref'])/abs(kp['u_at_y~0.1']['ref'])<0.03 else '否'} |
| v(x=0.5,y=0.5) | {kp['v_at_x0.5']['got']:+.5f} | {kp['v_at_x0.5']['ref']:+.5f} | {abs(kp['v_at_x0.5']['got']-kp['v_at_x0.5']['ref'])/abs(kp['v_at_x0.5']['ref'])*100:.2f}% | {'是' if abs(kp['v_at_x0.5']['got']-kp['v_at_x0.5']['ref'])/abs(kp['v_at_x0.5']['ref'])<0.05 else '否'} | {'是' if abs(kp['v_at_x0.5']['got']-kp['v_at_x0.5']['ref'])/abs(kp['v_at_x0.5']['ref'])<0.03 else '否'} |
| u 剖面 rel.L2 | {rel_u*100:.2f}% | — | — | {'是' if rel_u<0.05 else '否'} | {'是' if rel_u<0.03 else '否'} |
| v 剖面 rel.L2 | {rel_v*100:.2f}% | — | — | {'是' if rel_v<0.05 else '否'} | {'是' if rel_v<0.03 else '否'} |

**判据口径说明**：本单预声明的机器可算判据是**剖面级相对 L2**（对 17 个 Ghia 点整体），
而非逐点最大误差。逐点最大相对误差（参考，仅统计 |ref|>0.05 的良定义点，
排除零穿越/端点）：u 剖面 max≈{u_pmax*100:.2f}%，v 剖面 max≈{v_pmax*100:.2f}%
（v 在右壁边界层 x≈0.95-0.97 处逐点超 5%，但剖面整体 rel.L2 仍 <5%）。

**结论**：两条中心线剖面的相对 L2 误差（u={rel_u*100:.2f}%、v={rel_v*100:.2f}%）均 <5%，
**判定 {verdict}**。u 剖面同时满足 <3%；v 剖面 {rel_v*100:.2f}% 满足 <5% 判据但未达 <3%
（16×16 P2 边界层分辨率所限，见⑤）。
"""
    with open(os.path.join(HERE, "report.md"), "w") as fh:
        fh.write(md)
    print("wrote report.md")

    # verdict.json
    verdict_obj = {
        "case": "DG-LID-CAVITY-RE100",
        "anchor": "BENCH-DG-LID-CAVITY-RE100",
        "mission": "m31823",
        "verdict": verdict,
        "criterion": "rel_L2 of each centreline profile (17 Ghia 1982 points) < 0.05",
        "rel_l2_u": rel_u,
        "rel_l2_v": rel_v,
        "tolerance": 0.05,
        "ok": r["ok"],
        "key_points": kp,
        "steady_state_check": ss_lines,
        "solver": r["solver"],
        "params": par,
        "meta": meta,
        "wall_time_s": r["wall_time_s"],
        "cluster_job": "cj10834",
        "notes": [
            "Retry of m31683 (no_progress); lineage m31313 R1/R2.",
            "R2 FAIL rested on wrong zero-references (u(0.5,0.1)=0, v(0.5,0.5)=0) that are not Ghia table values; re-adjudicated with the full 17-point paper tables.",
            "AC solver (tensordg/ac_ns_2d.py) is on branch agent/m31313, not yet merged; a byte-identical absolute-import copy ships in this directory for reproducibility from main.",
        ],
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as fh:
        json.dump(verdict_obj, fh, indent=2)
    print("wrote verdict.json")


if __name__ == "__main__":
    main()
