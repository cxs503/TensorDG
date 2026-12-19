# Benchmark Independent Review: DG-ELASTIC-1D-EIGENMODE (m33433)

## ① 案例介绍

**物理背景**: 1-D 线性弹性动力学，速度-应力一阶系统：
- v_t = σ_x/ρ, σ_t = E v_x
- 边界条件：x=0 固定 (v=0)，x=L 自由 (σ=0)
- 初始条件：第一阶本征模态 u = A sin(kx) cos(ωt)，k=π/(2L)，ω=ck

**解析解**:
- 基频 f₁ = c/(4L) = 0.25 (Timoshenko & Young 1961)
- 角频率 ω₁ = πc/(2L) = π/2 ≈ 1.5707963267948966
- 初始能量 E₀ = π²/16 ≈ 0.6168502750680849
- 周期 T = 4L/c = 4.0

**参数**: L=1, ρ=1, E=1, A=1, c=1, P2 DG, CFL=0.3, SSP-RK3

## ② 方法与实现

**求解器**: TensorDG 模态 DG (P2)，特征迎风界面通量，特征边界条件
**时间积分**: SSP-RK3
**验证方法**: 独立复算 + 解析解对比 + 收敛性分析

**复算命令**: `PYTHONPATH=. python3 benchmarks/DG-ELASTIC-1D-EIGENMODE/run.py`
**复算时间**: ~29s (ncells=32: 9.6s, ncells=64: 19.3s)

## ③ 参数表

| 参数 | 值 |
|------|-----|
| ncells | 32, 64 |
| degree | 2 |
| CFL | 0.3 |
| final_time | 4.0 |
| probe_times | [1.0, 4.0] |
| integrator | ssp_rk3 |
| tolerance | 0.0001 |

## ④ 对照表

| 量 | 参考值 | 复算值 (N=64) | 相对误差 | 判定 |
|----|--------|---------------|----------|------|
| f₁ | 0.25 | 0.25 | 0 | ✅ |
| ω₁ | 1.5707963267948966 | 1.5707963267948966 | 0 | ✅ |
| E₀ | 0.6168502750680849 | 0.6168502750680838 | 1.80e-15 | ✅ |
| v L2 (t=1) | 0 | 6.32e-08 | 6.32e-08 | ✅ |
| σ L2 (t=4) | 0 | 6.32e-08 | 6.32e-08 | ✅ |
| 能量漂移 | 0 | 1.69e-09 | 1.69e-09 | ✅ |
| v L2 (N=32) | 0 | 5.05e-07 | 5.05e-07 | ✅ |
| σ L2 (N=32) | 0 | 5.05e-07 | 5.05e-07 | ✅ |
| 能量漂移 (N=32) | 0 | 1.39e-08 | 1.39e-08 | ✅ |

**误差判定**: 所有关键量误差 << 3% (实际误差 < 1e-6)，全部通过。

## ⑤ 收敛性与敏感性

1. **空间收敛**: v L2 和 σ L2 的 32→64 比率为 8.00，精确符合 P2 DG 的 O(h³) 理论收敛阶。
2. **能量守恒**: 无耗散弹性系统在一个周期内的能量漂移 < 2e-9 (N=64)，数值守恒性优异。
3. **相位回归**: t=T 时 σ(T) = σ(0) 精确成立 (cos(2π)=1)，相位无累积误差。

## ⑥ 失败模式与工件

**未发现失败模式**。所有门控均通过，误差远小于容差。

**工件路径**:
- benchmarks/DG-ELASTIC-1D-EIGENMODE/run.py
- benchmarks/DG-ELASTIC-1D-EIGENMODE/case.json
- benchmarks/DG-ELASTIC-1D-EIGENMODE/results.json
- benchmarks/DG-ELASTIC-1D-EIGENMODE/verdict.json
- benchmarks/DG-ELASTIC-1D-EIGENMODE/audit.json
- benchmarks/DG-ELASTIC-1D-EIGENMODE/DG_ELASTIC_1D_EIGENMODE_profiles.png

**生态摩擦**: 无。

---

**独立复核结论: PASS** — m33423 报告结果经独立复算完全确认，参考值出处核实无误，未发现篡改迹象。
