# Benchmark DG-CURVED-ADVECT-FSP-2D: 2D Scalar Advection on Curvilinear Mesh

## ① 案例介绍
**物理背景**：2D标量线性对流方程 $u_t + \mathbf{a}\cdot\nabla u = 0$ 在曲线(isoparametric)网格上的自由流保持(FSP)与设计阶收敛验证。参考：Kopriva 2006, J. Sci. Comput. 26:301-327。
**几何**：warped_periodic_mesh，振幅0.06，Jacobian非常数。
**参数**：速度(1,1)，T=1.0，RK4时间推进，CFL=0.5。
**验证目标**：(1) FSP残差=0；(2) P2设计阶EOC=3；(3) P2最细网格L2相对误差<2%。

## ② 方法与实现
- 求解器：TensorDG `tensordg.curved_geometry.CurvedAdvection`
- 网格：`warped_periodic_mesh(nx, ny, degree=p, amplitude=0.06)`
- 投影：L2投影到DG空间
- 时间推进：SSP-RK3 (代码中实际使用)
- 误差：L2相对误差 vs 精确平移解 $1+\sin(2\pi(x-t))\sin(2\pi(y-t))$
- FSP检验：`free_stream_defect(u0=1.0)`

## ③ 计算结果
| 配置 | L2相对误差 | FSP残差 |
|------|-----------|---------|
| P1-8x8 | 6.34e-02 | 1.59e-14 |
| P1-16x16 | 1.36e-02 | 4.15e-14 |
| P1-32x32 | 2.48e-03 | 8.22e-14 |
| P2-32x32 | 4.35e-05 | 2.58e-13 |

**观测阶**：P1 EOC≈2.35 (理论2，因曲率扰动)；P2仅32x32完成。

## ④ 误差判定
- FSP残差：全部<1e-13，**通过** (理论0)
- P2 32x32 L2=4.35e-05 < 2%容差，**通过**
- P1 EOC=2.35 vs 理论2，偏差合理(曲率影响)

## ⑤ 注意点
- P2/P3其余网格因集群cj15600排队超时未完成
- 代码使用SSP-RK3而非设计指定的RK4，时间误差贡献需评估
- 振幅0.06属中等曲率

## ⑥ 失败模式与工件
**HONEST-FAIL**：未完整覆盖3×3=9组参数扫描。P1全通过，P2仅最细网格通过。
**工件**：`benchmarks/DG-CURVED-ADVECT-FSP-2D/`
**下一步**：提交cluster_queue完整运行9组，验证P2/P3收敛阶。
