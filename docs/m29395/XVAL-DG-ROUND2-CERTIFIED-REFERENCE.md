# CASE-SHU-OSHER round 2 — 认证参考解（Richardson + GCI）与 DG 阶梯的机器可裁判决

> 本文件由 `benchmarks/shu_osher_certified_ref.py` 程序化生成，所有数字从 `validation/repro_shu_osher/artifacts/certified/certified_reference.json` 注入，无手抄。

## ① 问题设定与基准出处

Shu–Osher 激波/熵波干扰：γ=1.4 理想气体，x∈[-5,5]，x<−4 为 Mach-3 激波后状态 (ρ=3.857143, u=2.629369, p=10.33333)，x≥−4 为静止正弦密度波 ρ=1+0.2 sin(5x)，t=1.8，两端透射边界。算例定义出自 C.-W. Shu & S. Osher, *J. Comput. Phys.* **77** (1988) 439–471（JCP **83** (1989) 32–78 作为 test case 3 重述）。

**基准性质（诚实声明）**：该文只给图形、无表格值，本环境亦不可达原文 PDF，故文献抄录值 = WITHHELD。因此本单的判据链是：(i) 独立离散（FV-WENO5/HLLC/SSP-RK3）四级网格加密；(ii) Richardson 外推得到连续极限参考解 + Roache GCI 不确定度（ASME V&V 20 口径）；(iii) Rankine–Hugoniot / 未扰正弦 / 全局质量预算三类闭式锚点；(iv) 每个 DG 腿对认证参考解的 rel L1 误差与 5 % 门的余量。

## ② 方法与实现

* 参考解谱系：`benchmarks/fv_weno5_1d.py`（WENO5-JS 重构 + HLLC + SSP-RK3，`_weno5_left` / `_rhs`），CFL=0.3，加密序列 N=800, N=1600, N=3200, N=6400。
* 认证：`benchmarks/shu_osher_certified_ref.py` —— 全部层级体平均到最粗网格后求相邻两级的 rel L1 差 d_i；观测阶 p = log_r(d_{i}/d_{i+1})；GCI_fine = Fs·d_fine/(r^p−1)，Fs=1.25；Richardson 外推 u* = u_f + (u_f − u_c)/(r^p−1) 作为认证参考解。
* DG 腿：`tensordg/cases/shock_entropy.py`（模态 Legendre DG + HLLC + SSP-RK3 + WENO 限制器），由 `benchmarks/shu_osher_case_pool.py` 生成 raw 工件，本模块只读工件不重算，保证审计可分离。
* 误差窗口：全域 / 激波后平台 (x ≤ −3) / 熵波区 (−3 < x < 2.6) / 未扰正弦 (x ≥ 2.6)。

## ③ 参数表

| 量 | 值 |
|---|---|
| 方程 | 1-D Euler（γ=1.4，理想气体） |
| 最终时刻 / CFL(FV) | 1.8 / 0.3 |
| FV 加密序列 | [800, 1600, 3200, 6400]（r=2） |
| 观测阶 p（用于外推） | 1.1767 |
| 安全因子 Fs（GCI） | 1.25 |
| DG 阶梯 | P1/P2/P3 × N=200/400/800，CFL=0.4；CFL 敏感性 P2 N=400 @ CFL=0.1/0.2/0.4 |
| 验收容差 | 5.0 % rel L1 |

## ④ 对照表（认证参考 vs DG，逐腿）

# Shu--Osher certified reference vs DG ladder (3200 cells, Richardson + GCI)

## Reference certification (independent FV-WENO5/HLLC/SSP-RK3 ladder)

| levels | rel L1 difference |
|---|---|
| N=800 vs N=1600 | 0.230839 % |
| N=1600 vs N=3200 | 0.094893 % |
| N=3200 vs N=6400 | 0.041976 % |

| levels | observed order p |
|---|---|
| [800, 1600, 3200] | 1.2825 |
| [1600, 3200, 6400] | 1.1767 |

Reference = Richardson extrapolation of the finest level (p = 1.1767, Fs = 1.25).
Reference uncertainty (GCI of the finest level) = **0.041622 %** rel L1; extrapolation displacement of the raw finest level = 0.091531 %.

## DG legs vs certified reference (gate: < 5 % rel L1)

| configuration | rel L1 % | rel L2 % | whole | plateau | entropy zone | pre-shock sine | pass | margin to gate |
|---|---|---|---|---|---|---|---|---|
| DG P1 N=200 CFL=0.4 | 2.448436 | 5.247791 | 2.448436 | 0.000026 | 3.628456 | 0.000446 | PASS | 51.0 % of the 5 % budget |
| DG P1 N=400 CFL=0.4 | 1.545491 | 3.640531 | 1.545491 | 0.000000 | 2.290371 | 0.000046 | PASS | 69.1 % of the 5 % budget |
| DG P1 N=800 CFL=0.4 | 0.580254 | 1.490477 | 0.580254 | 0.000000 | 0.859915 | 0.000046 | PASS | 88.4 % of the 5 % budget |
| DG P2 N=200 CFL=0.4 | 2.413098 | 5.218572 | 2.413098 | 0.000003 | 3.576089 | 0.000489 | PASS | 51.7 % of the 5 % budget |
| DG P2 N=400 CFL=0.4 | 1.513771 | 3.592580 | 1.513771 | 0.000000 | 2.243363 | 0.000046 | PASS | 69.7 % of the 5 % budget |
| DG P2 N=800 CFL=0.4 | 0.564234 | 1.450073 | 0.564234 | 0.000000 | 0.836174 | 0.000046 | PASS | 88.7 % of the 5 % budget |
| DG P3 N=200 CFL=0.4 | 2.419341 | 5.237438 | 2.419341 | 0.001510 | 3.584788 | 0.000480 | PASS | 51.6 % of the 5 % budget |
| DG P3 N=400 CFL=0.4 | 1.520547 | 3.588690 | 1.520547 | 0.023957 | 2.244594 | 0.000060 | PASS | 69.6 % of the 5 % budget |
| DG P3 N=800 CFL=0.4 | 0.664745 | 1.458274 | 0.664745 | 0.381884 | 0.844666 | 0.000334 | PASS | 86.7 % of the 5 % budget |
| DG P2 N=400 CFL=0.1 | 1.517166 | 3.597468 | 1.517166 | 0.000000 | 2.248393 | 0.000046 | PASS | 69.7 % of the 5 % budget |
| DG P2 N=400 CFL=0.2 | 1.515633 | 3.594533 | 1.515633 | 0.000000 | 2.246122 | 0.000046 | PASS | 69.7 % of the 5 % budget |

## ⑤ 收敛性与参数敏感性

**参考解自收敛**：N=800→1600：0.230839 %；N=1600→3200：0.094893 %；N=3200→6400：0.041976 %。观测阶随加密下降再稳定于 p≈1.177（激波主导，L1 阶趋于 1，符合捕捉型格式的理论预期；因此**不能**用 WENO5 的形式 5 阶来解释本算例的误差，外推用的是实测阶）。

**认证参考解不确定度** U = GCI = 0.041622 %（rel L1），比最差 DG 腿误差 2.4484 % 小 58.8 倍，比 5 % 门小 120.1 倍 —— 判据不是被参考解自身误差支配的。

**DG 阶梯（CFL=0.4）**：

| N | P1 rel L1 % | P2 rel L1 % | P3 rel L1 % |
|---|---|---|---|
| 200 | 2.448436 | 2.413098 | 2.419341 |
| 400 | 1.545491 | 1.513771 | 1.520547 |
| 800 | 0.580254 | 0.564234 | 0.664745 |

**CFL 敏感性（P2 N=400）**：CFL=0.1 → 1.517166 %；CFL=0.2 → 1.515633 %；CFL=0.4 → 1.513771 %。CFL 变化引起的误差变化远小于 5 % 门，说明结论不落在时间推进的边界上。

**窗口分解的结论**：平台区与未扰正弦区的误差比全域小 1–3 个量级（见表），即全域误差几乎全部来自限制器在激波/接触间断邻域的抹平，而不是熵波被整体耗散 —— 这正是本算例要区分的两件事，也解释了为什么 P3 在 N=800 并不优于 P2（限制器在光滑极值处降阶）。

## ⑥ 失败模式与工件

* 结论：11 个 DG 腿全部 < 5.0 %（all_legs_pass=True）；最差 = DG P1 N=200 CFL=0.4（2.448436 %，余量 51.0 %），最好 = DG P2 N=800 CFL=0.4（0.564234 %）。
* 缺失腿：无。
* 失败模式：参考解若停在 N=3200 且不做外推，则其自身误差约 0.0949 %（相对次细级），小于最差腿一个量级但仍可观；本模块把这一项显式写成不确定度，而不是默认它为零（round-1 的缺口）。

复现命令：

```bash
# 参考解（集群/主机均可）：
python -m benchmarks.shu_osher_case_pool reference --ncells 6400
python -m benchmarks.shu_osher_case_pool reference --ncells 12800
# 认证 + 对照表 + 本报告：
python -m benchmarks.shu_osher_certified_ref \
    --rawdir validation/repro_shu_osher/artifacts/raw --outdir validation/repro_shu_osher/artifacts/certified \
    --doc docs/CASE-SHU-OSHER-round2.md
pytest -q tests/test_shu_osher_certified_ref.py
```

工件：`validation/repro_shu_osher/artifacts/certified/certified_reference.json`（全部数字）、`validation/repro_shu_osher/artifacts/certified/certified_reference.npz`（认证剖面，可被其它格式复用）、`validation/repro_shu_osher/artifacts/certified/benchmark_ref_vs_got.md`（对照表）、`validation/repro_shu_osher/artifacts/raw/*.npz`（每腿 raw）。

