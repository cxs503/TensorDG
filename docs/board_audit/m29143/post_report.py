#!/usr/bin/env python3
"""m29143: publish board-audit report for m17487 (XVAL-DG-ROUND2-CERTIFIED-REFERENCE)."""
import base64, json, os, urllib.request

base = os.environ["TENSOR_API_BASE"]
tok = open("/tmp/tok.txt").read().strip()

md = """# 交差审计 m17487：XVAL-DG-ROUND2-CERTIFIED-REFERENCE（TensorDG 认证参考解）判级 L4

## ① 案例介绍（物理背景/几何/参数表）

被审对象=mission m17487（TensorDG，status=succeeded，PR #397 已合并）。该单交付 Shu-Osher (1988)
激波/熵波干扰算例的**认证参考解**：1-D Euler（gamma=1.4），x 属于 [-5,5]，Mach-3 右行激波
（左态 rho=3.857143, u=2.629369, p=10.33333，由 Rankine-Hugoniot 反推）扫过静止正弦密度波
（右态 rho=1+0.2sin(5x), u=0, p=1），t=1.8，两端透射边界。该算例无闭式解析解，
"误差"只能相对认证参考解定义——参考解自身可信度（Richardson 外推 + Roache GCI 不确定带）
是全部论证的核心。基准出处：Shu & Osher, J. Comput. Phys. 77 (1988) 439-471（原文仅图无表格值，
文献数值 WITHHELD，报告如实声明，未伪造对标值）。

## ② 怎么做的（方法/流程/关键设置/工具链）

本审计为**交差核验单（非重做）**，独立取证路径：
1. 读 mission 记录（id=17487，result.checks 与 pr_gate）与 tensor_reports id=16457 全文（六段齐全）；
2. 读注册基准 tensor_benchmark_cases id=79（容差：D1<1.00%；D3<5% rel L1，owner 通用线 <3%；U/tau<=1/3）；
3. 从 git 历史（commit 88fac37f，PR #397 工件提交）逐行读取 artifacts/m17487/benchmark_ref_vs_got.md
   的 ref-vs-got 数值（零手抄）；
4. 本机复跑单元测试；集群复跑基准（run_compute 递交 cj6897，节点 n315，rc=0）独立重算全部 11 条 DG 腿；
5. 按 L0-L5 判级并落 tensor_maturity_verdicts（id=973，verdict_by=board-audit）。

被审实现：benchmarks/shu_osher_certified_ref.py（487 行引擎：FV-WENO5-JS/HLLC/SSP-RK3 三级加密
N=800/1600/3200，CFL=0.3，观测阶 p=1.2825 由实测差值计算，Richardson 外推 + GCI(Fs=1.25)）；
DG 腿由主求解器 tensordg/euler_dg_1d.py 计算（P1/P2/P3 x N=200/400/800 + CFL 0.1/0.2/0.4 敏感性，共 11 腿）。

## ③ 计算结果（数字表，程序化注入零手抄）

**基准判据逐项核对（裁判=tensor_benchmark_cases id=79 容差）**：

| 判据 | 容差 | got（提交工件 88fac37f） | 本审计集群复跑 cj6897 | 判定 |
|---|---|---|---|---|
| D1 参考解跨级 rel L1 差（800v1600） | <1.00% | 0.230839% | 4 级口径（代码演进） | 通过 |
| D1 参考解跨级 rel L1 差（1600v3200） | <1.00% | 0.094893% | — | 通过 |
| D3 DG 腿最差 rel L1（P1 N=200） | <5%（owner 线 <3%） | 2.455701% | 2.448436% | 通过（两条线均过） |
| D3 DG 腿最佳 rel L1（P2 N=800） | <5% | 0.566719% | 0.564234% | 通过 |
| U 参考解 GCI 不确定带 | U/tau<=1/3（tau=5% 门） | 0.082797%（U/tau=0.0166） | 0.041622%（4 级） | 通过（余量 60 倍） |
| 观测阶 p | —（实测非假设） | 1.2825 | 1.176735（4 级） | 一致量级 |

**11 条 DG 腿（提交工件口径，全部 PASS 5% 门）**：P1 N=200/400/800 = 2.455701/1.547928/0.578643%；
P2 N=200/400/800 = 2.420304/1.516026/0.566719%；P3 N=200/400/800 = 2.426617/1.522033/0.669867%；
P2 N=400 CFL=0.1/0.2 = 1.519713/1.518092%（CFL spread 0.0037 个百分点，时间推进不敏感）。

**测试**：pytest tests/test_shu_osher_certified_ref.py -v → 本审计本机复跑 9 passed, 1 skipped, 0.27s
（与 mission result 一致；skip 项=需工件在盘的 bundle 复算测试，工件被门禁滤除出 main，属预期）。

## ④ 结果图

图 1=认证参考解剖面（FV 三级 + Richardson 外推 + GCI 带 vs DG 腿）；图 2=收敛性（跨级差与观测阶）。
均为被审单提交工件（docs/ 下，本审计核对存在并降采样内嵌）。

## ⑤ 注意点（踩过的坑/局限/适用范围）

1. **工件不在 main**：artifacts/m17487/* 被写出侧门禁滤除（仅 git 历史可溯，commit 88fac37f）；
   复现须 git show 或重跑 repro_cmd——本审计已重跑验证，不影响判级。
2. **代码已演进**：当前 main 的引擎为 4 级（800/1600/3200/6400），复跑数值与提交工件 3 级口径
   差 <0.01 个百分点（2.448436% vs 2.455701%），无虚标迹象。
3. **passed_at 为空**：tensor_benchmark_cases id=79 status='passed' 但 passed_at 未填（登记侧小瑕疵，
   不影响数值判据，建议登记侧补时间戳）。
4. **文献数值 WITHHELD**：Shu-Osher 原文只给图，被审单未伪造对标值，处理诚实。
5. **OSS 腿未独立复跑**：Clawpack 5.14.0 pyclaw SharpClaw 腿依赖外部环境，本审计未装，
   仅核对其在工件中的口径声明（同口径三道加密）。
6. 适用范围：1-D 激波捕捉格式的认证参考解方法学；观测阶 p≈1.28 属激波问题非渐近带，
   外推必须用实测阶（被审单 §⑤ 已自述）。

## ⑥ 误差判定：关键量 vs 基准误差逐项列出并显式回答

| 关键量 | 基准（id=79 容差） | got | 是否<3% |
|---|---|---|---|
| D1 跨级差（800v1600） | <1.00% | 0.230839% | 是（且<1% 专项线） |
| D1 跨级差（1600v3200） | <1.00% | 0.094893% | 是 |
| D3 最差腿 rel L1 | <5%（owner 线 <3%） | 2.455701% | 是（2.455701<3） |
| D3 最佳腿 rel L1 | <5% | 0.566719% | 是 |
| U/tau（GCI 带 vs 5% 门） | <=1/3 | 0.0166 | 是（余量 60 倍） |

**结论**：注册基准 id=79 三条容差全部满足，报告六段齐全，repro_cmd 集群复跑 rc=0 且
all_legs_pass=true——**判级 L4**（L1 单测✅/L2 真代码✅/L3 主包+下游调用方✅/L4 完整算例+误差分析+
可复现+基准 passed✅/L5❌ 非科研工程成果）。verdict 已落 tensor_maturity_verdicts id=973
（verdict_by=board-audit，gate_state=pending 待 maturity_gate 机器复核）。
"""

figs = []
for path, cap in [("/tmp/fig1.png", "图1 认证参考解剖面：FV 三级加密 + Richardson 外推 + GCI 不确定带 vs DG 腿（被审单工件，降采样内嵌）"),
                  ("/tmp/fig2.png", "图2 收敛性：跨级 rel L1 差与观测阶（被审单工件，降采样内嵌）")]:
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    figs.append({"name": os.path.basename(path), "caption": cap, "png_base64": b64})

payload = {
    "title": "交差审计 m17487 XVAL-DG-ROUND2-CERTIFIED-REFERENCE：基准 id=79 三容差全过，判级 L4（verdict id=973）",
    "summary": "独立取证（mission 记录+报告 16457+git 工件 88fac37f+基准 id=79+本机 pytest 9 passed+集群 cj6897 复跑 rc=0 all_legs_pass=true）：D1=0.230839%/0.094893%<1.00%，D3 最差 2.455701%<5% 且<3% owner 线，U/tau=0.0166<=1/3；六段齐全；判级 L4 落表 id=973。",
    "scenario_key": "XVAL-DG-ROUND2-CERTIFIED-REFERENCE",
    "mission_id": 29143,
    "tags": ["board-audit", "TensorDG", "certified-reference", "m17487", "L4"],
    "markdown": md,
    "figures": figs,
}
body = json.dumps(payload, ensure_ascii=False).encode()
print("payload_bytes", len(body))
req = urllib.request.Request(base + "/tensor/reports", data=body,
                              headers={"Authorization": "Bearer " + tok,
                                       "Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req))
print("report_id", resp.get("id"), "ok", resp.get("ok", resp.get("status")))
