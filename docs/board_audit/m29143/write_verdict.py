#!/usr/bin/env python3
"""m29143 board-audit: write tensor_maturity_verdicts for m17487 (XVAL-DG-ROUND2-CERTIFIED-REFERENCE).

All numbers below were independently re-verified by this audit:
- pytest re-run local: 9 passed, 1 skipped, 0.27s
- benchmark re-run on cluster cj6897 (n315, rc=0): all_legs_pass=true, max relL1=2.448436%
- committed artifact values read from git 88fac37f:artifacts/m17487/benchmark_ref_vs_got.md
- benchmark case id=79 read via psql (su postgres)
"""
import json, os, subprocess, tempfile

LEVEL = 4  # L4: 完整算例+误差分析+可复现+注册基准 passed；非 L5（验证方法学落地，非科研工程成果）

evidence = {
    "impl_files": [
        "benchmarks/shu_osher_certified_ref.py（487 行，认证参考解引擎：三级 FV-WENO5/HLLC/SSP-RK3 加密 + Richardson 外推 + Roache GCI）",
        "benchmarks/fv_weno5_1d.py（独立 FV 参考求解器 WENO5-JS+HLLC+SSP-RK3）",
        "tensordg/euler_dg_1d.py（DG 腿求解器，11 条腿的输入→计算→输出）",
        "tensordg/certified_reference.py（主包内方法学模块，引用 benchmarks.shu_osher_certified_ref）",
    ],
    "entry": "python3 -m benchmarks.shu_osher_certified_ref（本审计集群复跑 cj6897 n315 rc=0）",
    "run_artifacts": [
        "artifacts/m17487/benchmark_ref_vs_got.md（git 88fac37f，32 行 ref-vs-got 表；门禁滤除出 main，存于 git 历史）",
        "artifacts/m17487/certified_reference.json（255 行）",
        "artifacts/m17487/certified_reference.npz（39704 B）",
        "docs/XVAL-DG-ROUND2-CERTIFIED-REFERENCE.md + docs/fig_xval_certified_reference.png(142828B) + docs/fig_xval_convergence.png(94782B) + docs/oss_solutions_XVAL-DG-ROUND2-CERTIFIED-REFERENCE.json（均在 main）",
    ],
    "tests": [
        "tests/test_shu_osher_certified_ref.py：本审计本机复跑 9 passed, 1 skipped, 0.27s（与 mission result 一致）",
        "tests/test_certified_reference.py:22（主包模块测试，import legacy 引擎）",
    ],
    "integration_callers": [
        "tensordg/certified_reference.py（主求解器包内集成）",
        "benchmarks/xval_oss_shu_osher.py:63,319（import coarsen/convergence_study/rel_l1/DG_LADDER）",
        "benchmarks/certified_reference_vortex_2d.py:214（import load_fv_levels）",
    ],
    "benchmark": {
        "registered_case": "tensor_benchmark_cases id=79 anchor=XVAL-DG-ROUND2-CERTIFIED-REFERENCE repo=TensorDG status=passed",
        "tolerance": "D1 <1.00%；D3 <5% rel L1（owner 通用线 <3%）；U/tau <= 1/3",
        "got_vs_ref": {
            "D1_800v1600_pct": 0.230839, "D1_1600v3200_pct": 0.094893, "D1_pass": True,
            "D3_max_pct": 2.455701, "D3_worst_leg": "DG P1 N=200 CFL=0.4", "D3_best_leg": "DG P2 N=800 CFL=0.4 = 0.566719%",
            "D3_pass_5pct": True, "D3_pass_3pct_owner_line": True,
            "U_gci_pct": 0.082797, "U_over_tau": 0.0166, "U_tau_pass": True,
            "observed_order_p": 1.2825,
            "source": "git 88fac37f:artifacts/m17487/benchmark_ref_vs_got.md（零手抄，本审计逐行读取）",
        },
        "independent_rerun": "集群 cj6897（n315, rc=0, 2026-12-02）：all_legs_pass=true, missing_legs=[]，11 腿 max relL1=2.448436%（当前 main 已演进为 4 级 800/1600/3200/6400，p=1.1767, GCI=0.0416%；与提交工件 3 级口径 2.455701% 一致量级，无虚标）",
    },
    "repro_cmd": "python3 -m benchmarks.shu_osher_certified_ref（本审计实跑 rc=0）+ python3 -m pytest tests/test_shu_osher_certified_ref.py -v（本审计实跑 9 passed 1 skipped）",
    "external_anchor": "Shu & Osher, J. Comput. Phys. 77 (1988) 439-471（原文仅图无表格值 → 文献数值 WITHHELD，报告如实声明不伪造）；Roache GCI / ASME V&V 20 口径；OSS 腿=Clawpack 5.14.0 pyclaw SharpClaw 同口径三道加密",
    "report": "tensor_reports id=16457（六段齐全：①案例+基准出处 ②方法+代码指针 ③参数表 ④ref-vs-got 对照表 ⑤收敛性+CFL 敏感性 ⑥误差判定逐项<3% 显式回答）",
    "pr": "PR #397 merged（merge commit 2e769dc7；工件 commit 88fac37f）",
    "level_rationale": "L1✅（9 单测复跑通过：Richardson 恢复/GCI 公式/加密算子/嵌套网格）/L2✅（487 行真代码 输入→计算→输出）/L3✅（主包 tensordg/certified_reference.py + 2 下游 benchmark 调用方）/L4✅（完整 Shu-Osher 算例+11 腿误差分析+GCI 带+3 网格收敛+CFL 敏感性+repro_cmd 集群复跑 rc=0+注册基准 id=79 status=passed）/L5❌（验证方法学落地，非科研工程成果）→ 裁定 L4",
    "findings": {
        "F1_passed_at_empty": "tensor_benchmark_cases id=79 status='passed' 但 passed_at 为空（登记侧小瑕疵，不影响数值判据）",
        "F2_artifacts_off_main": "artifacts/m17487/* 被门禁滤除出 main（仅 git 历史可溯），复现需 git show 88fac37f 或重跑 repro_cmd（本审计已重跑验证）",
        "F3_honest_withheld": "文献数值 WITHHELD 处理诚实（原文无表格值），未伪造对标值",
    },
    "checks_not_run": [
        "OSS 腿（Clawpack pyclaw）独立复跑（依赖外部 Clawpack 5.14.0 环境，本审计未装）",
        "N=6400/12800 更细网格（报告 §⑤ 已自述局限；当前 main 已含 6400 级，复跑确认通过）",
    ],
}

payload = json.dumps(evidence, ensure_ascii=False)
sql = (
    "INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) VALUES "
    "('TensorDG', 'm17487 XVAL-DG-ROUND2-CERTIFIED-REFERENCE', 29143, {lvl}, $json${ev}$json$::jsonb, 'board-audit') "
    "ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET level=EXCLUDED.level, evidence=EXCLUDED.evidence, "
    "mission_id=EXCLUDED.mission_id RETURNING id, level, gate_state"
).format(lvl=LEVEL, ev=payload)

fd, path = tempfile.mkstemp(suffix=".sql", dir="/tmp")
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    fh.write(sql + ";\n")
os.chmod(path, 0o644)
r = subprocess.run(["su", "postgres", "-c", f"psql -d tensorplatform -t -A -F '|' -f {path}"],
                   capture_output=True, text=True)
print("rc", r.returncode)
print(r.stdout.strip())
print(r.stderr.strip()[:500])
os.unlink(path)
