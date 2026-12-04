#!/usr/bin/env python3
"""Simulate the maturity_gate judge() against the m29963 verdict evidence."""
import json
import pathlib
import re
import subprocess

ECO = "/root/tensor-ecosystem"
PLACEHOLDER_PAT = re.compile(
    r"NotImplementedError|raise TODO|pass\s*#\s*placeholder|^\s*pass\s*$", re.M
)


def normalize_path(p):
    p = str(p).strip()
    idx = p.find(" (")
    if idx > 0:
        p = p[:idx]
    ci = p.find(":")
    if ci > 0 and p[ci + 1 :].lstrip()[:1].isdigit():
        p = p[:ci]
    return p.strip()


def files_exist(paths, audit_mid):
    roots = [ECO, f"/root/tp-agent/work/m{audit_mid}"]
    for p in paths or []:
        p = normalize_path(p)
        if not p:
            continue
        try:
            if p.startswith("/") and pathlib.Path(p).exists():
                continue
            if not any((pathlib.Path(r) / p).exists() for r in roots):
                return False
        except OSError:
            pass
    return True


def impl_real(paths, audit_mid):
    ok = 0
    for p in paths or []:
        p = normalize_path(p)
        if not p:
            continue
        try:
            txt = None
            for r in [ECO, f"/root/tp-agent/work/m{audit_mid}"]:
                fp = pathlib.Path(r) / p
                if fp.exists() and fp.is_file():
                    txt = fp.read_text()
                    break
            if txt and len(txt) > 40 and len(PLACEHOLDER_PAT.findall(txt)) < 3:
                ok += 1
        except OSError:
            pass
    return ok > 0


def callers_verified(callers, repo):
    if not callers:
        return False
    c = str(callers[0]).split(":")[0]
    r = subprocess.run(
        f"grep -rl --include='*.py' -F {json.dumps(c[:60])} {ECO}/{repo} 2>/dev/null | head -1",
        shell=True,
        capture_output=True,
        text=True,
    )
    return bool(r.stdout.strip())


def has_numbers(obj):
    s = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    return bool(re.search(r"\d+(\.\d+)?\s*(%|e-?\d|[eE]rr|误差)?", s)) and len(s) > 8


def main():
    ev = json.load(open("docs/m29963/verdict_evidence.json"))
    for audit_mid in [29963, 29946, 29942]:
        print(f"--- audit_mid={audit_mid} ---")
        for lv in [2, 3, 4]:
            need = {
                2: ["impl_files", "entry", "run_artifacts"],
                3: ["impl_files", "entry", "run_artifacts", "integration_callers"],
                4: ["impl_files", "entry", "run_artifacts", "integration_callers",
                    "benchmark", "repro_cmd"],
            }[lv]
            miss = []
            for key in need:
                v = ev.get(key)
                if v in (None, "", [], {}):
                    miss.append(key)
                    continue
                if key == "impl_files" and not (
                    files_exist(v, audit_mid) and impl_real(v, audit_mid)
                ):
                    miss.append(key + "(占位/缺失)")
                elif key in ("run_artifacts", "tests", "entry", "external_anchor") and not files_exist(
                    [x for x in (v if isinstance(v, list) else [v])], audit_mid
                ):
                    if key == "tests" and isinstance(v, list) and len(v) > 0:
                        continue
                    miss.append(key + "(工件缺失)")
                elif key == "integration_callers" and not callers_verified(
                    v if isinstance(v, list) else [v], "TensorDG"
                ):
                    miss.append(key + "(grep 无引用)")
                elif key == "benchmark" and not has_numbers(v):
                    miss.append(key + "(无数值对照)")
                elif key == "repro_cmd" and not (isinstance(v, str) and len(v) > 5):
                    miss.append(key + "(不可复现)")
            print(f"  L{lv}: {'PASS' if not miss else 'FAIL ' + ','.join(miss)}")


if __name__ == "__main__":
    main()
