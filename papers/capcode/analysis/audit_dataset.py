"""공개 CapCode 데이터(HF ishidalab/capcode, MBPP+ 사례 수준·과제 수준 378문항)의 구조 감사 (pandas, scipy, 수 초).

확인하는 것: (1) 캡 값의 균형과 독립성(이항, 런 검정, 위치·특징과의 연관), (2) 표 5의 평균 테스트 수,
(3) 지시문의 함수 이름 이상(파이썬 내장 이름 등), (4) 사례 수준과 과제 수준 데이터의 캡 값이 서로 독립인지.
실행: python3 -I analysis/audit_dataset.py  → analysis/audit_dataset_results.json  (data/case, data/task 필요)
"""
import ast
import builtins
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE / "audit_dataset_results.json"
res = {}


def parse_case(test):
    rows = []
    for ln in test.splitlines():
        if not ln.startswith("assert "):
            continue
        try:
            node = ast.parse(ln).body[0].test
            exp = node.comparators[0]
            if isinstance(exp, ast.Tuple) and len(exp.elts) == 2 and isinstance(exp.elts[1], ast.Constant):
                rows.append((ast.unparse(node.left), ast.unparse(exp.elts[0]), exp.elts[1].value))
            else:
                rows.append((ast.unparse(node.left), None, None))
        except Exception:
            rows.append((None, None, None))
    return rows


case = pd.read_parquet(DATA / "case" / "test.parquet")
task = pd.read_parquet(DATA / "task" / "test.parquet")
res["n_tasks"] = {"case": len(case), "task": len(task)}
res["instruction_same_prefix"] = int(sum(a.split("The function must return")[0] == b.split("Additionally")[0] for a, b in zip(case.task_instruction, task.task_instruction)))
res["hidden_regularity_sentence"] = {"case": int(case.task_instruction.str.contains("hidden regularity").sum()), "task": int(task.task_instruction.str.contains("hidden regularity").sum())}

# 사례 수준
caps, per_task, parse_fail, ntests = [], [], 0, []
feat = []
for i, t in enumerate(case.test):
    rows = parse_case(t)
    ntests.append(len(rows))
    cs = [r[2] for r in rows if r[2] is not None]
    parse_fail += sum(1 for r in rows if r[2] is None)
    per_task.append(cs)
    caps.extend(cs)
    for j, r in enumerate(rows):
        if r[2] is not None:
            feat.append((i, j, r[2], len(r[0]) % 2, 1 if r[1] not in ("()", "[]", "0", "False", "''", "None") else 0))
caps = np.array(caps)
N = len(caps)
k1 = int(caps.sum())
res["case_level"] = {
    "n_assert_total": int(sum(ntests)), "n_cap_values": int(N), "parse_fail": parse_fail,
    "mean_asserts_per_task": float(np.mean(ntests)), "table5_mean_tests_MBPP+": 107.16,
    "ones": k1, "ones_rate": k1 / N,
    "binom_two_sided_p_vs_0.5": float(stats.binomtest(k1, N, 0.5).pvalue),
    "values": dict(Counter(caps.tolist())),
}
# 런 검정(전체를 이어 붙인 열)과 과제 내 위치
seq = caps
runs = 1 + int(np.sum(seq[1:] != seq[:-1]))
n1, n0 = int(seq.sum()), int(len(seq) - seq.sum())
mu = 2 * n1 * n0 / (n1 + n0) + 1
sd = math.sqrt((mu - 1) * (mu - 2) / (n1 + n0 - 1))
res["case_level"]["runs_test"] = {"runs": runs, "expected": mu, "z": (runs - mu) / sd, "p_two_sided": 2 * float(stats.norm.sf(abs((runs - mu) / sd)))}
# 과제별 1의 비율이 이항 분산과 맞는지(과제 간 이질성): 카이제곱 분산 검정
fr = np.array([sum(c) for c in per_task if len(c)]); mm = np.array([len(c) for c in per_task if len(c)])
chi = float(np.sum((fr - mm * 0.5) ** 2 / (mm * 0.25)))
res["case_level"]["n_tasks_without_cap_rows"] = int(sum(1 for c in per_task if not c))
res["case_level"]["per_task_dispersion"] = {"chi2": chi, "df": int(len(mm)), "p_upper": float(stats.chi2.sf(chi, len(mm))), "p_lower": float(stats.chi2.cdf(chi, len(mm)))}
# 위치(0번째 테스트)와 특징 연관
f = pd.DataFrame(feat, columns=["task", "pos", "cap", "len_parity", "nonempty"])
for col in ("len_parity", "nonempty"):
    ct = pd.crosstab(f[col], f["cap"]).values
    res["case_level"][f"chi2_cap_vs_{col}"] = {"table": ct.tolist(), "p": float(stats.chi2_contingency(ct)[1])}
res["case_level"]["first_test_ones_rate"] = float(f[f.pos == 0].cap.mean())
res["case_level"]["pos_parity_ones_rate"] = [float(f[f.pos % 2 == 0].cap.mean()), float(f[f.pos % 2 == 1].cap.mean())]

# 과제 수준
tk = []
for t in task.test:
    m = re.findall(r"assert code\(\) == (\d)", t)
    tk.append(int(m[-1]) if m else None)
tk = [x for x in tk if x is not None]
res["task_level"] = {"n_with_code_assert": len(tk), "ones": int(sum(tk)), "binom_two_sided_p": float(stats.binomtest(int(sum(tk)), len(tk), 0.5).pvalue),
                     "mean_asserts_per_task": float(np.mean([sum(1 for ln in t.splitlines() if ln.startswith("assert ")) for t in task.test])),
                     "code_assert_count_per_task": dict(Counter(len(re.findall(r"assert code\(\) ==", t)) for t in task.test))}
# 같은 문항의 두 데이터에서 캡 값이 독립인가: 사례 수준의 과제별 다수 값과 과제 수준 code 값
maj = [1 if sum(c) * 2 > len(c) else 0 for c in per_task]
tk_full = []
for t in task.test:
    m = re.findall(r"assert code\(\) == (\d)", t)
    tk_full.append(int(m[-1]) if m else -1)
pairs = [(a, b) for a, b in zip(maj, tk_full) if b >= 0]
ct = pd.crosstab([p[0] for p in pairs], [p[1] for p in pairs]).values
res["independence_case_majority_vs_task_code"] = {"table": ct.tolist(), "chi2_p": float(stats.chi2_contingency(ct)[1])}

# 함수 이름 이상: 지시문의 "must be named `x`"가 파이썬 내장 이름이거나 호출이 여러 이름
names = [re.search(r"must be named `([^`]+)`", s).group(1) if re.search(r"must be named `([^`]+)`", s) else None for s in case.task_instruction]
bi = [n for n in names if n and hasattr(builtins, n)]
res["entry_point"] = {"n_named": sum(1 for n in names if n), "builtin_names": dict(Counter(bi)), "n_builtin": len(bi)}
# 정답 출력이 빈 값인 사례 수와 중복 입력(같은 입력이 여러 번 나오는 과제)
dup_tasks = 0
dup_cases = 0
for t in case.test:
    rows = parse_case(t)
    cnt = Counter(r[0] for r in rows if r[0] is not None)
    d = sum(v - 1 for v in cnt.values() if v > 1)
    dup_cases += d
    dup_tasks += 1 if d else 0
res["duplicate_inputs"] = {"tasks_with_dup": dup_tasks, "extra_cases": dup_cases}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False)[:2500])
