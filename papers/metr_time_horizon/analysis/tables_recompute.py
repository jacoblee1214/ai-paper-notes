"""논문 표 7(모델 x 과제 묶음 평균 성공률) 재계산과 표 2(실패 유형 31 대 32건)의 Fisher 검정.
결과: tables_results.json
"""
import json
import numpy as np
from scipy import stats
import th_core as T

df = T.load_runs()
df = df[df.alias != "human"]
paper7 = {  # 논문 표 7 (HCAST, RE-Bench, SWAA)
    "Claude 3 Opus": (0.25, 0.00, 0.98), "Claude 3.5 Sonnet (New)": (0.46, 0.11, 0.99), "Claude 3.5 Sonnet (Old)": (0.38, 0.05, 1.00),
    "Claude 3.7 Sonnet": (0.58, 0.04, 1.00), "GPT-2": (None, None, 0.40), "GPT-4 0314": (0.23, 0.00, 0.98), "GPT-4 1106": (0.30, 0.02, 0.97),
    "GPT-4 Turbo": (0.23, 0.00, 1.00), "GPT-4o": (0.30, 0.00, 0.98), "davinci-002 (GPT-3)": (0.00, 0.00, 0.65),
    "gpt-3.5-turbo-instruct": (0.01, 0.00, 0.95), "o1": (0.54, 0.07, 1.00), "o1-preview": (0.44, 0.02, 1.00), "o3": (0.65, 0.40, None), "o4-mini": (0.61, 0.27, None)}
rows = {}
worst = 0.0
n_cmp = 0
for m, ref in paper7.items():
    g = df[df.alias == m]
    ours = []
    for src in ("HCAST", "RE-Bench", "SWAA"):
        s = g[g.task_source == src]
        ours.append(float(s.score_binarized.mean()) if len(s) else None)
    rows[m] = dict(paper=ref, ours=[None if v is None else round(v, 3) for v in ours])
    for a, b in zip(ref, ours):
        if a is not None and b is not None:
            worst = max(worst, abs(a - b)); n_cmp += 1
out = dict(table7=rows, table7_max_abs_diff=worst, table7_cells=n_cmp)
# 표 2: 실패 유형 (GPT-4 1106 31건, o1 32건), 정확 검정과 Wilson
t2 = {"Poor planning/tool choice": (4, 6), "Incorrect mental math/reasoning": (6, 7), "Premature task abandonment": (8, 16),
      "Repeating failed actions": (12, 2), "Other": (1, 1)}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]
res2 = {}
for k, (a, b) in t2.items():
    odds, p = stats.fisher_exact([[a, 31 - a], [b, 32 - b]])
    res2[k] = dict(gpt4=a, o1=b, gpt4_wilson=wilson(a, 31), o1_wilson=wilson(b, 32), fisher_p=float(p))
out["table2_fisher"] = res2
out["table2_total_check"] = (sum(v[0] for v in t2.values()), sum(v[1] for v in t2.values()))
(T.ROOT / "analysis" / "tables_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("표 7 최대 절대차", worst, "셀", n_cmp)
for m, r in rows.items():
    print(f"  {m:26s} 논문 {r['paper']}  우리 {r['ours']}")
for k, v in res2.items():
    print(f"  {k:32s} {v['gpt4']}/31 {v['gpt4_wilson']}  {v['o1']}/32 {v['o1_wilson']}  Fisher p={v['fisher_p']:.4f}")
