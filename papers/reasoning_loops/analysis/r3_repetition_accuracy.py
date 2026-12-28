"""R3: R1-Distill 모델의 반복 비율(이 논문 표 1)과 정확도(DeepSeek-R1 논문 표 5, base_thinking_reasoning 표 1의 사고 모델 열)를 한 표에 합친다.
인쇄값만 쓴다. 두 출처의 프로토콜이 다르므로(온도 0 대 0.6, AIME 60문항 대 30문항) 상한·순위 수준의 추정만 한다.
실행: python3 analysis/r3_repetition_accuracy.py
"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent

# 반복 비율, 온도 0, (n,k) = (30,20), AIME 2024+2025 60문항 x 20표본 (이 논문 표 1). 14B는 이 논문에서 측정하지 않음.
rep = {"1.5B": 0.76, "7B": 0.49, "14B": None, "32B": 0.37, "Llama-8B": 0.54}
# DeepSeek-R1 논문 표 5(온도 0.6, top-p 0.95, 64표본 평균): AIME 2024 pass@1, GPQA Diamond pass@1, MATH-500 pass@1
r1 = {"1.5B": (28.9, 33.8, 83.9), "7B": (55.5, 49.1, 92.8), "14B": (69.7, 59.1, 93.9), "32B": (72.6, 62.1, 94.3), "Llama-8B": (50.4, 49.0, 89.1)}
# base_thinking_reasoning 표 1 사고 모델 정확도 MATH500 (프로토콜: 온도 0.6, 토큰 상한 2,048, 판정자 채점)
bt_math500 = {"1.5B": 93.4, "14B": 97.0, "32B": 97.5, "Llama-8B": 94.0}

def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]: j += 1
        for t in range(i, j + 1): r[o[t]] = (i + j) / 2 + 1
        i = j + 1
    return r
def spearman(x, y):
    a, b = rank(x), rank(y); ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    return num / (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5

rows = {}
for m in rep:
    row = {"rep_T0_30_20": rep[m], "AIME24_pass1_T0.6": r1[m][0], "GPQA_pass1_T0.6": r1[m][1], "MATH500_pass1_T0.6": r1[m][2]}
    if rep[m] is not None:
        # 반복한 응답이 모두 오답이라면 탐욕(T=0) 정확도의 상한은 1 - 반복 비율. 표집 정확도와의 비
        row["ceiling_1_minus_rep_pct"] = 100 * (1 - rep[m])
        row["pass1_over_ceiling"] = r1[m][0] / (100 * (1 - rep[m]))
        # 탐욕이 반복 때문에만 못하다고 가정할 때 비반복 응답의 정확도 상한: pass1 이 비반복 정확도와 같다고 두면 탐욕 정확도 = pass1 * (1 - rep)
        row["implied_greedy_if_nonloop_acc_equals_pass1_pct"] = r1[m][0] * (1 - rep[m])
        row["implied_loss_pts"] = r1[m][0] * rep[m]
    rows[m] = row
R = {"rows": rows, "sources": {"rep": "reasoning_loops 표 1 (30,20) 온도 0", "pass1": "deepseek_r1 v1 표 5(.scratch/v1.txt 688-698행)", "bt": "base_thinking_reasoning 표 1 사고 모델 열(MATH500)"}}
ms = [m for m in rep if rep[m] is not None]
R["spearman_rep_vs_AIME_4models"] = spearman([rep[m] for m in ms], [r1[m][0] for m in ms])
R["spearman_rep_vs_GPQA_4models"] = spearman([rep[m] for m in ms], [r1[m][1] for m in ms])
R["spearman_rep_vs_MATH500_4models"] = spearman([rep[m] for m in ms], [r1[m][2] for m in ms])
qs = [m for m in ms if m != "Llama-8B"]
R["qwen_only_models"] = qs
R["qwen_AIME_per_rep_slope_pts_per_pt"] = (r1["1.5B"][0] - r1["32B"][0]) / (100 * (rep["1.5B"] - rep["32B"]))
# 같은 4개 모델의 MATH500 사고 정확도(base_thinking 프로토콜)는 포화라 반복 비율과 구분력이 없음
R["bt_math500_range_pts"] = [min(bt_math500.values()), max(bt_math500.values())]
json.dump(R, open(HERE / "r3_repetition_accuracy_results.json", "w"), ensure_ascii=False, indent=1)
for m, r in rows.items(): print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print({k: round(v, 3) for k, v in R.items() if k.startswith("spearman") or k.startswith("qwen_AIME")})
