"""공식 evaluate.py의 `actual_step in predicted_step`(문자열 포함) 대 정확 일치.
예측이 1..L 균등 무작위일 때, 정답 단계 분포(그림 6 막대 높이에서 근사)에 대한 적중 기대값."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import FIG6_BARS
RANGE = {"Captain-Agent": (1, 23, 21), "Magentic-One": (1, 47, 29)}  # (최소, 최대, L=평균 LLM 호출 수 반올림)
res = {}
for s, (lo, hi, L) in RANGE.items():
    bars = FIG6_BARS[s]; w = (hi-lo)/len(bars); tot = sum(bars)
    exact = sub = 0.0
    for i, c in enumerate(bars):
        a = int(round(lo+(i+0.5)*w))   # 막대 중심을 정수 단계로 근사
        hit_exact = 1/L if a <= L else 0
        hit_sub = sum(1 for p in range(1, L+1) if str(a) in str(p))/L
        exact += c*hit_exact; sub += c*hit_sub
    res[s] = {"L": L, "random_exact_pct": round(100*exact/tot, 2), "random_substring_pct": round(100*sub/tot, 2)}
# 단계 문자열 포함이 가장 크게 부풀리는 예: 정답 1이면 1,10-19,21,31...이 모두 정답
res["example"] = {"label_1_L30_hits": sum(1 for p in range(1, 31) if "1" in str(p)), "of": 30}
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "substring_effect_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
