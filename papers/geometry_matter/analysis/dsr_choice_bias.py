"""공개 DSR-Bench(benchmark.parquet)의 정답 위치와 선택지 구조 편향 점검. 이미지·모델 없이 문항 텍스트만 쓴다.
입력: data/benchmark.parquet (HF TencentARC/DSR_Suite-Data, 190 KB). 출력: analysis/dsr_choice_bias_results.json
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_parquet(ROOT / "data" / "benchmark.parquet")
n = len(d)
opts = d["options"].tolist()
ans = d["answer"].tolist()
letter = Counter(ans)
nopt = Counter(len(o) for o in opts)


def text(o):
    return o.split(". ", 1)[1] if ". " in o else o


def idx(a):
    return "ABCDEFGH".index(a)


longest = sum(1 for o, a in zip(opts, ans) if max(range(len(o)), key=lambda i: len(text(o[i]))) == idx(a))
# 가장 많은 단계 수((1)(2)...를 센 것)가 정답인 비율
steps = lambda t: t.count("(")
most_steps = sum(1 for o, a in zip(opts, ans) if max(range(len(o)), key=lambda i: steps(o[i])) == idx(a))
# 다른 선택지와 가장 많이 겹치는 선택지(단어 집합 자카드 평균)가 정답인 비율
def jac(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / max(len(a | b), 1)

central = 0
for o, a in zip(opts, ans):
    t = [text(x) for x in o]
    sc = [sum(jac(t[i], t[j]) for j in range(len(t)) if j != i) for i in range(len(t))]
    central += int(max(range(len(t)), key=lambda i: sc[i]) == idx(a))
res = {
    "n": n,
    "n_options_counter": dict(nopt),
    "answer_letter_counts": dict(letter),
    "chance_if_4_options": 0.25,
    "longest_option_is_answer": round(longest / n, 4),
    "most_steps_option_is_answer": round(most_steps / n, 4),
    "most_central_option_is_answer": round(central / n, 4),
}
(ROOT / "analysis" / "dsr_choice_bias_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(res)
