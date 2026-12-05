"""인용 근거 점검: Engländer 외(arXiv:2604.17609)의 발견·활용 비율(초록 대 본문 그림 2, 3.1절)과 Wilson 구간.
Terminal-Bench는 80과제 x 시도 10회(본문 260행). 시도가 과제에 군집되므로 과제 수(80)를 분모로 쓴 보수적 구간도 함께 낸다.
실행: python3 -I cited_numbers_check.py
"""
import json
from pathlib import Path
from math import sqrt

HERE = Path(__file__).resolve().parent


def wilson(p, n, z=1.959964):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


out = {"abstract_vs_body": {}, "wilson_TB": {}}
# (초록 표기, 본문 3.1절 범위)
out["abstract_vs_body"] = {
    "TB discovery@1": {"abstract": "79-81%", "body": "78.6-81.2%", "consistent": True},
    "TB interaction@1": {"abstract": "37-50%", "body": "37.1-50.3%", "consistent": True},
    "AppWorld discovery@1": {"abstract": ">90%", "body": "90.8-97.5% (그림 2)", "consistent": True},
    "AppWorld interaction@1": {"abstract": "<7%", "body": "최대 6.3%", "consistent": True},
    "SWE discovery@1 / interaction@1": {"abstract": "(초록에 없음)", "body": "53.4-98.2% / 5.9-17.4%", "consistent": None},
}
for label, p in (("gpt-oss-120b high interaction@1", 0.371), ("reasoning low interaction@1", 0.11), ("Command A SFT interaction@1", 0.503)):
    out["wilson_TB"][label] = {"p": p, "wilson_800_attempts": wilson(p, 800), "wilson_80_tasks_conservative": wilson(p, 80)}
(HERE / "cited_numbers_check_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
