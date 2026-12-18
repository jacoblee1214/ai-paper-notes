"""논문 부록 A 사전 등록 양식의 질문 수와 범위를 원문 텍스트에서 다시 확인한다 (결정적 계산, 난수·시뮬레이션 없음).

입력: ../paper/paper.txt (ACL Anthology PDF를 pdftotext -layout 한 것)
출력: recompute_forms_results.json
하는 일
  1. 질문 범위 표(표 1·2와 부록 A.2–A.8의 양식 9개 x 결정 항목 6개)의 모든 Y·P 칸에 달린 근거 문구가 원문에 있는지 확인한다.
     Y/P/N 판정 자체는 사람이 질문 문구를 읽고 매긴 것이다(재계산이 아니라 대조표).
  2. 양식별 질문 수를 센다(손으로 센 값, 마지막 질문 문구가 원문에 있는지 확인).
  3. 방법 용어(seed, random, tuning 등) 출현 횟수를 센다.
  4. 독립 검정 m개의 가족 오류율 1-(1-a)^m (식 하나, 결정적).
실행: python3 -I analysis/recompute_forms.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "paper" / "paper.txt").read_text(encoding="utf-8")
TEXT = re.sub(r"\s+", " ", re.sub(r"-\n\s*", "", RAW)).lower()
LINES = [re.sub(r"\s+", " ", l).strip().lower() for l in RAW.splitlines()]


def present(phrase: str) -> bool:
    p = re.sub(r"\s+", " ", phrase).strip().lower()
    return any(p in l for l in LINES) or p in TEXT


FORMS = {
    "T1": "표 1 위 (AsPredicted)",
    "T2": "표 2 (본문, 분석·실험·재현)",
    "A2": "A.2 언어 분석",
    "A3": "A.3 NLP 공학 실험",
    "A5": "A.5 재현 논문",
    "A6": "A.6 자원 논문",
    "A7": "A.7 서베이",
    "A81": "A.8.1 인간 평가",
    "A82": "A.8.2 오류 분석",
}

# 행: 결정 항목. 칸: (판정, 근거 문구). 판정 Y=직접 묻는다, P=가장 가까운 질문이 있으나 같은 대상이 아니다, N=묻지 않는다.
COVER = {
    "표본 크기 (관측·출력·판정자 수)": {
        "T1": ("Y", "How many observations will be collected"),
        "A2": ("Y", "How much data are you planning to collect?"),
        "A6": ("Y", "How much data are you planning to collect?"),
        "A81": ("Y", "What is the statistical power of the"),
        "A82": ("Y", "How many outputs will you analyse?"),
    },
    "중단 규칙": {
        "T1": ("Y", "what will determine sample size"),
        "A2": ("Y", "(Is there any target or stopping criterion?)"),
        "A6": ("Y", "(Is there any target or stopping criterion?)"),
    },
    "제외·이상값 규칙": {
        "T1": ("Y", "Outliers and Exclusions"),
        "A7": ("P", "(b) What are the exclusion criteria?"),
        "A81": ("P", "What quality assurance measures are used?"),
    },
    "통계 검정·검정력": {
        "T1": ("Y", "Specify exactly which analyses you will conduct"),
        "T2": ("P", "How will you analyse the results and test the hypotheses?"),
        "A2": ("Y", "What statistical tests will be used, if any?"),
        "A3": ("P", "13. How will you analyse the results and test the"),
        "A7": ("P", "How will you synthesize the results?"),
        "A81": ("P", "What is the statistical power of the"),
    },
    "모수 설정 (최종 값)": {
        "T2": ("Y", "What parameter settings will you use?"),
        "A3": ("Y", "What parameter settings will you use?"),
    },
    "데이터를 이미 봤는가": {
        "T1": ("Y", "Have any data been collected for this study already?"),
        "A3": ("Y", "(a) How familiar are you with the data?"),
    },
}

# 양식별 질문 수(하위 항목 (a)(b)는 세지 않음, 손으로 센 값)와 마지막 질문의 근거 문구
COUNTS = {
    "T1 AsPredicted": (8, "Anything else you would like to pre-register?"),
    "T1 Haven 질적": (11, "Upload your topic guide, observation script"),
    "T2 분석·실험·재현": (9, "How will you analyse the results and test the hypotheses?"),
    "T3 오류 분석": (9, "Is there a fixed error categorisation scheme or not?"),
    "A.2 언어 분석": (9, "Anything else you’d like to preregister?"),
    "A.3 NLP 공학 실험": (15, "Anything else you’d like to preregister?"),
    "A.5 재현": (7, "Anything else you’d like to preregister?"),
    "A.6 자원": (10, "Anything else you’d like to preregister?"),
    "A.7 서베이": (11, "Anything else you’d like to preregister?"),
    "A.8.1 인간 평가": (20, "What are the ethical implications of your"),
    "A.8.2 오류 분석": (18, "Is there a fixed error categorisation scheme or not?"),
}
APPENDIX_KEYS = ["A.2 언어 분석", "A.3 NLP 공학 실험", "A.5 재현", "A.6 자원", "A.7 서베이", "A.8.1 인간 평가", "A.8.2 오류 분석"]

TERMS = ["seed", "random", "hyperparameter", "tuning", "ablation", "baseline", "benchmark", "leaderboard", "bootstrap",
         "language model", "power analysis", "statistical power", "significance", "multiple comparison", "deviat",
         "time stamp", "time-stamp", "timestamp", "hash", "version control", "embargo", "exploratory", "confirmatory"]


def main():
    res = {"source": "paper/paper.txt (ACL Anthology 2021.naacl-main.51 PDF)"}

    # 1. 질문 범위 표
    rows, bad = {}, []
    forms_n = len(FORMS)
    for row, cells in COVER.items():
        out = {}
        for f in FORMS:
            v, ph = cells.get(f, ("N", None))
            if ph is not None and not present(ph):
                bad.append((row, f, ph))
            out[f] = v
        rows[row] = {"cells": out, "Y": sum(v == "Y" for v in out.values()),
                     "P": sum(v == "P" for v in out.values()), "N": sum(v == "N" for v in out.values())}
    assert not bad, f"근거 문구를 원문에서 찾지 못함: {bad}"
    res["forms"] = FORMS
    res["coverage"] = rows
    eng = ["T2", "A3"]
    res["engineering_forms_T2_A3"] = {
        r: [rows[r]["cells"][f] for f in eng] for r in rows}

    # 2. 양식별 질문 수
    miss = [(k, ph) for k, (n, ph) in COUNTS.items() if not present(ph)]
    assert not miss, miss
    res["question_counts"] = {k: n for k, (n, _) in COUNTS.items()}
    res["appendix_total"] = sum(COUNTS[k][0] for k in APPENDIX_KEYS)
    assert res["appendix_total"] == 90

    # 3. 용어 출현 횟수 (참고문헌 포함 전체 본문)
    counts = {t: len(re.findall(re.escape(t), TEXT)) for t in TERMS}
    res["term_counts"] = counts
    res["term_note"] = "참고문헌 제목도 센다. power 2회는 각주 4의 power analysis와 A.8.1의 statistical power. multiple comparison 1회는 참고문헌 제목."

    # 4. 가족 오류율 (독립 검정 가정, 상한 아님)
    fam = {}
    for m in (1, 3, 6, 9, 20):
        fam[m] = {"fwer_alpha_0.05": round(1 - 0.95 ** m, 4), "bonferroni_threshold": round(0.05 / m, 5)}
    res["family_wise_error_independent"] = fam

    (ROOT / "analysis" / "recompute_forms_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"coverage": {r: (v["Y"], v["P"], v["N"]) for r, v in rows.items()},
                      "appendix_total": res["appendix_total"],
                      "terms_zero": [t for t, c in counts.items() if c == 0],
                      "fwer": fam}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
