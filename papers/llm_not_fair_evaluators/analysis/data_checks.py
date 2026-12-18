"""저자 공개 파일(질문 80개, 답변 4종, 사람 최종 라벨 80개)의 구조 점검. 집계만 JSON으로 남긴다(원문은 넣지 않음).
실행: python3 -I analysis/data_checks.py [FairEval 저장소 경로]   (기본 repo/)
"""
import json, math, pathlib, sys, statistics as st
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "repo"
load = lambda p: [json.loads(l) for l in open(p)]
Q = load(REPO / "question.jsonl")
A = {m: load(REPO / "answer" / f"answer_{m}.jsonl") for m in ("gpt35", "vicuna-13b", "alpaca-13b", "gpt-4")}
lab = (REPO / "review" / "review_gpt35_vicuna-13b_human.txt").read_text().split()
out = {"n_questions": len(Q), "n_labels": len(lab)}
out["ids_aligned"] = all(Q[i]["question_id"] == A[m][i]["question_id"] for m in A for i in range(len(Q)))
out["categories"] = dict(Counter(q["category"] for q in Q))
# 답변 길이(문자 수)
L = {m: [len(a["text"]) for a in A[m]] for m in A}
out["answer_chars_mean"] = {m: round(st.mean(v)) for m, v in L.items()}
out["answer_chars_median"] = {m: round(st.median(v)) for m, v in L.items()}
out["vicuna_longer_than_gpt35_questions"] = sum(a > b for a, b in zip(L["vicuna-13b"], L["gpt35"]))
# 범주별 사람 최종 라벨
by = defaultdict(Counter)
for q, l in zip(Q, lab):
    by[q["category"]][l] += 1
out["human_by_category"] = {c: dict(v) for c, v in by.items()}
# 길이와 사람 라벨: 어느 쪽이 더 길었나 대 사람이 이긴 쪽 (Vicuna 이김 / ChatGPT 이김, 동점 제외)
tab = Counter()
for q, l, a, b in zip(Q, lab, L["vicuna-13b"], L["gpt35"]):
    if l == "TIE":
        continue
    longer = "VICUNA13B" if a > b else "CHATGPT"
    tab[(longer, l)] += 1
out["longer_vs_human_winner"] = {f"{k[0]}_longer__{k[1]}_wins": v for k, v in tab.items()}
n_dec = sum(tab.values()); agree = tab[("VICUNA13B", "VICUNA13B")] + tab[("CHATGPT", "CHATGPT")]
out["longer_wins_share"] = [agree, n_dec, round(agree / n_dec, 3)]
(ROOT / "analysis" / "data_checks_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
