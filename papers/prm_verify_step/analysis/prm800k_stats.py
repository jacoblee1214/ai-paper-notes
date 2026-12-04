"""PRM800K 공개 라벨(파일당 50 MB 이하만)의 분포를 다시 센다. 결과는 prm800k_stats_results.json.

받은 파일(저장소 openai/prm800k 커밋 7ecc794, 모두 Git LFS 포인터라 media.githubusercontent.com에서 받음)
  data/phase1_test.jsonl   0.8 MB    data/phase1_train.jsonl  7.9 MB
  data/phase2_test.jsonl  12.2 MB    data/test.jsonl (MATH 500 문항 분할)  0.4 MB
받지 않은 파일: phase2_train.jsonl 456 MB (50 MB 초과, 크기만 기록), math_splits/train.jsonl 10.9 MB는 쓰지 않음

재계산하는 것
  1. 논문 부록 B 표 3(정답으로 끝나는 풀이 %, 정답 단계 %)을 1단계 전체와 2단계 test 분할에서 센다.
  2. 2단계 test의 풀이 길이, 첫 오류 단계 위치, 라벨 종료 사유.
  3. 풀이별 PRM 점수(pre_generated_verifier_score, 2단계 generation 6의 PRM)와 사람 라벨의 관계:
     AUC, 점수 구간별 정답으로 끝난 비율(보정 곡선), 점수와 단계 수의 상관(곱 집계의 길이 편향).
  4. 같은 문제의 풀이끼리의 top-1 정밀도. 라벨된 풀이는 능동 학습으로 고른 것이라 그림 3(균일 표본)의 best-of-N을
     재계산할 수는 없다. 이 값은 선택 편향 때문에 N 곡선의 추정치가 아니라는 점을 보이는 용도다.

실행: python3 -I analysis/prm800k_stats.py   (표준 라이브러리 + numpy + scipy)
데이터 받기: 위 URL 형식 https://media.githubusercontent.com/media/openai/prm800k/<커밋>/prm800k/data/<파일>.jsonl
"""
import json
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats

HERE = Path(__file__).parent
DATA = HERE.parent / "data"


def load(*names):
    rows = []
    for n in names:
        with open(DATA / n) as f:
            rows += [json.loads(line) for line in f]
    return rows


def step_rating_counts(rows):
    """모든 후보 단계(completions)의 라벨 수. rating이 None인 것도 분모에 넣는다(표 3의 값과 맞는 방식)."""
    c = Counter()
    for r in rows:
        for s in r["label"]["steps"]:
            if s["completions"] is None:
                continue
            for comp in s["completions"]:
                c[comp["rating"]] += 1
    return c


def table3(rows):
    n = len(rows)
    fr = Counter(r["label"]["finish_reason"] for r in rows)
    rc = step_rating_counts(rows)
    tot = sum(rc.values())
    return {
        "풀이 수": n,
        "종료 사유": dict(fr),
        "정답으로 끝난 풀이 % (finish_reason=solution)": round(100 * fr["solution"] / n, 2),
        "단계 라벨 수(+1, 0, -1, None)": {str(k): v for k, v in rc.items()},
        "정답 단계 % (rating >= 0, None 포함 분모)": round(100 * (rc[0] + rc[1]) / tot, 2),
    }


def norm_ans(s):
    if s is None:
        return None
    s = str(s).replace("\\!", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("$", "").replace(" ", "").replace("\\%", "").rstrip(".")
    return s


OUT = {}
p1 = load("phase1_test.jsonl", "phase1_train.jsonl")
p2 = load("phase2_test.jsonl")
OUT["표3_1단계(test+train 전체)"] = table3(p1)
OUT["표3_2단계(test 분할, generation 6만)"] = table3(p2)
OUT["표3_논문값"] = {"1단계 정답으로 끝남 %": 85.1, "2단계": 13.2, "합": 14.2, "1단계 정답 단계 %": 58.6, "2단계 정답 단계 %": 74.1, "합 정답 단계 %": 73.1}
OUT["generation 분포(2단계 test)"] = dict(Counter(r["generation"] for r in p2))

# ---- 2단계 test의 풀이 구조
n_steps, first_err, rel_err, labeled_steps = [], [], [], []
for r in p2:
    st = r["question"]["pre_generated_steps"]
    n_steps.append(len(st))
    steps = r["label"]["steps"]
    labeled_steps.append(len(steps))
    if r["label"]["finish_reason"] == "found_error":
        # 첫 -1 단계(선택된 후보가 아니라 후보 중 하나라도 -1이면 그 단계가 첫 오류 단계)
        for i, s in enumerate(steps):
            if s["completions"] and any(c["rating"] == -1 for c in s["completions"]):
                first_err.append(i + 1)
                rel_err.append((i + 1) / len(st))
                break
OUT["2단계 test 구조"] = {
    "풀이 수": len(p2),
    "서로 다른 문제 수": len({r["question"]["problem"] for r in p2}),
    "풀이당 단계 수 평균": round(float(np.mean(n_steps)), 2),
    "풀이당 단계 수 중앙값": float(np.median(n_steps)),
    "최대 단계 수": int(max(n_steps)),
    "라벨한 단계 수 평균(첫 오류까지)": round(float(np.mean(labeled_steps)), 2),
    "found_error 풀이의 첫 오류 단계 평균": round(float(np.mean(first_err)), 2),
    "found_error 풀이의 첫 오류 상대 위치 평균": round(float(np.mean(rel_err)), 3),
    "첫 오류가 1-3단계 안인 비율": round(float(np.mean(np.array(first_err) <= 3)), 3),
}

# ---- 풀이 점수 대 사람 라벨
rows = [r for r in p2 if r["label"]["finish_reason"] in ("solution", "found_error")]
y = np.array([1 if r["label"]["finish_reason"] == "solution" else 0 for r in rows])
score = np.array([r["question"]["pre_generated_verifier_score"] for r in rows])
ns = np.array([len(r["question"]["pre_generated_steps"]) for r in rows])
u = stats.mannwhitneyu(score[y == 1], score[y == 0])
auc = u.statistic / ((y == 1).sum() * (y == 0).sum())
bins = [0, 0.01, 0.1, 0.5, 0.9, 1.0001]
cal = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (score >= lo) & (score < hi)
    cal.append({"점수 구간": f"[{lo}, {min(hi, 1.0)})", "풀이 수": int(m.sum()), "정답으로 끝난 비율": round(float(y[m].mean()), 3) if m.sum() else None})
# 길이 편향: 정답으로 끝난 풀이 안에서 점수와 단계 수의 순위 상관(곱 집계면 음수여야 한다)
rho_c = stats.spearmanr(ns[y == 1], score[y == 1])
rho_w = stats.spearmanr(ns[y == 0], score[y == 0])
# 같은 문제 안의 top-1 정밀도
by_prob = {}
for r, yi, sc in zip(rows, y, score):
    by_prob.setdefault(r["question"]["problem"], []).append((sc, yi))
mixed = {k: v for k, v in by_prob.items() if 0 < sum(t[1] for t in v) < len(v)}
top1 = np.mean([max(v)[1] for v in mixed.values()])
chance = np.mean([np.mean([t[1] for t in v]) for v in mixed.values()])
pass_in_pool = {k: np.mean([t[1] for t in v]) for k, v in by_prob.items()}
ans_eq = sum(
    1 for r in rows
    if r["label"]["finish_reason"] == "found_error"
    and norm_ans(r["question"]["pre_generated_answer"]) == norm_ans(r["question"]["ground_truth_answer"])
)
fe = sum(1 for r in rows if r["label"]["finish_reason"] == "found_error")
sol_diff = sum(
    1 for r in rows
    if r["label"]["finish_reason"] == "solution"
    and norm_ans(r["question"]["pre_generated_answer"]) != norm_ans(r["question"]["ground_truth_answer"])
)
OUT["2단계 test 점수(PRM generation 6)"] = {
    "풀이 수(solution + found_error)": len(rows),
    "정답으로 끝남": int(y.sum()),
    "AUC(점수로 정답으로 끝남 판별)": round(float(auc), 4),
    "점수 중앙값(정답으로 끝남)": round(float(np.median(score[y == 1])), 4),
    "점수 중앙값(오류 발견)": round(float(np.median(score[y == 0])), 4),
    "오류 발견 풀이 중 점수 > 0.5 비율": round(float((score[y == 0] > 0.5).mean()), 4),
    "오류 발견 풀이 중 점수 > 0.9 비율": round(float((score[y == 0] > 0.9).mean()), 4),
    "보정 곡선(선택 편향 있음)": cal,
    "Spearman(단계 수, 점수), 정답으로 끝남": [round(float(rho_c.statistic), 3), float(rho_c.pvalue)],
    "Spearman(단계 수, 점수), 오류 발견": [round(float(rho_w.statistic), 3), float(rho_w.pvalue)],
    "정답/오답이 섞인 문제 수": len(mixed),
    "섞인 문제에서 점수 top-1이 정답으로 끝난 비율": round(float(top1), 3),
    "섞인 문제에서 무작위 1개가 정답으로 끝날 기대 비율": round(float(chance), 3),
    "오류 발견인데 최종 답 문자열이 정답과 같음(하한, 단순 정규화)": [ans_eq, fe, round(ans_eq / fe, 4)],
    "정답으로 끝났다고 라벨했는데 문자열이 다름(정규화 한계)": sol_diff,
}

# ---- 받지 않은 파일 기록(크기는 gh api와 LFS 포인터에서 확인)
OUT["받지 않은 파일"] = {"phase2_train.jsonl": "456,135,365 bytes (50 MB 초과, 논문 기준 풀이 대부분이 여기에 있음)",
                   "참고": "파일 전체 해시(sha256)는 LFS 포인터의 oid와 phase1_test에서 일치를 확인"}

(HERE / "prm800k_stats_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1))
print(json.dumps(OUT, ensure_ascii=False, indent=1))
