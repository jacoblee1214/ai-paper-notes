"""R3: 8-shot 빈도 기준선(논문 표·그림 2의 51.0)의 기댓값을 공식 노트북 정의대로 닫힌 식(다변량 초기하 열거)으로 계산한다.
정의(노트북 FreqMCVQABaseline.answer_q): 질문 문자열 하나의 학습 정답 목록에서 8개를 비복원 추출(목록이 8개 미만이면 전부),
현재 선택지 각각의 텍스트가 표본에 나온 횟수를 세어 최댓값 선택지를 고르고 동률이면 선택지 중 무작위.
무작위 추출이 없는 정확한 기댓값이다(몬테카를로 아님). 결과: freq8_expected_results.json
입력: data/mc_question_{train,valid}_annotations (공개 주석)
"""
import collections, itertools, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
def load(s): return json.load(open(f"{ROOT}/data/mc_question_{s}_annotations/mc_question_{s}.json"))
tr, va = load("train"), load("valid")
db = collections.defaultdict(list)
for v in tr.values():
    for q in v["mc_question"]:
        db[q["question"]].append(q["options"][q["answer_id"]])
cnt = {k: collections.Counter(v) for k, v in db.items()}

def p_correct(q, shots):
    N = len(db[q["question"]]); n = N if shots == -1 or shots > N else shots
    texts = list(dict.fromkeys(q["options"]))               # 서로 다른 선택지 텍스트
    c = [cnt[q["question"]][t] for t in texts]
    rest = N - sum(c)
    ans = q["options"][q["answer_id"]]
    tot = math.comb(N, n); p = 0.0
    for xs in itertools.product(*[range(min(ci, n) + 1) for ci in c]):
        sx = sum(xs)
        if sx > n or n - sx > rest: continue
        w = math.prod(math.comb(ci, xi) for ci, xi in zip(c, xs)) * math.comb(rest, n - sx) / tot
        opt_counts = [xs[texts.index(o)] for o in q["options"]]
        m = max(opt_counts); idx = [i for i, v in enumerate(opt_counts) if v == m]
        if q["answer_id"] in idx: p += w / len(idx)
    return p

rows = []
for vid, v in va.items():
    for q in v["mc_question"]:
        rows.append(dict(q=q, area=q.get("area"), rea=q.get("reasoning"), tag=q.get("tag", [])))
res = {"n_valid_questions": len(rows), "paper_8shot_freq": 0.510, "paper_all_shot_freq": 0.551}
for shots in (8, -1):
    ps = [p_correct(r["q"], shots) for r in rows]
    E = sum(ps) / len(ps); var = sum(p * (1 - p) for p in ps) / len(ps) ** 2
    out = {"expected_accuracy": E, "sd_single_run_closed_form": math.sqrt(var), "sd_of_5_run_mean": math.sqrt(var / 5)}
    cell = collections.defaultdict(list)
    for r, p in zip(rows, ps):
        cell[("area", r["area"])].append(p); cell[("reasoning", r["rea"])].append(p)
        for t in r["tag"]: cell[("tag", t)].append(p)
    out["by_area"] = {k[1]: sum(v) / len(v) for k, v in cell.items() if k[0] == "area"}
    out["by_reasoning"] = {k[1]: sum(v) / len(v) for k, v in cell.items() if k[0] == "reasoning"}
    out["by_tag"] = {k[1]: {"n": len(v), "expected": sum(v) / len(v)} for k, v in sorted(cell.items()) if k[0] == "tag"}
    res[f"shots_{shots}"] = out
e8 = res["shots_8"]["expected_accuracy"]
res["paper_51.0_vs_expected_8shot"] = {"diff_points": 100 * (0.510 - e8), "z_single_run": (0.510 - e8) / res["shots_8"]["sd_single_run_closed_form"],
                                       "z_5run_mean": (0.510 - e8) / res["shots_8"]["sd_of_5_run_mean"]}
res["note"] = "기댓값은 정확하다(초기하 열거). 표준편차는 문항 정답 확률이 독립이라는 가정의 닫힌 식(표본 추출 무작위성만, 문항 표본 오차 아님). 논문의 51.0이 노트북 5회 평균인지 1회인지는 논문에 적혀 있지 않다."
json.dump(res, open(os.path.join(HERE, "freq8_expected_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k.startswith(("shots", "paper", "n_"))} | {"shots_8": {k: v for k, v in res["shots_8"].items() if k != "by_tag"}, "shots_-1": {k: v for k, v in res["shots_-1"].items() if k != "by_tag"}}, ensure_ascii=False, indent=1))
