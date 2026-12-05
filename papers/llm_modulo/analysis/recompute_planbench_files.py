"""저자 공개 결과 파일(PlanBench 저장소의 llm_planning_analysis/results, 문항별 JSON)로 이 논문 표 1을 다시 센다.

입력: ../data/planbench/*.json (gitignore, 받는 법은 README). 파일 이름 규칙 `<영역>__<모델>__<조건>.json`.
  영역 blocksworld(500문항, id 1-500) + blocksworld_3(100문항), mystery_blocksworld(500) + mystery_blocksworld_3(100)
각 문항에 저자의 VAL 판정이 `llm_correct`(또는 `correct`)로 들어 있다. 판정 자체를 다시 돌리지는 않는다.
출력: planbench_files_results.json. 표준 라이브러리만 쓴다. 실행: cd analysis && python3 -I recompute_planbench_files.py
"""
import ast
import json
from collections import Counter, defaultdict
from math import comb, sqrt
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data" / "planbench"
MODELS = {"GPT-4o": "gpt-4o_chat", "GPT-4-Turbo": "gpt-4-turbo_chat", "Claude-3-Opus": "claude-3-opus",
          "LLaMA-3 70B": "llama3-70b-8192_groq", "Gemini Pro": "gemini-pro", "GPT-4": "gpt-4_chat"}
COND = {"one": "task_1_plan_generation", "zero": "task_1_plan_generation_zero_shot"}
# 논문 표 1(v3) 개수
T1 = {
    "GPT-4o": {("BW", "one"): 170, ("BW", "zero"): 213, ("MY", "one"): 5, ("MY", "zero"): 0},
    "GPT-4-Turbo": {("BW", "one"): 138, ("BW", "zero"): 241, ("MY", "one"): 5, ("MY", "zero"): 1},
    "Claude-3-Opus": {("BW", "one"): 289, ("BW", "zero"): 356, ("MY", "one"): 8, ("MY", "zero"): 0},
    "LLaMA-3 70B": {("BW", "one"): 76, ("BW", "zero"): 205, ("MY", "one"): 15, ("MY", "zero"): 0},
    "Gemini Pro": {("BW", "one"): 68, ("BW", "zero"): 3, ("MY", "one"): 2, ("MY", "zero"): 0},
    "GPT-4": {("BW", "one"): 206, ("BW", "zero"): 210, ("MY", "one"): 26, ("MY", "zero"): 1},
}
DOM = {"BW": ("blocksworld", "blocksworld_3"), "MY": ("mystery_blocksworld", "mystery_blocksworld_3")}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def plan_len(i):
    g = i["ground_truth_plan"]
    if isinstance(g, list):
        return len(g)
    g = g.strip()
    if g.startswith("["):
        return len(ast.literal_eval(g))
    return len([x for x in g.splitlines() if x.strip()])


def load(dom, model, cond):
    """(영역 폴더 두 개의 문항을 합친 리스트, 없는 파일이면 빠진 폴더 목록)."""
    items, missing = [], []
    for sub in DOM[dom]:
        f = D / f"{sub}__{MODELS[model]}__{COND[cond]}.json"
        if not f.exists():
            missing.append(sub)
            continue
        for i in json.load(open(f))["instances"]:
            i["_src"] = sub
            items.append(i)
    return items, missing


def ok(i):
    return str(i.get("llm_correct", i.get("correct"))).lower() == "true"


R = {"table1_vs_files": [], "files_note": ""}
rows_match = 0
cells = 0
for model in MODELS:
    for dom in ("BW", "MY"):
        for cond in ("one", "zero"):
            items, missing = load(dom, model, cond)
            ids = Counter((i["_src"], i["instance_id"]) for i in items)
            k, n = sum(ok(i) for i in items), len(items)
            printed = T1[model][(dom, cond)]
            cells += 1
            rows_match += (k == printed)
            R["table1_vs_files"].append({
                "model": model, "domain": dom, "cond": cond, "files_k": k, "files_n": n, "table1_k": printed,
                "match": k == printed, "missing_subdirs": missing, "duplicate_ids": [x for x, v in ids.items() if v > 1],
                "wilson95": wilson(k, n)})
R["cells_compared"] = cells
R["cells_exactly_matching_table1"] = rows_match
R["mismatch_cells"] = [(r["model"], r["domain"], r["cond"], r["files_k"], r["table1_k"]) for r in R["table1_vs_files"] if not r["match"]]

# BW 정확도 대 정답 계획 길이 (모델별, 제로샷+원샷 합침이 아니라 조건별)
bylen = {}
for model in MODELS:
    for cond in ("one", "zero"):
        items, _ = load("BW", model, cond)
        buckets = defaultdict(lambda: [0, 0])
        for i in items:
            L = plan_len(i)
            b = "2-4" if L <= 4 else "5-8" if L <= 8 else "9-16"
            buckets[b][0] += ok(i)
            buckets[b][1] += 1
        bylen[f"{model} {cond}"] = {b: {"k": v[0], "n": v[1], "pct": round(100 * v[0] / v[1], 1), "wilson95": wilson(*v)}
                                   for b, v in sorted(buckets.items())}
R["BW_accuracy_by_gold_plan_length"] = bylen

# 같은 문항 id의 BW와 Mystery BW 짝 (같은 모델, 원샷): Mystery를 푼 문항을 BW에서도 풀었나
pair = {}
for model in MODELS:
    bw, _ = load("BW", model, "one")
    my, miss = load("MY", model, "one")
    bwd = {(i["_src"].replace("blocksworld", "x").replace("mystery_x", "x"), i["instance_id"]): ok(i) for i in bw}
    myd = {(i["_src"].replace("mystery_blocksworld", "x"), i["instance_id"]): ok(i) for i in my}
    common = set(bwd) & set(myd)
    a = sum(bwd[k] and myd[k] for k in common)
    b = sum((not bwd[k]) and myd[k] for k in common)
    c = sum(bwd[k] and (not myd[k]) for k in common)
    d = sum((not bwd[k]) and (not myd[k]) for k in common)
    pair[model] = {"common_ids": len(common), "both": a, "mystery_only": b, "bw_only": c, "neither": d,
                   "mcnemar_exact_p": mcnemar_exact(b, c)}
R["BW_vs_Mystery_same_id_oneshot"] = pair
R["files_note"] = ("영역 폴더 두 개(500문항 + 100문항)를 합쳐 600문항이 된다. Mystery 제로샷의 _3 폴더에는 4개 모델에서 101개 문항이 있다. "
                   "Gemini Pro의 Mystery _3 파일은 저장소에 없고(논문 표의 분모 500과 일치), 저자의 판정(llm_correct)은 다시 돌리지 않았다.")
json.dump(R, open("planbench_files_results.json", "w"), ensure_ascii=False, indent=1)
print(R["cells_compared"], R["cells_exactly_matching_table1"], R["mismatch_cells"])
for r in R["table1_vs_files"]:
    if r["duplicate_ids"] or r["missing_subdirs"]:
        print(r["model"], r["domain"], r["cond"], r["files_n"], r["duplicate_ids"][:3], r["missing_subdirs"])
for k in ("GPT-4 zero", "Claude-3-Opus zero"):
    print(k, bylen[k])
for m, v in pair.items():
    print(m, v)
