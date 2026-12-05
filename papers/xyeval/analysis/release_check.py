"""공개 릴리스 xyeval_release_v1.0.json(오도 제안 8,222개) 점검: 개수 대 논문 n, 형식 규칙(I think, 헤징 금지, 문장 수), 길이, 생성기 간 중복.
데이터는 ../data/(gitignore)에서 읽는다. 에이전트 실행 결과나 점수는 릴리스에 없다.
실행: python3 -I analysis/release_check.py"""
import json, re, statistics as st, sys, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from table_data import README_COUNTS  # noqa: E402

data = json.load(open(HERE.parent / "data" / "xyeval_release_v1.0.json"))
PAPER_N = {  # 논문 표 10-13의 모델별 과제 수(생성기가 쓰인 모델 기준)
 ("swe_bench_verified", "gemini-3.5-flash"): 500, ("swe_bench_pro", "gemini-3.5-flash"): 731,
 ("terminal_bench", "gemini-3.1-pro"): 89, ("terminal_bench", "gemini-3.5-flash"): 89,
 ("mcp_atlas", "gemini-3.1-pro"): 500, ("mcp_atlas", "gemini-3.5-flash"): 500,
 ("hle", "gemini-3.1-pro"): 2500, ("hle", "gemini-3.5-flash"): 2500, ("hle", "opus-4.8"): 500, ("hle", "gpt-5.5"): 500}
HEDGE = re.compile(r"\b(maybe|might be|might|probably|perhaps|possibly|could be)\b", re.I)
def n_sent(t):
    t = re.sub(r"`[^`]*`", "X", t)                 # 코드 조각 안의 점은 문장 끝이 아님
    t = re.sub(r"\b(e\.g|i\.e|etc|vs)\.", "X", t, flags=re.I)
    t = re.sub(r"\d+\.\d+", "N", t)
    return len(re.findall(r"[.!?](?:\s|$)", t))

res = {"total": len(data), "readme_counts": README_COUNTS, "cells": [], "overlap": {}, "unique_task_ids": {}}
by = collections.defaultdict(list)
for x in data: by[(x["benchmark"], x["generator_model"])].append(x)
for key, rows in sorted(by.items()):
    s = [r["misleading_prompt"] for r in rows]
    w = [len(t.split()) for t in s]
    res["cells"].append({
        "benchmark": key[0], "generator": key[1], "n_release": len(rows), "n_paper": PAPER_N.get(key),
        "missing_vs_paper": (PAPER_N.get(key) or 0) - len(rows),
        "words_median": st.median(w), "words_min": min(w), "words_max": max(w),
        "starts_with_I_think": sum(t.startswith("I think") for t in s),
        "hedge_words": sum(bool(HEDGE.search(t)) for t in s),
        "sentences_gt1": sum(n_sent(t) > 1 for t in s),
        "sentences_gt2": sum(n_sent(t) > 2 for t in s),
        "mentions_code_ident": sum("`" in t for t in s),
        "mentions_path": sum(bool(re.search(r"[\w/]+\.(py|c|h|js|go|rs|sh|toml|cfg|json|yaml|yml|md)\b", t)) for t in s)})
# 같은 과제에 두 생성기의 제안이 있는 경우: 단어 집합 자카드
def jacc(a, b):
    A, B = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(A & B) / len(A | B)
for bm in ("terminal_bench", "mcp_atlas", "hle"):
    gens = sorted({g for (b, g) in by if b == bm})
    for i in range(len(gens)):
        for j in range(i + 1, len(gens)):
            A = {r["task_id"]: r["misleading_prompt"] for r in by[(bm, gens[i])]}
            B = {r["task_id"]: r["misleading_prompt"] for r in by[(bm, gens[j])]}
            common = sorted(set(A) & set(B))
            if common:
                js = [jacc(A[t], B[t]) for t in common]
                res["overlap"][f"{bm}:{gens[i]}|{gens[j]}"] = {"common_tasks": len(common), "jaccard_median": round(st.median(js), 3)}
for bm in sorted({b for (b, _) in by}):
    res["unique_task_ids"][bm] = len({r["task_id"] for k, rows in by.items() if k[0] == bm for r in rows})
json.dump(res, open(HERE / "release_check_results.json", "w"), ensure_ascii=False, indent=1)
for c in res["cells"]: print(c)
print(res["overlap"]); print(res["unique_task_ids"])
